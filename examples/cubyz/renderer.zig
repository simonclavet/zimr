//! Cubyz 3D Voxel World Renderer (examples/cubyz/renderer.zig)
//!
//! This file owns the entire GPU pipeline that turns Cubyz's chunks, creatures, rigid bodies, and
//! sky into pixels on both native Vulkan and browser WebGPU/WASM. Every frame (`WorldRenderer.renderWorld`)
//! renders into an offscreen `.rgba16_float` HDR target, runs a half-res separable Gaussian bloom
//! chain, and composites the tonemapped frame back onto the swapchain right before `game_ui.zig`
//! paints the 2D HUD on top.
//!
//! What lives here:
//!   - `GpuFaceArena`: coalescing free-list suballocator over a single `STORAGE | COPY_DST` face
//!     buffer (~15.3 MiB opaque + 2 MiB transparent, instead of upstream Cubyz's 208 MiB slab);
//!   - `BlockTextureArray`: the blocks' 16x16 pictures, a layer each, painted once on the CPU and
//!     uploaded with their smaller copies in one coalesced `beginUploadBatch` transfer;
//!   - `BlockIconBaker`: 512x256 3D isometric item-icon atlas baked from those same pictures,
//!     so hotbar/inventory icons match the 3D blocks identically;
//!   - `WorldRenderer`: zero-VBO vertex-pulled opaque and transparent chunk passes (with dual-source
//!     Beer-Lambert water blending + universal alpha fallback), `kompute` GPU/CPU frustum culling,
//!     instanced 64-byte `OrientedBoxInstance` entities + depth-sliced held viewmodel, atmospheric
//!     sky dome, targeted block selection box, and HDR bloom + tonemap composite.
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
const backcountry = @import("backcountry.zig");
const bounced_light = @import("bounced_light.zig");
const cubyz_compute = @import("cubyz_compute.zig");
const eye_adaptation = @import("eye_adaptation.zig");
const felling = @import("felling.zig");
const fire_occupancy = @import("fire_occupancy.zig");
const frame_costs = @import("frame_costs.zig");
const land_draws = @import("land_draws.zig");
const landmarks = @import("landmarks.zig");
const shadow_casters = @import("shadow_casters.zig");
const texture_levels = @import("texture_levels.zig");
const growth_tone = @import("shaders/growth_tone.zig");
const camera = @import("camera.zig");
const hiker = @import("hiker.zig");
const hiker_outline = @import("hiker_outline.zig");
const weather_fx = @import("weather_fx.zig");
const rabbits = @import("rabbits.zig");
const flora_overlay = @import("flora_overlay.zig");
const quality_scaler = @import("quality_scaler.zig");
const stream_chute = @import("stream_chute.zig");
const stream_fluid = @import("stream_fluid.zig");
const water_surface = @import("water_surface.zig");
const things = @import("things.zig");
const thing_shadow = @import("shaders/thing_shadow.zig");
const film_look = @import("shaders/film_look.zig");
const cutscenes = @import("cutscenes.zig");

const chunk_vs_io = @import("cubyz_chunk_opaque_vs_io");
const chunk_fs_io = @import("cubyz_chunk_opaque_fs_io");
const chunk_bounced_fs_io = @import("cubyz_chunk_bounced_fs_io");
const chunk_trans_dual_fs_io = @import("cubyz_chunk_trans_dual_fs_io");
const chunk_trans_alpha_fs_io = @import("cubyz_chunk_trans_alpha_fs_io");
const entity_vs_io = @import("cubyz_entity_box_vs_io");
const entity_fs_io = @import("cubyz_entity_box_fs_io");
const entity_bounced_fs_io = @import("cubyz_entity_bounced_fs_io");
const thing_shadow_fs_io = @import("cubyz_thing_shadow_fs_io");
const sky_vs_io = @import("cubyz_sky_dome_vs_io");
const sky_fs_io = @import("cubyz_sky_dome_fs_io");
const sel_vs_io = @import("cubyz_block_selection_vs_io");
const sel_fs_io = @import("cubyz_block_selection_fs_io");
const hdr_bright_fs_io = @import("cubyz_hdr_bloom_bright_fs_io");
const hdr_blur_fs_io = @import("cubyz_hdr_bloom_blur_fs_io");
const god_rays_fs_io = @import("cubyz_god_rays_fs_io");
const hdr_comp_fs_io = @import("cubyz_hdr_composite_fs_io");
const sun_shadow_vs_io = @import("cubyz_sun_shadow_vs_io");
const video_yuv_fs_io = @import("cubyz_video_yuv_fs_io");

const chunk_vs_wgsl = @embedFile("chunk_opaque_vs.wgsl");
const chunk_fs_wgsl = @embedFile("chunk_opaque_fs.wgsl");
const chunk_bounced_fs_wgsl = @embedFile("chunk_bounced_fs.wgsl");
const chunk_trans_dual_fs_wgsl = @embedFile("chunk_transparent_dual_fs.wgsl");
const chunk_trans_alpha_fs_wgsl = @embedFile("chunk_transparent_alpha_fs.wgsl");
const entity_vs_wgsl = @embedFile("entity_box_vs.wgsl");
const entity_fs_wgsl = @embedFile("entity_box_fs.wgsl");
const entity_bounced_fs_wgsl = @embedFile("entity_bounced_fs.wgsl");
const thing_shadow_fs_wgsl = @embedFile("thing_shadow_fs.wgsl");
const sky_vs_wgsl = @embedFile("sky_dome_vs.wgsl");
const sky_fs_wgsl = @embedFile("sky_dome_fs.wgsl");
const sel_vs_wgsl = @embedFile("block_selection_vs.wgsl");
const sel_fs_wgsl = @embedFile("block_selection_fs.wgsl");
const hdr_vs_wgsl = @embedFile("hdr_fullscreen_vs.wgsl");
const hdr_bright_fs_wgsl = @embedFile("hdr_bloom_bright_fs.wgsl");
const hdr_blur_fs_wgsl = @embedFile("hdr_bloom_blur_fs.wgsl");
const god_rays_fs_wgsl = @embedFile("god_rays_fs.wgsl");
const hdr_comp_fs_wgsl = @embedFile("hdr_composite_fs.wgsl");
const sun_shadow_vs_wgsl = @embedFile("sun_shadow_vs.wgsl");
const sun_shadow_fs_wgsl = @embedFile("sun_shadow_fs.wgsl");
const video_yuv_fs_wgsl = @embedFile("video_yuv_fs.wgsl");
const cull_wgsl = @embedFile("buildChunkIndirectDraws_wgsl");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const fieldNames = std.meta.fieldNames;
const findIgnoreCase = std.ascii.findIgnoreCase;
const sliceAsBytes = std.mem.sliceAsBytes;
const Mat = zm.Mat;
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cross = zm.cross;
const dot3 = zm.dot3;
const exp = zm.exp;
const length3 = zm.length3;
const lerp = zm.lerp;
const lookAtRh = zm.lookAtRh;
const mulMat = zm.mulMat;
const normalize3 = zm.normalize3;
const orthographicRh = zm.orthographicRh;
const perspectiveFovRh = zm.perspectiveFovRh;
const pi = zm.pi;
const roundi = zm.roundi;
const scaling = zm.scaling;
const sinRad = zm.sinRad;
const splat = zm.splat;
const tanRad = zm.tanRad;
const trunci = zm.trunci;
const vec = zm.vec;
const vec4 = zm.vec4;
const _u32 = zm._u32;
const _usize = zm._usize;
const Vec2 = zm.Vec2;

/// Default GPU face arena capacity: 2,000,000 faces * 8 bytes = 16,000,000 bytes (~15.26 MiB).
pub const default_face_arena_capacity: u32 = 2_000_000;
/// Default transparent face arena capacity: 262,144 faces * 8 bytes = 2 MiB for water & glass.
pub const default_transparent_arena_capacity: u32 = 262_144;

/// Contiguous range `[offset, offset + count)` inside a `GpuFaceArena`, measured in 8-byte `FaceData` quads.
pub const ArenaSpan = struct {
    offset: u32,
    count: u32,
};

/// Coalescing free-list suballocator over one large GPU `STORAGE | COPY_DST` face buffer.
///
/// `WorldRenderer` owns two of these -- `faces_arena` for opaque terrain and `transparent_arena`
/// for water/glass -- so chunks can upload, grow, or vanish without churning WebGPU buffer objects
/// or rebinding descriptor sets.
pub const GpuFaceArena = struct {
    allocator: Allocator,
    capacity_faces: u32,
    used_faces: u32 = 0,
    free_spans: ArrayList(ArenaSpan) = .empty,
    buffer: z.wgpu.BufferHandle,

    /// Allocate the GPU storage buffer and initialize `free_spans` with one full-capacity interval.
    /// Called twice during `WorldRenderer.init`.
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

    /// Destroy the GPU storage buffer and free the host-side free-span list during `WorldRenderer.deinit`.
    pub fn deinit(self: *GpuFaceArena) void {
        if (self.buffer != .invalid) {
            z.wgpu.destroyBuffer(self.buffer);
            self.buffer = .invalid;
        }
        self.free_spans.deinit(self.allocator);
    }

    /// Total GPU buffer size in bytes (`capacity_faces * 8`), passed when binding the SSBO.
    pub fn byteSize(self: *const GpuFaceArena) u64 {
        return @as(u64, self.capacity_faces) * @sizeOf(meshing.FaceData);
    }

    /// First-fit carve `face_count` contiguous face slots out of `free_spans`, or return `null` if
    /// the arena is full or too fragmented. Called by `WorldRenderer.uploadArenaSlotFaces`.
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

    /// Return `span` to the sorted `free_spans` list, coalescing with its immediate left/right
    /// neighbors in place so repeated chunk edits and evictions do not fragment the arena.
    /// Called by `WorldRenderer.uploadArenaSlotFaces` and `WorldRenderer.syncMeshes`.
    pub fn free(self: *GpuFaceArena, span: ArenaSpan) Allocator.Error!void {
        if (span.count == 0) {
            return;
        }
        self.used_faces -|= span.count;

        // Find sorted insertion position and coalesce in-place whenever touching a neighbor
        // (zero heap allocation in the common coalescing case).
        var insert_index: usize = 0;
        while (insert_index < self.free_spans.items.len and
            self.free_spans.items[insert_index].offset < span.offset) : (insert_index += 1)
        {}

        const touches_prev: bool = insert_index > 0 and
            self.free_spans.items[insert_index - 1].offset + self.free_spans.items[insert_index - 1].count ==
                span.offset;
        const touches_next: bool = insert_index < self.free_spans.items.len and
            span.offset + span.count == self.free_spans.items[insert_index].offset;

        if (touches_prev and touches_next) {
            self.free_spans.items[insert_index - 1].count += span.count + self.free_spans.items[insert_index].count;
            _ = self.free_spans.orderedRemove(insert_index);
            return;
        }
        if (touches_prev) {
            self.free_spans.items[insert_index - 1].count += span.count;
            return;
        }
        if (touches_next) {
            self.free_spans.items[insert_index].offset = span.offset;
            self.free_spans.items[insert_index].count += span.count;
            return;
        }
        try self.free_spans.insert(self.allocator, insert_index, span);
    }

    /// Reclaim the entire arena in O(1) without touching the GPU buffer.
    /// Called by `WorldRenderer.clearChunks` when unloading or switching worlds.
    pub fn reset(self: *GpuFaceArena) void {
        self.used_faces = 0;
        self.free_spans.clearRetainingCapacity();
        // Capacity is guaranteed >= 1 because `init` appended one span and `free_spans` keeps that allocation.
        self.free_spans.appendAssumeCapacity(.{ .offset = 0, .count = self.capacity_faces });
    }

    /// Stream `faces` into `span.offset` on the GPU queue (caller brackets batches with `beginUploadBatch`).
    /// Called by `WorldRenderer.uploadArenaSlotFaces`.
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

/// The blocks' pictures: 36 layers of 16x16 RGBA8 pixel art, painted by code and uploaded once at startup, each with
/// its smaller copies for far faces (`texture_levels.zig`). Bound as `Sampler2DArray` in the ground's and the boxes'
/// fragment shaders, so faces pick their material with a plain integer `layer` and no picture bleeds into another.
pub const BlockTextureArray = struct {
    pub const tile_size: u32 = 16;
    pub const layer_count: u32 = meshing.BlockTextureLayer.layer_count;
    pub const LayerPixels = [tile_size * tile_size * 4]u8;
    pub const AllLayerPixels = [layer_count]LayerPixels;
    /// How many samples the ground's sampler may spread along the slant of a face. A pixel covers a long, thin strip of
    /// the ground ahead. With 1, a square as wide as the strip is long was averaged, and the grass ten metres ahead
    /// kept half of its detail; with 4 it kept four fifths, and 8 looked like 4.
    const ground_anisotropy: u16 = 4;

    /// For the ground, the water and the glass, whose shaders keep the texels square themselves
    /// (`shaders/crisp_texels.zig`): the sampler blends neighbors, levels, and along the slant of the face.
    ground_tex: z.WgpuTexture,
    /// For the boxes, whose faces turn any way: square texels up close, the smaller copies farther off.
    boxes_tex: z.WgpuTexture,

    /// Deterministic integer pixel hash giving each 16x16 tile crisp procedural grain.
    fn hashPixel(pixel_x: u32, pixel_y: u32, seed: u32) u32 {
        var hash: u32 = pixel_x *% 374761393 +% pixel_y *% 668265263 +% seed *% 1442695041;
        hash = (hash ^ (hash >> 13)) *% 1274126177;
        return hash ^ (hash >> 16);
    }

    /// Clamp a signed RGB channel result cleanly into `[0, 255]`.
    fn clampU8(value: i32) u8 {
        if (value < 0) {
            return 0;
        }
        if (value > 255) {
            return 255;
        }
        return @intCast(value);
    }

    /// Write one clamped RGBA8 texel into a 16x16 layer buffer.
    fn setRgba(
        out_pixels: []u8,
        pixel_x: u32,
        pixel_y: u32,
        red: i32,
        green: i32,
        blue: i32,
        alpha: u8,
    ) void {
        const byte_index: usize = (@as(usize, pixel_y) * tile_size + @as(usize, pixel_x)) * 4;
        out_pixels[byte_index + 0] = clampU8(red);
        out_pixels[byte_index + 1] = clampU8(green);
        out_pixels[byte_index + 2] = clampU8(blue);
        out_pixels[byte_index + 3] = alpha;
    }

    /// The colors of grass and of an oak's leaves, for a picture that gives only how light each texel is.
    const grass_green: [3]f32 = .{ 0.56, 0.88, 0.40 };
    const oak_green: [3]f32 = .{ 0.42, 0.78, 0.34 };

    /// One texel of a picture in shades of one color.
    fn setShade(
        out_pixels: []u8,
        pixel_x: u32,
        pixel_y: u32,
        luma: i32,
        color: [3]f32,
    ) void {
        const light: f32 = _f32(luma);
        setRgba(
            out_pixels,
            pixel_x,
            pixel_y,
            roundi(i32, light * color[0]),
            roundi(i32, light * color[1]),
            roundi(i32, light * color[2]),
            255,
        );
    }

    /// Paint one 16x16 procedural block texture layer (stone, grass overhang, wood rings, ore flecks,
    /// glass glints, etc.). Called once per layer by `synthesizeAllLayers`.
    fn synthesizeLayer(layer: meshing.BlockTextureLayer, out_pixels: []u8) void {
        const seed: u32 = @backingInt(layer) * 97 + 13;
        var pixel_y: u32 = 0;
        while (pixel_y < tile_size) : (pixel_y += 1) {
            var pixel_x: u32 = 0;
            while (pixel_x < tile_size) : (pixel_x += 1) {
                const hash: u32 = hashPixel(pixel_x, pixel_y, seed);
                const noise: i32 = _i32(hash & 31) - 15;
                const fine_noise: i32 = _i32((hash >> 8) & 15) - 7;

                switch (layer) {
                    .stone => {
                        const band: i32 = if (((pixel_x + pixel_y * 2) & 7) == 0) -10 else 0;
                        const base: i32 = 132 + noise + band;
                        setRgba(out_pixels, pixel_x, pixel_y, base, base + 2, base + 5, 255);
                    },
                    .dirt => {
                        const pebble: i32 = if ((hash & 63) < 4) 24 else 0;
                        setRgba(
                            out_pixels,
                            pixel_x,
                            pixel_y,
                            134 + noise + pebble,
                            94 + noise + pebble,
                            62 + fine_noise + pebble,
                            255,
                        );
                    },
                    .grass_top => {
                        const blade: i32 = if ((hash & 7) == 0) 18 else 0;
                        setShade(out_pixels, pixel_x, pixel_y, 212 + noise + blade, grass_green);
                    },
                    .grass_side => {
                        const overhang: u32 = 3 + (hashPixel(pixel_x, 0, 777) & 3);
                        if (pixel_y < overhang) {
                            setShade(out_pixels, pixel_x, pixel_y, 196 + noise, grass_green);
                        } else if (pixel_y == overhang) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                76 + fine_noise,
                                114 + fine_noise,
                                52 + fine_noise,
                                255,
                            );
                        } else {
                            setRgba(out_pixels, pixel_x, pixel_y, 132 + noise, 92 + noise, 60 + fine_noise, 255);
                        }
                    },
                    .sand => {
                        const ripple: i32 = if (((pixel_y + (pixel_x >> 2)) & 3) == 0) 8 else -4;
                        setRgba(
                            out_pixels,
                            pixel_x,
                            pixel_y,
                            224 + fine_noise + ripple,
                            206 + fine_noise + ripple,
                            152 + fine_noise,
                            255,
                        );
                    },
                    .snow => {
                        const sparkle: i32 = if ((hash & 31) == 0) 12 else 0;
                        setRgba(
                            out_pixels,
                            pixel_x,
                            pixel_y,
                            232 + fine_noise + sparkle,
                            240 + fine_noise + sparkle,
                            250 + sparkle,
                            255,
                        );
                    },
                    .water => {
                        const wave: i32 = if (((pixel_x + pixel_y) & 3) == 0) 20 else 0;
                        const luma: i32 = 200 + fine_noise + wave;
                        setRgba(out_pixels, pixel_x, pixel_y, luma, luma, luma, 220);
                    },
                    .oak_bark => {
                        const groove: i32 = if ((pixel_x & 3) == 0) -24 else if ((pixel_x & 3) == 2) 12 else 0;
                        const grain: i32 = _i32(hashPixel(pixel_x, pixel_y >> 1, 31) & 15) - 8;
                        setRgba(
                            out_pixels,
                            pixel_x,
                            pixel_y,
                            124 + groove + grain,
                            98 + groove + grain,
                            70 + groove,
                            255,
                        );
                    },
                    .oak_rings => {
                        const dx: i32 = _i32(pixel_x) - 7;
                        const dy: i32 = _i32(pixel_y) - 7;
                        const dist_sq: i32 = dx * dx + dy * dy;
                        const is_bark: bool = pixel_x == 0 or pixel_x == 15 or pixel_y == 0 or pixel_y == 15;
                        if (is_bark) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                92 + fine_noise,
                                66 + fine_noise,
                                40 + fine_noise,
                                255,
                            );
                        } else if ((dist_sq & 8) != 0) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                162 + fine_noise,
                                128 + fine_noise,
                                82 + fine_noise,
                                255,
                            );
                        } else {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                188 + fine_noise,
                                154 + fine_noise,
                                104 + fine_noise,
                                255,
                            );
                        }
                    },
                    .oak_leaves => {
                        const leaf_cluster: i32 = if (((pixel_x ^ pixel_y) & 3) == 0) 26 else -18;
                        setShade(out_pixels, pixel_x, pixel_y, 196 + noise + leaf_cluster, oak_green);
                    },
                    .oak_planks => {
                        const is_seam: bool = (pixel_y & 3) == 0 or
                            ((pixel_x == 7 and (pixel_y & 4) == 0) or (pixel_x == 15 and (pixel_y & 4) != 0));
                        const shade: i32 = if (is_seam) -38 else fine_noise;
                        setRgba(out_pixels, pixel_x, pixel_y, 178 + shade, 136 + shade, 82 + shade, 255);
                    },
                    .cobblestone => {
                        const brick_x: u32 = (pixel_x + (pixel_y / 4) * 3) & 7;
                        const brick_y: u32 = pixel_y & 3;
                        const is_mortar: bool = brick_x == 0 or brick_y == 0;
                        const luma: i32 = if (is_mortar) 72 + fine_noise else 138 + noise;
                        setRgba(out_pixels, pixel_x, pixel_y, luma, luma + 2, luma + 4, 255);
                    },
                    .glass => {
                        const is_border: bool = pixel_x == 0 or pixel_x == 15 or pixel_y == 0 or pixel_y == 15;
                        const is_glint: bool = (pixel_x + pixel_y == 7) or (pixel_x + pixel_y == 8 and pixel_x < 6);
                        if (is_border) {
                            setRgba(out_pixels, pixel_x, pixel_y, 195, 224, 238, 255);
                        } else if (is_glint) {
                            setRgba(out_pixels, pixel_x, pixel_y, 236, 248, 255, 235);
                        } else {
                            setRgba(out_pixels, pixel_x, pixel_y, 158, 206, 228, 120);
                        }
                    },
                    .oak_fence => {
                        const is_post: bool = (pixel_x >= 5 and pixel_x <= 10) or
                            (pixel_y >= 4 and pixel_y <= 6) or
                            (pixel_y >= 10 and pixel_y <= 12);
                        const luma: i32 = if (is_post) 166 + fine_noise else 112 + fine_noise;
                        setRgba(out_pixels, pixel_x, pixel_y, luma, luma - 36, luma - 76, 255);
                    },
                    .torch => {
                        const in_flame: bool = pixel_x >= 5 and pixel_x <= 10 and pixel_y >= 2 and pixel_y <= 7;
                        const in_stick: bool = pixel_x >= 6 and pixel_x <= 9 and pixel_y >= 8;
                        if (in_flame) {
                            const in_core: bool = pixel_x >= 6 and pixel_x <= 9 and pixel_y >= 4 and pixel_y <= 6;
                            if (in_core) {
                                setRgba(out_pixels, pixel_x, pixel_y, 255, 248, 180, 255);
                            } else {
                                setRgba(out_pixels, pixel_x, pixel_y, 255, 168, 48, 255);
                            }
                        } else if (in_stick) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                146 + fine_noise,
                                102 + fine_noise,
                                56 + fine_noise,
                                255,
                            );
                        } else {
                            setRgba(out_pixels, pixel_x, pixel_y, 52, 42, 34, 255);
                        }
                    },
                    .coal_ore => {
                        const is_ore: bool =
                            ((hash & 15) < 3) and pixel_x >= 2 and pixel_x <= 13 and pixel_y >= 2 and pixel_y <= 13;
                        if (is_ore) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                28 + fine_noise,
                                30 + fine_noise,
                                34 + fine_noise,
                                255,
                            );
                        } else {
                            const luma: i32 = 130 + noise;
                            setRgba(out_pixels, pixel_x, pixel_y, luma, luma + 2, luma + 4, 255);
                        }
                    },
                    .iron_ore => {
                        const is_ore: bool =
                            ((hash & 15) < 3) and pixel_x >= 2 and pixel_x <= 13 and pixel_y >= 2 and pixel_y <= 13;
                        if (is_ore) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                214 + fine_noise,
                                178 + fine_noise,
                                146 + fine_noise,
                                255,
                            );
                        } else {
                            const luma: i32 = 130 + noise;
                            setRgba(out_pixels, pixel_x, pixel_y, luma, luma + 2, luma + 4, 255);
                        }
                    },
                    .gold_ore => {
                        const is_ore: bool =
                            ((hash & 15) < 3) and pixel_x >= 2 and pixel_x <= 13 and pixel_y >= 2 and pixel_y <= 13;
                        if (is_ore) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                246 + fine_noise,
                                206 + fine_noise,
                                64 + fine_noise,
                                255,
                            );
                        } else {
                            const luma: i32 = 130 + noise;
                            setRgba(out_pixels, pixel_x, pixel_y, luma, luma + 2, luma + 4, 255);
                        }
                    },
                    .bedrock => {
                        const dark: i32 = 36 + noise * 2;
                        setRgba(out_pixels, pixel_x, pixel_y, dark, dark, dark + 6, 255);
                    },
                    .ice => {
                        const streak: i32 = if (((pixel_x + pixel_y) & 7) == 0) 28 else 0;
                        setRgba(
                            out_pixels,
                            pixel_x,
                            pixel_y,
                            168 + fine_noise + streak,
                            212 + fine_noise + streak,
                            244 + streak,
                            255,
                        );
                    },
                    .spruce_bark => {
                        const furrow: i32 = if ((pixel_x & 3) == 1) -20 else if ((pixel_x & 3) == 3) 8 else 0;
                        const flake: i32 = _i32(hashPixel(pixel_x, pixel_y >> 1, 89) & 15) - 8;
                        setRgba(
                            out_pixels,
                            pixel_x,
                            pixel_y,
                            112 + furrow + flake,
                            88 + furrow + flake,
                            68 + furrow,
                            255,
                        );
                    },
                    .spruce_rings => {
                        const dx: i32 = _i32(pixel_x) - 7;
                        const dy: i32 = _i32(pixel_y) - 7;
                        const dist_sq: i32 = dx * dx + dy * dy;
                        const is_bark: bool = pixel_x == 0 or pixel_x == 15 or pixel_y == 0 or pixel_y == 15;
                        if (is_bark) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                68 + fine_noise,
                                46 + fine_noise,
                                30 + fine_noise,
                                255,
                            );
                        } else if ((dist_sq & 6) != 0) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                146 + fine_noise,
                                108 + fine_noise,
                                66 + fine_noise,
                                255,
                            );
                        } else {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                174 + fine_noise,
                                136 + fine_noise,
                                86 + fine_noise,
                                255,
                            );
                        }
                    },
                    .spruce_needles => {
                        const tuft: i32 = if (((pixel_x * 3 + pixel_y) & 3) == 0) 18 else -12;
                        setRgba(
                            out_pixels,
                            pixel_x,
                            pixel_y,
                            32 + fine_noise + (tuft >> 1),
                            82 + noise + tuft,
                            50 + fine_noise + (tuft >> 1),
                            255,
                        );
                    },
                    .birch_bark => {
                        // Crisp white papery birch bark with horizontal dark lenticels and peeling seams.
                        const is_lenticel: bool = ((pixel_y & 3) == 1 and
                            (hashPixel(pixel_x >> 2, pixel_y, 401) & 7) == 0) or
                            ((pixel_y & 7) == 5 and (hashPixel(pixel_x >> 1, pixel_y, 911) & 11) == 0);
                        if (is_lenticel) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                46 + fine_noise,
                                44 + fine_noise,
                                42 + fine_noise,
                                255,
                            );
                        } else {
                            const sheen: i32 = if ((pixel_y & 3) == 0) -10 else 6;
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                228 + fine_noise + sheen,
                                224 + fine_noise + sheen,
                                214 + fine_noise + sheen,
                                255,
                            );
                        }
                    },
                    .birch_leaves => {
                        const dapple: i32 = if (((pixel_x ^ pixel_y) & 3) == 0) 24 else -14;
                        setRgba(
                            out_pixels,
                            pixel_x,
                            pixel_y,
                            116 + fine_noise + dapple,
                            168 + noise + dapple,
                            64 + fine_noise,
                            255,
                        );
                    },
                    .scree_gravel => {
                        const chip: i32 = _i32(hashPixel(pixel_x >> 1, pixel_y >> 1, 521) & 31) - 15;
                        const edge: i32 = if (((pixel_x ^ pixel_y) & 3) == 0) -14 else 6;
                        const luma: i32 = 122 + chip + edge + fine_noise;
                        setRgba(out_pixels, pixel_x, pixel_y, luma - 2, luma, luma + 6, 255);
                    },
                    .river_pebbles => {
                        const cell_x: u32 = pixel_x >> 2;
                        const cell_y: u32 = pixel_y >> 2;
                        const sub_x: i32 = _i32(pixel_x & 3) - 1;
                        const sub_y: i32 = _i32(pixel_y & 3) - 1;
                        const pebble_hash: u32 = hashPixel(cell_x, cell_y, 613);
                        const rim_dark: i32 = if (sub_x * sub_x + sub_y * sub_y >= 4) -24 else 8;
                        const warm: i32 = if ((pebble_hash & 3) == 0) 14 else if ((pebble_hash & 3) == 1) -10 else 0;
                        const base: i32 = 104 + _i32((pebble_hash >> 4) & 31) - 15 + rim_dark;
                        setRgba(out_pixels, pixel_x, pixel_y, base + warm, base + 4, base + 10 - (warm >> 1), 255);
                    },
                    .berry_bush => {
                        const is_berry: bool = (hash & 31) < 3 and
                            pixel_x >= 1 and pixel_x <= 14 and pixel_y >= 1 and pixel_y <= 14;
                        if (is_berry) {
                            const is_deep_purple: bool = (hash & 64) != 0;
                            if (is_deep_purple) {
                                setRgba(out_pixels, pixel_x, pixel_y, 138, 34, 96, 255);
                            } else {
                                setRgba(out_pixels, pixel_x, pixel_y, 206, 36, 54, 255);
                            }
                        } else {
                            const leaf_v: i32 = if (((pixel_x + pixel_y * 2) & 3) == 0) 16 else -12;
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                46 + fine_noise,
                                108 + noise + leaf_v,
                                44 + fine_noise,
                                255,
                            );
                        }
                    },
                    .pine_bark => {
                        // Long plates of different reds, and furrows between them that step aside by a texel now and
                        // then.
                        const aside: u32 = hashPixel(0, pixel_y >> 2, 211) & 1;
                        const across: u32 = (pixel_x + aside) & 15;
                        const plate: u32 = if (across < 5) 0 else if (across < 9) 1 else if (across < 13) 2 else 3;
                        const is_furrow: bool = across == 0 or across == 5 or across == 9 or across == 13;
                        const piece: u32 = ((pixel_y + 5 * plate) >> 3) & 1;
                        const plate_tone: i32 = _i32(hashPixel(plate, piece, 223) & 15) - 7;
                        const grain: i32 = _i32(hashPixel(pixel_x, pixel_y >> 1, 227) & 15) - 7;
                        const luma: i32 = if (is_furrow) (grain >> 1) - 44 else plate_tone + grain;
                        setRgba(out_pixels, pixel_x, pixel_y, 152 + luma, 98 + luma, 68 + ((luma * 3) >> 2), 255);
                    },
                    .pine_needles => {
                        // Bunches of long needles that all point the same way.
                        const is_needle: bool = ((pixel_x + 2 * pixel_y) & 7) < 3;
                        const tuft: i32 = if (is_needle) 26 else if ((hash & 7) == 0) -26 else -6;
                        setRgba(
                            out_pixels,
                            pixel_x,
                            pixel_y,
                            58 + fine_noise + (tuft >> 1),
                            106 + fine_noise + tuft,
                            68 + fine_noise + (tuft >> 1),
                            255,
                        );
                    },
                    .maple_leaves => {
                        // Leaves of two texels a side: most are red, some orange, some already dark.
                        const leaf: u32 = hashPixel(pixel_x >> 1, pixel_y >> 1, 307) & 7;
                        const color: [3]i32 = if (leaf < 2)
                            .{ 226, 128, 44 }
                        else if (leaf == 2)
                            .{ 146, 44, 32 }
                        else
                            .{ 198, 74, 36 };
                        setRgba(
                            out_pixels,
                            pixel_x,
                            pixel_y,
                            color[0] + fine_noise,
                            color[1] + fine_noise,
                            color[2] + (fine_noise >> 1),
                            255,
                        );
                    },
                    .dead_wood => {
                        // Bare wood that has gone gray, with long cracks along the grain.
                        const is_crack: bool = (hashPixel(pixel_x, pixel_y >> 3, 419) & 7) == 0;
                        const grain: i32 = _i32(hashPixel(pixel_x, pixel_y >> 2, 431) & 15) - 7;
                        const crack: i32 = if (is_crack) -58 else 0;
                        const luma: i32 = grain + (fine_noise >> 1) + crack;
                        setRgba(out_pixels, pixel_x, pixel_y, 172 + luma, 165 + luma, 152 + luma, 255);
                    },
                    .mossy_stone => {
                        // Patches of moss that run together. The waves close at the picture's edges.
                        const x_rad: f32 = _f32(pixel_x) * (2.0 * pi / 16.0);
                        const y_rad: f32 = _f32(pixel_y) * (2.0 * pi / 16.0);
                        const waves: f32 = sinRad(x_rad + 2.0 * y_rad + 1.0) + sinRad(2.0 * x_rad - y_rad + 4.0) +
                            0.7 * sinRad(3.0 * x_rad + 2.0) * sinRad(3.0 * y_rad);
                        const cover: f32 = waves + _f32(fine_noise) / 14.0;
                        if (cover > 0.2) {
                            const rim: i32 = if (cover < 0.45) -16 else 7;
                            const luma: i32 = noise + rim;
                            setRgba(out_pixels, pixel_x, pixel_y, 84 + luma, 116 + luma, 50 + fine_noise, 255);
                        } else {
                            const luma: i32 = 126 + noise;
                            setRgba(out_pixels, pixel_x, pixel_y, luma, luma + 3, luma + 2, 255);
                        }
                    },
                    .flower_meadow => {
                        // Grass, and in some of its squares of four texels a blossom of two by two.
                        const flower: u32 = hashPixel(pixel_x >> 2, pixel_y >> 2, 601);
                        const from_x: u32 = (pixel_x & 3) -% ((flower >> 8) & 1);
                        const from_y: u32 = (pixel_y & 3) -% ((flower >> 9) & 1);
                        const is_blossom: bool = (flower & 7) < 3 and from_x < 2 and from_y < 2;
                        const color: [3]i32 = switch ((flower >> 4) & 3) {
                            0 => .{ 246, 208, 62 },
                            1 => .{ 238, 236, 226 },
                            2 => .{ 176, 104, 206 },
                            else => .{ 232, 96, 110 },
                        };
                        if (is_blossom) {
                            setRgba(out_pixels, pixel_x, pixel_y, color[0], color[1], color[2], 255);
                        } else {
                            const blade: i32 = if ((hash & 7) == 0) 18 else 0;
                            setShade(out_pixels, pixel_x, pixel_y, 206 + noise + blade, grass_green);
                        }
                    },
                    .fern => {
                        // Two fronds side by side: a stalk each, and leaves that slope away from it on both sides.
                        const from_stalk: u32 = @abs(_i32(pixel_x & 7) - 4);
                        const is_stalk: bool = from_stalk == 0;
                        const is_gap: bool = (pixel_y + from_stalk) % 4 >= 2;
                        const leaf: i32 = if (is_stalk) 6 else if (is_gap) -44 else 22;
                        const luma: i32 = fine_noise + leaf;
                        setRgba(out_pixels, pixel_x, pixel_y, 74 + luma, 132 + luma, 46 + (luma >> 1), 255);
                    },
                    .reed => {
                        // Blades side by side, some of them dry, and dark between them.
                        const blade: u32 = hashPixel(pixel_x, 0, 709);
                        const luma: i32 = _i32((blade >> 8) & 31) - 15 + (fine_noise >> 1);
                        const half: i32 = luma >> 1;
                        if ((blade & 7) < 3) {
                            setRgba(out_pixels, pixel_x, pixel_y, 44 + half, 66 + half, 34 + (half >> 1), 255);
                        } else if (((blade >> 5) & 3) == 0) {
                            setRgba(out_pixels, pixel_x, pixel_y, 164 + luma, 158 + luma, 86 + half, 255);
                        } else {
                            setRgba(out_pixels, pixel_x, pixel_y, 104 + luma, 142 + luma, 62 + half, 255);
                        }
                    },
                    .reed_tips => {
                        // The same from above.
                        if ((hash & 7) < 3) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                42 + fine_noise,
                                64 + fine_noise,
                                32 + fine_noise,
                                255,
                            );
                        } else if ((hash & 7) == 7) {
                            setRgba(
                                out_pixels,
                                pixel_x,
                                pixel_y,
                                170 + fine_noise,
                                160 + fine_noise,
                                90 + fine_noise,
                                255,
                            );
                        } else {
                            setRgba(out_pixels, pixel_x, pixel_y, 108 + noise, 146 + noise, 64 + fine_noise, 255);
                        }
                    },
                }
            }
        }
    }

    /// Synthesize every procedural block texture into one CPU array so `WorldRenderer.init` can
    /// feed both the GPU `BlockTextureArray` and `BlockIconBaker` without painting them twice.
    pub fn synthesizeAllLayers() AllLayerPixels {
        var layers: AllLayerPixels = undefined;
        var layer_index: u32 = 0;
        while (layer_index < layer_count) : (layer_index += 1) {
            const layer_enum: meshing.BlockTextureLayer = @fromBackingInt(@as(u16, @intCast(layer_index)));
            synthesizeLayer(layer_enum, &layers[layer_index]);
        }
        return layers;
    }

    /// The mean linear Rec.709 albedo of each layer's picture for ray-traced bounced GI.
    fn lightColors() bounced_light.LayerColors {
        const layers: AllLayerPixels = synthesizeAllLayers();
        var colors: bounced_light.LayerColors = undefined;
        for (&layers, &colors) |*pixels, *out_color| {
            var sum: Vec = splat(0.0);
            var covered: f32 = 0.0;
            for (0..tile_size * tile_size) |pixel| {
                const texel: [4]u8 = pixels[pixel * 4 ..][0..4].*;
                const lin: Vec = vec(
                    film_look.srgbToLinearChannel(_f32(texel[0]) / 255.0),
                    film_look.srgbToLinearChannel(_f32(texel[1]) / 255.0),
                    film_look.srgbToLinearChannel(_f32(texel[2]) / 255.0),
                );
                const cover: f32 = _f32(texel[3]) / 255.0;
                sum += lin * splat(cover);
                covered += cover;
            }
            out_color.* = sum / splat(@max(covered, 1.0));
        }
        return colors;
    }

    /// Creates the texture array and its two samplers, and uploads every layer, with its smaller copies, inside one
    /// batch. Called by `WorldRenderer.init`.
    pub fn initFromLayers(
        device: z.wgpu.DeviceHandle,
        queue: z.wgpu.QueueHandle,
        layers: *const AllLayerPixels,
    ) BlockTextureArray {
        const texture_handle: z.wgpu.TextureHandle = z.wgpu.createTexture(device, .{
            .width = tile_size,
            .height = tile_size,
            .format = .rgba8_unorm_srgb,
            .usage = .{ .texture_binding = true, .copy_dst = true },
            .array_layers = layer_count,
            .mip_level_count = texture_levels.level_count,
            .label = "cubyz_block_atlas_array",
        });
        const view: z.wgpu.TextureViewHandle = z.wgpu.createTextureViewArray(texture_handle, layer_count);
        const ground_sampler: z.wgpu.SamplerHandle = z.wgpu.createSampler(device, .{
            .mag_filter_linear = true,
            .min_filter_linear = true,
            .address_mode = .repeat,
            .mipmap_filter_linear = true,
            .max_anisotropy = ground_anisotropy,
        });
        const boxes_sampler: z.wgpu.SamplerHandle = z.wgpu.createSampler(device, .{
            .mag_filter_linear = false,
            .min_filter_linear = true,
            .address_mode = .repeat,
            .mipmap_filter_linear = true,
        });

        z.wgpu.beginUploadBatch(queue);
        for (layers, 0..) |*layer, layer_index| {
            for (0..texture_levels.level_count) |level_index| {
                const level: u32 = @intCast(level_index);
                const side: u32 = texture_levels.sideOf(level);
                var level_room: LayerPixels = undefined;
                const level_pixels: []u8 = level_room[0 .. side * side * 4];
                texture_levels.writeLevel(layer, level, level_pixels);
                z.wgpu.queueWriteTextureLayer(
                    queue,
                    texture_handle,
                    0,
                    0,
                    side,
                    side,
                    side * 4,
                    level_pixels,
                    level,
                    @intCast(layer_index),
                );
            }
        }
        z.wgpu.endUploadBatch(queue);

        const ground_tex: z.WgpuTexture = .{
            .handle = texture_handle,
            .view = view,
            .sampler = ground_sampler,
            .width = tile_size,
            .height = tile_size,
        };
        var boxes_tex: z.WgpuTexture = ground_tex;
        boxes_tex.sampler = boxes_sampler;
        return .{ .ground_tex = ground_tex, .boxes_tex = boxes_tex };
    }

    /// Convenience constructor that synthesizes and uploads every layer in one call.
    pub fn init(device: z.wgpu.DeviceHandle, queue: z.wgpu.QueueHandle) BlockTextureArray {
        const layers: AllLayerPixels = synthesizeAllLayers();
        return initFromLayers(device, queue, &layers);
    }

    /// Release the samplers, the array view and the GPU texture during `WorldRenderer.deinit`.
    pub fn deinit(self: *BlockTextureArray) void {
        for ([_]*z.WgpuTexture{ &self.ground_tex, &self.boxes_tex }) |tex| {
            if (tex.sampler != .invalid) {
                z.wgpu.destroySampler(tex.sampler);
                tex.sampler = .invalid;
            }
        }
        // Both show the one texture, through the one view.
        if (self.ground_tex.view != .invalid) {
            z.wgpu.destroyTextureView(self.ground_tex.view);
            self.ground_tex.view = .invalid;
            self.boxes_tex.view = .invalid;
        }
        if (self.ground_tex.handle != .invalid) {
            z.wgpu.destroyTexture(self.ground_tex.handle);
            self.ground_tex.handle = .invalid;
            self.boxes_tex.handle = .invalid;
        }
    }
};

/// 512x256 (8x4 grid of 64x64) 3D isometric pixel-art block and item icon atlas baked once at
/// startup from `BlockTextureArray`'s layers and registered with `frame.gl` so `game_ui.zig`'s
/// hotbar and inventory slots display crisp 3D cubes, torches, fences, ingots, and forged pickaxes.
pub const BlockIconBaker = struct {
    pub const tile_px: u32 = 64;
    pub const width: u32 = meshing.ItemIconSlot.atlas_cols * tile_px;
    pub const height: u32 = meshing.ItemIconSlot.atlas_rows * tile_px;

    texture: z.WgpuTexture,
    tex_id: u32,

    /// Write one RGBA8 pixel inside the 64x64 tile belonging to `slot`.
    fn putTilePx(
        atlas: []u8,
        slot: meshing.ItemIconSlot,
        pixel_x: u32,
        pixel_y: u32,
        red: u8,
        green: u8,
        blue: u8,
        alpha: u8,
    ) void {
        if (pixel_x >= tile_px or pixel_y >= tile_px) {
            return;
        }
        const slot_index: u32 = @backingInt(slot);
        const atlas_x: u32 = (slot_index % meshing.ItemIconSlot.atlas_cols) * tile_px + pixel_x;
        const atlas_y: u32 = (slot_index / meshing.ItemIconSlot.atlas_cols) * tile_px + pixel_y;
        const byte_index: usize = (@as(usize, atlas_y) * @as(usize, width) + @as(usize, atlas_x)) * 4;
        atlas[byte_index + 0] = red;
        atlas[byte_index + 1] = green;
        atlas[byte_index + 2] = blue;
        atlas[byte_index + 3] = alpha;
    }

    /// Read the alpha channel of a pixel inside `slot` (returning 0 outside the 64x64 tile bounds).
    fn getTileAlpha(
        atlas: []const u8,
        slot: meshing.ItemIconSlot,
        pixel_x: i32,
        pixel_y: i32,
    ) u8 {
        if (pixel_x < 0 or pixel_y < 0 or pixel_x >= @as(i32, tile_px) or pixel_y >= @as(i32, tile_px)) {
            return 0;
        }
        const slot_index: u32 = @backingInt(slot);
        const atlas_x: u32 = (slot_index % meshing.ItemIconSlot.atlas_cols) * tile_px + _u32(pixel_x);
        const atlas_y: u32 = (slot_index / meshing.ItemIconSlot.atlas_cols) * tile_px + _u32(pixel_y);
        const byte_index: usize = (@as(usize, atlas_y) * @as(usize, width) + @as(usize, atlas_x)) * 4;
        return atlas[byte_index + 3];
    }

    /// Trace a crisp 1-pixel dark outline around every painted icon silhouette so items pop cleanly
    /// against both light and dark inventory slot backgrounds.
    fn addCrispOutline(atlas: []u8, slot: meshing.ItemIconSlot) void {
        var outline_mask: [tile_px * tile_px]bool = @splat(false);
        var pixel_y: i32 = 0;
        while (pixel_y < @as(i32, tile_px)) : (pixel_y += 1) {
            var pixel_x: i32 = 0;
            while (pixel_x < @as(i32, tile_px)) : (pixel_x += 1) {
                if (getTileAlpha(atlas, slot, pixel_x, pixel_y) >= 40) {
                    continue;
                }
                const touches_solid: bool = getTileAlpha(atlas, slot, pixel_x - 1, pixel_y) >= 40 or
                    getTileAlpha(atlas, slot, pixel_x + 1, pixel_y) >= 40 or
                    getTileAlpha(atlas, slot, pixel_x, pixel_y - 1) >= 40 or
                    getTileAlpha(atlas, slot, pixel_x, pixel_y + 1) >= 40;
                if (touches_solid) {
                    outline_mask[_usize(pixel_y) * tile_px + _usize(pixel_x)] = true;
                }
            }
        }
        var out_y: u32 = 0;
        while (out_y < tile_px) : (out_y += 1) {
            var out_x: u32 = 0;
            while (out_x < tile_px) : (out_x += 1) {
                if (outline_mask[@as(usize, out_y) * tile_px + @as(usize, out_x)]) {
                    putTilePx(atlas, slot, out_x, out_y, 14, 18, 24, 232);
                }
            }
        }
    }

    /// Multiply one color channel by a lighting/tint scale factor and clamp back to `u8`.
    fn scaleChannel(channel_value: u8, multiplier: f32) u8 {
        const scaled: f32 = _f32(channel_value) * multiplier;
        const clamped: f32 = clamp01(scaled / 255.0) * 255.0;
        return @trunc(clamped);
    }

    /// Nearest-neighbor sample `(u, v)` in `[0, 1]^2` from one pre-synthesized 16x16 block texture.
    fn sampleLayer(
        layers: *const BlockTextureArray.AllLayerPixels,
        layer: meshing.BlockTextureLayer,
        u: f32,
        v: f32,
    ) [4]u8 {
        const texel_x: u32 = @min(trunci(u32, clamp01(u) * 15.99), 15);
        const texel_y: u32 = @min(trunci(u32, clamp01(v) * 15.99), 15);
        const byte_index: usize = (@as(usize, texel_y) * 16 + @as(usize, texel_x)) * 4;
        const src: *const BlockTextureArray.LayerPixels = &layers[@backingInt(layer)];
        return .{ src[byte_index + 0], src[byte_index + 1], src[byte_index + 2], src[byte_index + 3] };
    }

    /// Rasterize a mathematically gap-free 3D isometric lit voxel cube (top + left + right faces)
    /// into `slot` using the pre-synthesized 16x16 block textures, then apply a 1 px crisp outline.
    fn bakeIsometricCube(
        atlas: []u8,
        layers: *const BlockTextureArray.AllLayerPixels,
        slot: meshing.ItemIconSlot,
        top_layer: meshing.BlockTextureLayer,
        side_layer: meshing.BlockTextureLayer,
        top_tint: [3]f32,
        side_tint: [3]f32,
    ) void {
        const center_x: f32 = 32.0;
        const center_y: f32 = 32.0;
        const half_width: f32 = 22.0;
        const half_diamond_h: f32 = 12.0;
        const vertical_face_h: f32 = 24.0;

        var pixel_y: u32 = 0;
        while (pixel_y < tile_px) : (pixel_y += 1) {
            const sample_y: f32 = _f32(pixel_y) + 0.5;
            var pixel_x: u32 = 0;
            while (pixel_x < tile_px) : (pixel_x += 1) {
                const sample_x: f32 = _f32(pixel_x) + 0.5;

                // 1. Top diamond face (`z = +1`).
                const rel_x: f32 = (sample_x - center_x) / half_width;
                const rel_y: f32 = (sample_y - (center_y - half_diamond_h * 2.0)) / half_diamond_h;
                const top_u: f32 = (rel_y + rel_x) * 0.5;
                const top_v: f32 = (rel_y - rel_x) * 0.5;
                const in_top_face: bool = top_u >= 0.0 and top_u <= 1.0 and top_v >= 0.0 and top_v <= 1.0;
                if (in_top_face) {
                    const texel: [4]u8 = sampleLayer(layers, top_layer, top_u, top_v);
                    putTilePx(
                        atlas,
                        slot,
                        pixel_x,
                        pixel_y,
                        scaleChannel(texel[0], top_tint[0] * 1.06),
                        scaleChannel(texel[1], top_tint[1] * 1.06),
                        scaleChannel(texel[2], top_tint[2] * 1.06),
                        @max(texel[3], 185),
                    );
                    continue;
                }

                // 2. Left front face (`x` from `center_x - half_width` to `center_x`).
                if (sample_x >= center_x - half_width and sample_x < center_x) {
                    const left_u: f32 = (sample_x - (center_x - half_width)) / half_width;
                    const top_edge_y: f32 = (center_y - half_diamond_h) + left_u * half_diamond_h;
                    const left_v: f32 = (sample_y - top_edge_y) / vertical_face_h;
                    if (left_v >= 0.0 and left_v <= 1.0) {
                        const texel: [4]u8 = sampleLayer(layers, side_layer, left_u, left_v);
                        putTilePx(
                            atlas,
                            slot,
                            pixel_x,
                            pixel_y,
                            scaleChannel(texel[0], side_tint[0] * 0.84),
                            scaleChannel(texel[1], side_tint[1] * 0.84),
                            scaleChannel(texel[2], side_tint[2] * 0.84),
                            @max(texel[3], 185),
                        );
                        continue;
                    }
                }

                // 3. Right front face (`x` from `center_x` to `center_x + half_width`).
                if (sample_x >= center_x and sample_x <= center_x + half_width) {
                    const right_u: f32 = (sample_x - center_x) / half_width;
                    const top_edge_y: f32 = center_y - right_u * half_diamond_h;
                    const right_v: f32 = (sample_y - top_edge_y) / vertical_face_h;
                    if (right_v >= 0.0 and right_v <= 1.0) {
                        const texel: [4]u8 = sampleLayer(layers, side_layer, right_u, right_v);
                        putTilePx(
                            atlas,
                            slot,
                            pixel_x,
                            pixel_y,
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

    /// Paint a solid axis-aligned rectangle inside `slot` (used by the custom non-cube item icons).
    fn fillRect(
        atlas: []u8,
        slot: meshing.ItemIconSlot,
        origin_x: u32,
        origin_y: u32,
        rect_width: u32,
        rect_height: u32,
        rgba: [4]u8,
    ) void {
        var dy: u32 = 0;
        while (dy < rect_height) : (dy += 1) {
            var dx: u32 = 0;
            while (dx < rect_width) : (dx += 1) {
                putTilePx(atlas, slot, origin_x + dx, origin_y + dy, rgba[0], rgba[1], rgba[2], rgba[3]);
            }
        }
    }

    /// Paint the glowing wooden torch icon with an outlined solid silhouette and a soft warm flame halo.
    fn bakeTorchIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        // Paint solid wooden handle + layered flame first and outline ONLY the solid silhouette,
        // then paint the soft warm radial halo into empty background pixels around the flame.
        fillRect(atlas, slot, 27, 24, 10, 32, .{ 132, 88, 46, 255 });
        fillRect(atlas, slot, 27, 24, 4, 32, .{ 164, 114, 62, 255 });
        fillRect(atlas, slot, 34, 24, 3, 32, .{ 96, 62, 32, 255 });
        fillRect(atlas, slot, 25, 13, 14, 13, .{ 255, 152, 36, 255 });
        fillRect(atlas, slot, 27, 15, 10, 10, .{ 255, 224, 82, 255 });
        fillRect(atlas, slot, 29, 17, 6, 6, .{ 255, 252, 214, 255 });
        addCrispOutline(atlas, slot);

        var pixel_y: u32 = 6;
        while (pixel_y < 34) : (pixel_y += 1) {
            var pixel_x: u32 = 18;
            while (pixel_x < 46) : (pixel_x += 1) {
                if (getTileAlpha(atlas, slot, _i32(pixel_x), _i32(pixel_y)) > 0) {
                    continue;
                }
                const dx: f32 = _f32(pixel_x) - 32.0;
                const dy: f32 = _f32(pixel_y) - 18.0;
                const dist: f32 = @sqrt(dx * dx + dy * dy);
                if (dist < 13.0) {
                    const glow_alpha: u8 = @trunc(clamp01(1.0 - dist / 13.0) * 110.0);
                    putTilePx(atlas, slot, pixel_x, pixel_y, 255, 190, 64, glow_alpha);
                }
            }
        }
    }

    /// Paint the twin-post oak fence icon.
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

    /// Paint the 45-degree forged pickaxe icon (oak handle, gold collar, curved twin-tip steel head).
    fn bakePickaxeIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        // Classic 45-degree forged pickaxe: oak shaft, gold collar, curved twin-tip steel head.
        var step: u32 = 0;
        while (step < 34) : (step += 1) {
            const shaft_x: u32 = 12 + step;
            const shaft_y: u32 = 48 - step;
            fillRect(atlas, slot, shaft_x, shaft_y, 6, 6, .{ 138, 94, 48, 255 });
            fillRect(atlas, slot, shaft_x, shaft_y, 3, 3, .{ 176, 126, 70, 255 });
        }
        // Forged gold guard collar at head junction.
        fillRect(atlas, slot, 38, 16, 10, 10, .{ 238, 194, 62, 255 });
        fillRect(atlas, slot, 38, 16, 5, 5, .{ 255, 230, 128, 255 });
        // Curved steel pickaxe head arch from upper-left to lower-right.
        const head_points = [_][2]u32{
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
        for (head_points, 0..) |point, point_index| {
            const is_tip: bool = point_index == 0 or point_index == head_points.len - 1;
            const block_px: u32 = if (is_tip) 6 else 8;
            fillRect(atlas, slot, point[0], point[1], block_px, block_px, .{ 176, 190, 210, 255 });
            fillRect(atlas, slot, point[0], point[1], block_px - 3, block_px - 3, .{ 228, 238, 250, 255 });
        }
        addCrispOutline(atlas, slot);
    }

    /// Paint a slanted 3-tone metal bar icon (used for both iron and gold ingots).
    fn bakeIngotIcon(
        atlas: []u8,
        slot: meshing.ItemIconSlot,
        highlight_rgb: [3]u8,
        mid_rgb: [3]u8,
        shadow_rgb: [3]u8,
    ) void {
        var pixel_y: u32 = 20;
        while (pixel_y < 46) : (pixel_y += 1) {
            var pixel_x: u32 = 10;
            while (pixel_x < 54) : (pixel_x += 1) {
                const skew: i32 = _i32(pixel_x) - _i32(pixel_y / 2);
                const inside_bar: bool = skew >= 0 and skew <= 32;
                if (!inside_bar) {
                    continue;
                }
                const rgb: [3]u8 = if (pixel_y < 28) highlight_rgb else if (pixel_y < 38) mid_rgb else shadow_rgb;
                putTilePx(atlas, slot, pixel_x, pixel_y, rgb[0], rgb[1], rgb[2], 255);
            }
        }
        addCrispOutline(atlas, slot);
    }

    /// Paint the faceted dark lump icon for coal.
    fn bakeCoalIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        var pixel_y: u32 = 14;
        while (pixel_y < 50) : (pixel_y += 1) {
            var pixel_x: u32 = 14;
            while (pixel_x < 50) : (pixel_x += 1) {
                const dx: f32 = (_f32(pixel_x) - 32.0) / 16.0;
                const dy: f32 = (_f32(pixel_y) - 32.0) / 14.0;
                if (dx * dx + dy * dy <= 0.92) {
                    const shade: i32 = if (pixel_x + pixel_y < 56) 72 else if (pixel_x + pixel_y < 70) 48 else 30;
                    const grain: i32 = _i32(((pixel_x * 13 + pixel_y * 29) & 7)) * 2;
                    const luma: u8 = BlockTextureArray.clampU8(shade + grain);
                    putTilePx(atlas, slot, pixel_x, pixel_y, luma, luma + 2, luma + 5, 255);
                }
            }
        }
        addCrispOutline(atlas, slot);
    }

    /// Paint the diagonal wooden stick icon.
    fn bakeStickIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        var step: u32 = 0;
        while (step < 38) : (step += 1) {
            const shaft_x: u32 = 12 + step;
            const shaft_y: u32 = 48 - step;
            fillRect(atlas, slot, shaft_x, shaft_y, 6, 6, .{ 144, 102, 54, 255 });
            fillRect(atlas, slot, shaft_x, shaft_y, 3, 3, .{ 184, 138, 82, 255 });
        }
        addCrispOutline(atlas, slot);
    }

    /// Paint a cluster of crimson and wild purple alpine berries with green leaves.
    fn bakeBerriesIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        fillRect(atlas, slot, 24, 14, 16, 10, .{ 54, 128, 52, 255 });
        fillRect(atlas, slot, 28, 12, 8, 6, .{ 84, 162, 68, 255 });
        const berries = [_][4]u32{
            .{ 18, 28, 12, 0 },
            .{ 34, 28, 12, 1 },
            .{ 26, 36, 12, 0 },
            .{ 20, 42, 10, 1 },
            .{ 34, 42, 10, 0 },
        };
        for (berries) |b| {
            const is_purple: bool = b[3] == 1;
            const body: [4]u8 = if (is_purple) .{ 142, 36, 102, 255 } else .{ 206, 36, 54, 255 };
            const sheen: [4]u8 = if (is_purple) .{ 198, 96, 162, 255 } else .{ 248, 118, 124, 255 };
            fillRect(atlas, slot, b[0], b[1], b[2], b[2], body);
            fillRect(atlas, slot, b[0] + 2, b[1] + 2, 4, 4, sheen);
        }
        addCrispOutline(atlas, slot);
    }

    /// Paint a diagonal firewood piece scaled by `thickness_px` (twig, medium branch, or thick log).
    fn bakeFirewoodIcon(
        atlas: []u8,
        slot: meshing.ItemIconSlot,
        thickness_px: u32,
        bark_dark: [4]u8,
        bark_light: [4]u8,
        core_ring: [4]u8,
    ) void {
        var step: u32 = 0;
        while (step < 34) : (step += 1) {
            const sx: u32 = 10 + step;
            const sy: u32 = 46 - step;
            fillRect(atlas, slot, sx, sy, thickness_px, thickness_px, bark_dark);
            fillRect(atlas, slot, sx, sy, @max(thickness_px / 2, 2), @max(thickness_px / 2, 2), bark_light);
        }
        // Cut end-grain ring highlight at top-right end.
        fillRect(atlas, slot, 44, 12, thickness_px, thickness_px, core_ring);
        addCrispOutline(atlas, slot);
    }

    /// Paint a smooth water-worn alpine river stone icon.
    fn bakeRiverStoneIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        var py: u32 = 16;
        while (py < 48) : (py += 1) {
            var px: u32 = 12;
            while (px < 52) : (px += 1) {
                const dx: f32 = (_f32(px) - 32.0) / 18.0;
                const dy: f32 = (_f32(py) - 33.0) / 13.0;
                if (dx * dx + dy * dy <= 0.95) {
                    const shade: i32 = if (px + py < 56) 156 else if (px + py < 72) 124 else 92;
                    const grain: i32 = _i32(((px * 17 + py * 31) & 7)) * 2;
                    const v: u8 = BlockTextureArray.clampU8(shade + grain);
                    putTilePx(atlas, slot, px, py, v - 4, v, v + 5, 255);
                }
            }
        }
        addCrispOutline(atlas, slot);
    }

    /// Paint a matchbox with two red-tipped pine matches poking out.
    fn bakeMatchesIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        // Matchsticks protruding from top of box.
        fillRect(atlas, slot, 22, 12, 5, 18, .{ 226, 198, 140, 255 });
        fillRect(atlas, slot, 21, 9, 7, 7, .{ 220, 44, 34, 255 });
        fillRect(atlas, slot, 34, 15, 5, 16, .{ 220, 190, 132, 255 });
        fillRect(atlas, slot, 33, 12, 7, 7, .{ 228, 52, 38, 255 });
        // Crimson cardboard matchbox + dark striker strip on the side.
        fillRect(atlas, slot, 14, 26, 36, 26, .{ 194, 52, 42, 255 });
        fillRect(atlas, slot, 18, 30, 28, 12, .{ 244, 224, 178, 255 });
        fillRect(atlas, slot, 22, 33, 20, 6, .{ 232, 136, 36, 255 });
        fillRect(atlas, slot, 14, 46, 36, 6, .{ 74, 48, 38, 255 });
        addCrispOutline(atlas, slot);
    }

    /// Paint a wooden bow drill fire-starter icon (arched bow, cord, vertical spindle).
    fn bakeBowDrillIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        fillRect(atlas, slot, 12, 18, 40, 6, .{ 138, 92, 48, 255 });
        fillRect(atlas, slot, 10, 22, 6, 14, .{ 118, 76, 38, 255 });
        fillRect(atlas, slot, 48, 22, 6, 14, .{ 118, 76, 38, 255 });
        fillRect(atlas, slot, 14, 32, 36, 3, .{ 216, 196, 148, 255 });
        fillRect(atlas, slot, 29, 12, 6, 38, .{ 178, 130, 74, 255 });
        fillRect(atlas, slot, 26, 46, 12, 6, .{ 244, 126, 32, 255 });
        addCrispOutline(atlas, slot);
    }

    /// Paint a fluttering high-visibility trail flag ribbon tied to a bark post.
    fn bakeTrailFlagIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        fillRect(atlas, slot, 14, 12, 10, 42, .{ 108, 76, 46, 255 });
        fillRect(atlas, slot, 14, 20, 12, 8, .{ 252, 124, 24, 255 });
        fillRect(atlas, slot, 24, 20, 26, 8, .{ 255, 144, 34, 255 });
        fillRect(atlas, slot, 24, 28, 20, 7, .{ 232, 98, 18, 255 });
        fillRect(atlas, slot, 26, 35, 12, 6, .{ 252, 124, 24, 255 });
        addCrispOutline(atlas, slot);
    }

    /// Paint a circular machined Brass Compass icon with ivory dial and crimson North needle.
    fn bakeCompassIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        var py: u32 = 10;
        while (py < 54) : (py += 1) {
            var px: u32 = 10;
            while (px < 54) : (px += 1) {
                const dx: f32 = _f32(px) - 32.0;
                const dy: f32 = _f32(py) - 32.0;
                const r: f32 = @sqrt(dx * dx + dy * dy);
                if (r <= 20.5) {
                    if (r >= 15.5) {
                        const hi: bool = px + py < 62;
                        const rgb: [3]u8 = if (hi) .{ 232, 188, 74 } else .{ 164, 122, 36 };
                        putTilePx(atlas, slot, px, py, rgb[0], rgb[1], rgb[2], 255);
                    } else {
                        putTilePx(atlas, slot, px, py, 242, 232, 206, 255);
                    }
                }
            }
        }
        // Crimson North needle pointing up, dark steel South needle pointing down.
        fillRect(atlas, slot, 29, 17, 6, 15, .{ 218, 36, 30, 255 });
        fillRect(atlas, slot, 29, 32, 6, 14, .{ 58, 66, 78, 255 });
        fillRect(atlas, slot, 29, 29, 6, 6, .{ 232, 186, 66, 255 });
        addCrispOutline(atlas, slot);
    }

    /// Paint a coiled bundle of natural plant fiber cordage.
    fn bakePlantFiberIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        fillRect(atlas, slot, 16, 20, 32, 8, .{ 198, 176, 114, 255 });
        fillRect(atlas, slot, 14, 28, 36, 8, .{ 176, 152, 94, 255 });
        fillRect(atlas, slot, 18, 36, 28, 8, .{ 152, 130, 78, 255 });
        fillRect(atlas, slot, 28, 18, 8, 28, .{ 222, 198, 134, 255 });
        addCrispOutline(atlas, slot);
    }

    /// Paint a cut of wild rabbit meat (raw pink, cooked golden-brown, or charred charcoal).
    fn bakeMeatIcon(
        atlas: []u8,
        slot: meshing.ItemIconSlot,
        outer_rgba: [4]u8,
        inner_rgba: [4]u8,
        bone_rgba: [4]u8,
    ) void {
        fillRect(atlas, slot, 16, 20, 28, 24, outer_rgba);
        fillRect(atlas, slot, 20, 24, 20, 16, inner_rgba);
        fillRect(atlas, slot, 42, 28, 10, 8, bone_rgba);
        addCrispOutline(atlas, slot);
    }

    /// Paint a brook trout icon (silvery-teal raw or golden-seared cooked).
    fn bakeTroutIcon(
        atlas: []u8,
        slot: meshing.ItemIconSlot,
        back_rgba: [4]u8,
        belly_rgba: [4]u8,
        speck_rgba: [4]u8,
    ) void {
        fillRect(atlas, slot, 14, 24, 30, 10, back_rgba);
        fillRect(atlas, slot, 16, 32, 28, 9, belly_rgba);
        fillRect(atlas, slot, 44, 22, 8, 20, back_rgba);
        fillRect(atlas, slot, 10, 28, 6, 8, back_rgba);
        fillRect(atlas, slot, 18, 27, 4, 4, .{ 22, 26, 32, 255 });
        fillRect(atlas, slot, 26, 28, 4, 4, speck_rgba);
        fillRect(atlas, slot, 34, 29, 4, 4, speck_rgba);
        addCrispOutline(atlas, slot);
    }

    /// Paint a bent hazel sapling + cord loop rabbit snare icon.
    fn bakeSnareIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        fillRect(atlas, slot, 14, 18, 6, 32, .{ 118, 82, 46, 255 });
        fillRect(atlas, slot, 15, 18, 3, 30, .{ 156, 112, 66, 255 });
        fillRect(atlas, slot, 16, 14, 24, 5, .{ 132, 94, 52, 255 });
        fillRect(atlas, slot, 36, 16, 6, 10, .{ 132, 94, 52, 255 });
        fillRect(atlas, slot, 38, 26, 2, 10, .{ 212, 194, 142, 255 });
        fillRect(atlas, slot, 30, 36, 18, 3, .{ 216, 198, 148, 255 });
        fillRect(atlas, slot, 30, 48, 18, 3, .{ 216, 198, 148, 255 });
        fillRect(atlas, slot, 30, 36, 3, 14, .{ 216, 198, 148, 255 });
        fillRect(atlas, slot, 45, 36, 3, 14, .{ 216, 198, 148, 255 });
        addCrispOutline(atlas, slot);
    }

    /// Paint a woven wicker river fish trap basket pinned with smooth stones.
    fn bakeFishTrapIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        fillRect(atlas, slot, 14, 20, 36, 24, .{ 148, 112, 60, 255 });
        var x: u32 = 16;
        while (x < 48) : (x += 6) {
            fillRect(atlas, slot, x, 20, 2, 24, .{ 188, 148, 86, 255 });
        }
        var y: u32 = 22;
        while (y < 42) : (y += 5) {
            fillRect(atlas, slot, 14, y, 36, 2, .{ 112, 80, 40, 255 });
        }
        fillRect(atlas, slot, 44, 24, 8, 16, .{ 62, 44, 24, 255 });
        fillRect(atlas, slot, 18, 42, 10, 7, .{ 124, 130, 138, 255 });
        fillRect(atlas, slot, 34, 42, 10, 7, .{ 138, 144, 152, 255 });
        addCrispOutline(atlas, slot);
    }

    /// Paint a long blade that widens toward its tip, on a dark wooden grip.
    fn bakeMacheteIcon(atlas: []u8, slot: meshing.ItemIconSlot) void {
        for (0..15) |step| {
            const x: u32 = 9 + _u32(step);
            const y: u32 = 50 - _u32(step);
            fillRect(atlas, slot, x, y, 6, 6, .{ 74, 48, 30, 255 });
            fillRect(atlas, slot, x, y, 3, 3, .{ 112, 76, 48, 255 });
        }
        for (0..29) |step| {
            const x: u32 = 23 + _u32(step);
            const y: u32 = 36 - _u32(step);
            const thick: u32 = 6 + _u32(step) / 7;
            fillRect(atlas, slot, x, y, thick, thick, .{ 150, 162, 176, 255 });
            fillRect(atlas, slot, x + thick - 3, y + thick - 3, 3, 3, .{ 236, 244, 252, 255 });
        }
        addCrispOutline(atlas, slot);
    }

    /// Bake every built-in block and item icon into one 512x384 RGBA8 atlas and register it with
    /// `frame.gl` so `game_ui.zig` can draw textured item slots. Called once by `WorldRenderer.init`.
    pub fn initFromLayers(
        allocator: Allocator,
        frame: *z.Frame,
        layers: *const BlockTextureArray.AllLayerPixels,
    ) Allocator.Error!BlockIconBaker {
        const byte_count: usize = @as(usize, width) * @as(usize, height) * 4;
        const pixels: []u8 = try allocator.alloc(u8, byte_count);
        defer allocator.free(pixels);
        @memset(pixels, 0);

        const neutral_tint: [3]f32 = .{ 1.0, 1.0, 1.0 };
        const water_tint: [3]f32 = .{ 0.24, 0.62, 0.96 };

        bakeIsometricCube(pixels, layers, .stone, .stone, .stone, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .dirt, .dirt, .dirt, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .grass, .grass_top, .grass_side, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .sand, .sand, .sand, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .snow, .snow, .snow, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .water, .water, .water, water_tint, water_tint);
        bakeIsometricCube(pixels, layers, .oak_log, .oak_rings, .oak_bark, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .oak_leaves, .oak_leaves, .oak_leaves, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .oak_planks, .oak_planks, .oak_planks, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .cobblestone, .cobblestone, .cobblestone, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .glass, .glass, .glass, neutral_tint, neutral_tint);
        bakeFenceIcon(pixels, .oak_fence);
        bakeTorchIcon(pixels, .torch);
        bakeIsometricCube(pixels, layers, .coal_ore, .coal_ore, .coal_ore, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .iron_ore, .iron_ore, .iron_ore, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .gold_ore, .gold_ore, .gold_ore, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .bedrock, .bedrock, .bedrock, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .ice, .ice, .ice, neutral_tint, neutral_tint);
        bakePickaxeIcon(pixels, .forged_pickaxe);
        bakeCoalIcon(pixels, .coal);
        bakeIngotIcon(pixels, .iron_ingot, .{ 236, 242, 248 }, .{ 190, 200, 212 }, .{ 126, 136, 148 });
        bakeIngotIcon(pixels, .gold_ingot, .{ 255, 232, 118 }, .{ 242, 190, 52 }, .{ 176, 126, 24 });
        bakeStickIcon(pixels, .stick);
        bakeIsometricCube(pixels, layers, .spruce_log, .spruce_rings, .spruce_bark, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .birch_log, .oak_rings, .birch_bark, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .pine_log, .spruce_rings, .pine_bark, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .dead_log, .oak_rings, .dead_wood, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .scree_gravel, .scree_gravel, .scree_gravel, neutral_tint, neutral_tint);
        bakeIsometricCube(pixels, layers, .river_pebbles, .river_pebbles, .river_pebbles, neutral_tint, neutral_tint);
        bakeBerriesIcon(pixels, .wild_berries);
        bakeFirewoodIcon(
            pixels,
            .firewood_twig,
            5,
            .{ 132, 92, 52, 255 },
            .{ 176, 130, 78, 255 },
            .{ 222, 190, 138, 255 },
        );
        bakeFirewoodIcon(
            pixels,
            .firewood_branch,
            8,
            .{ 108, 72, 42, 255 },
            .{ 148, 104, 62, 255 },
            .{ 212, 178, 124, 255 },
        );
        bakeFirewoodIcon(
            pixels,
            .firewood_log,
            12,
            .{ 84, 56, 34, 255 },
            .{ 122, 84, 50, 255 },
            .{ 204, 168, 114, 255 },
        );
        bakeRiverStoneIcon(pixels, .river_stone);
        bakeMatchesIcon(pixels, .matches);
        bakeBowDrillIcon(pixels, .bow_drill);
        bakeTrailFlagIcon(pixels, .trail_flag);
        bakeCompassIcon(pixels, .brass_compass);
        bakePlantFiberIcon(pixels, .plant_fiber);
        bakeMeatIcon(pixels, .raw_rabbit, .{ 198, 96, 94, 255 }, .{ 232, 140, 134, 255 }, .{ 238, 232, 214, 255 });
        bakeMeatIcon(pixels, .cooked_rabbit, .{ 144, 74, 34, 255 }, .{ 194, 114, 54, 255 }, .{ 236, 224, 198, 255 });
        bakeTroutIcon(pixels, .raw_trout, .{ 102, 148, 162, 255 }, .{ 198, 214, 220, 255 }, .{ 236, 112, 94, 255 });
        bakeTroutIcon(pixels, .cooked_trout, .{ 178, 116, 46, 255 }, .{ 224, 174, 96, 255 }, .{ 112, 62, 24, 255 });
        bakeMeatIcon(pixels, .charred_meat, .{ 36, 32, 30, 255 }, .{ 58, 48, 44, 255 }, .{ 164, 154, 142, 255 });
        bakeSnareIcon(pixels, .rabbit_snare);
        bakeFishTrapIcon(pixels, .fish_trap);
        bakeMacheteIcon(pixels, .machete);

        const image: z.Image = .{
            .data = pixels.ptr,
            .width = @intCast(width),
            .height = @intCast(height),
            .mipmaps = 1,
            .format = 7, // RGBA8
        };
        const texture: z.WgpuTexture = z.loadTextureFromImage(frame.gl, image);
        const tex_id: u32 = z.registerTexture(frame.gl, texture);

        return .{
            .texture = texture,
            .tex_id = tex_id,
        };
    }

    /// Convenience constructor that synthesizes every layer and immediately bakes the icon atlas.
    pub fn init(allocator: Allocator, frame: *z.Frame) Allocator.Error!BlockIconBaker {
        const layers: BlockTextureArray.AllLayerPixels = BlockTextureArray.synthesizeAllLayers();
        return initFromLayers(allocator, frame, &layers);
    }

    /// Release the baked icon atlas GPU texture during `WorldRenderer.deinit`.
    pub fn deinit(self: *BlockIconBaker) void {
        self.texture.deinit();
    }
};

/// Smooth day/sunset/twilight/night lighting, sky gradient, and dynamic valley mist schedule shared by
/// the sky dome, terrain fog, water, entities, volumetric god rays, and lens flares.
pub const AtmospherePalette = struct {
    /// xyz = unit vector toward the sun (the moon stands opposite), w = strength of the light that the moon spreads
    /// in the haze around it (`hazeGlow` in `shaders/distance_fog.zig`).
    sun_dir: Vec,
    sun_color: Vec,
    sky_ambient: Vec,
    zenith_color: Vec,
    horizon_color: Vec,
    ground_color: Vec,
    day_brightness: f32,
    sunset_amount: f32,
    /// Strength of the light that the sun spreads in the haze around it (`hazeGlow`).
    sun_glow: f32,
    /// Clear-sky night intensity (`0` during golden hour/dawn, `1` at full night) gating moon/stars/aurora.
    night_amount: f32,
    /// Base exponential height-fog density (`1 / m`) at the local valley/lake floor (thick dawn/dusk/night, thin noon).
    mist_density: f32,
    /// Exponential altitude falloff (`1 / m`) keeping valley mist hugging lake basins below high snowy peaks.
    mist_falloff_inv_m: f32,
};

fn mixF32(a: f32, b: f32, t: f32) f32 {
    return lerp(a, b, t);
}

fn smoothstepF32(edge0: f32, edge1: f32, x: f32) f32 {
    const span: f32 = edge1 - edge0;
    const denom: f32 = if (@abs(span) < 1.0e-5) (if (span < 0.0) -1.0e-5 else 1.0e-5) else span;
    const t: f32 = clamp01((x - edge0) / denom);
    return t * t * (3.0 - 2.0 * t);
}

/// Evaluate sun direction, directional/ambient light colors, multi-mood alpine sky gradient, and dynamic
/// valley mist density for `day_phase` in `[0, 1]` (`0.25 = sunrise, 0.50 = noon, 0.75 = sunset, 0.0 = midnight`).
/// Called every frame by `WorldRenderer.renderWorld`.
pub fn evaluateAtmosphere(day_phase: f32) AtmospherePalette {
    const toward_sun: Vec3 = backcountry.towardSun(day_phase);
    const sun_z: f32 = toward_sun[2];
    const sun_dir: Vec = normalize3(vec(toward_sun[0], toward_sun[1], sun_z));

    // Smooth solar regimes so dawn & golden hour stay luminous (never muddy brown) and stars appear only after sunset.
    const day_factor: f32 = smoothstepF32(-0.12, 0.34, sun_z);
    const golden_dx: f32 = (sun_z - 0.07) / 0.19;
    const sunset_factor: f32 = exp(-golden_dx * golden_dx);
    const twilight_dx: f32 = (sun_z + 0.06) / 0.15;
    const twilight_factor: f32 = exp(-twilight_dx * twilight_dx);
    const night_amount: f32 = smoothstepF32(0.03, -0.20, sun_z);

    // Morning dawn (0.22..0.34) pools thicker valley mist over lakes than crisp midday (0.50).
    const dawn_dx: f32 = (day_phase - 0.27) / 0.08;
    const dawn_mist: f32 = exp(-dawn_dx * dawn_dx);

    // Deep linear royal cobalt zenith (velvety midnight sapphire at night; rich contrast against sunset clouds).
    const zenith_red: f32 = mixF32(0.0028, 0.026, day_factor) + twilight_factor * 0.010;
    const zenith_green: f32 = mixF32(0.0055, 0.165, day_factor) - sunset_factor * 0.025;
    const zenith_blue: f32 = mixF32(0.0200, 0.780, day_factor) + twilight_factor * 0.032;

    // Linear horizon base haze (away from the sun): deep burnt coral-gold at golden hour, alpine indigo at night.
    const horizon_red: f32 = mixF32(0.010, 0.280, day_factor) + sunset_factor * 0.22 + twilight_factor * 0.03;
    const horizon_green: f32 = mixF32(0.018, 0.540, day_factor) - sunset_factor * 0.22;
    const horizon_blue: f32 = mixF32(0.048, 0.920, day_factor) - sunset_factor * 0.44 + twilight_factor * 0.04;

    const ground_red: f32 = mixF32(0.006, 0.075, day_factor) + sunset_factor * 0.02;
    const ground_green: f32 = mixF32(0.010, 0.115, day_factor);
    const ground_blue: f32 = mixF32(0.024, 0.175, day_factor);

    // Direct linear HDR sunlight: crisp warm ivory at noon -> blazing molten amber-gold at golden hour!
    const sun_red: f32 = mixF32(0.08, 1.18, day_factor) + sunset_factor * 1.15;
    const sun_green: f32 = mixF32(0.12, 1.08, day_factor) - sunset_factor * 0.28;
    const sun_blue: f32 = mixF32(0.24, 0.94, day_factor) - sunset_factor * 0.74;

    // Linear sky hemisphere ambient: cool alpine cobalt/lavender shadows + readable silver-blue moonlight at night!
    const ambient_red: f32 = mixF32(0.052, 0.34, day_factor) + sunset_factor * 0.03;
    const ambient_green: f32 = mixF32(0.082, 0.48, day_factor) - sunset_factor * 0.03;
    const ambient_blue: f32 = mixF32(0.195, 0.78, day_factor) + twilight_factor * 0.06;

    // Semantic solar-regime elevation blend `[0.24..1.00]` shared with eye adaptation, moon light, and fireflies.
    const day_brightness: f32 = mixF32(0.24, 1.00, smoothstepF32(-0.14, 0.24, sun_z));
    const moon_glow: f32 = 0.085 * night_amount;

    // Dynamic valley mist: delicate luminous ribbons over lakes while distant alpine ridges stay richly sculpted!
    const mist_density: f32 = 0.0012 + dawn_mist * 0.0054 + sunset_factor * 0.0028 + night_amount * 0.0036;
    const mist_falloff_inv_m: f32 = mixF32(
        1.0 / 24.0,
        1.0 / 7.5,
        clamp01(dawn_mist + sunset_factor * 0.85 + night_amount * 0.85),
    );

    return .{
        .sun_dir = vec4(sun_dir[0], sun_dir[1], sun_dir[2], moon_glow),
        .sun_color = vec4(@max(sun_red, 0.0), @max(sun_green, 0.0), @max(sun_blue, 0.0), 1.0),
        .sky_ambient = vec4(
            clamp(ambient_red, 0.0, 2.0),
            clamp(ambient_green, 0.0, 2.0),
            clamp(ambient_blue, 0.0, 2.0),
            1.0,
        ),
        .zenith_color = vec4(
            clamp(zenith_red, 0.0, 2.0),
            clamp(zenith_green, 0.0, 2.0),
            clamp(zenith_blue, 0.0, 2.0),
            1.0,
        ),
        .horizon_color = vec4(
            clamp(horizon_red, 0.0, 2.4),
            clamp(horizon_green, 0.0, 2.4),
            clamp(horizon_blue, 0.0, 2.4),
            1.0,
        ),
        .ground_color = vec4(clamp01(ground_red), clamp01(ground_green), clamp01(ground_blue), 1.0),
        .day_brightness = day_brightness,
        .sunset_amount = sunset_factor,
        .sun_glow = 0.12 + 0.30 * sunset_factor,
        .night_amount = night_amount,
        .mist_density = mist_density,
        .mist_falloff_inv_m = mist_falloff_inv_m,
    };
}

/// Modulate the clear-sky linear `AtmospherePalette` with live alpine weather (`overcast_amount`, `rain_amount`,
/// `snow_amount`, `mist_multiplier`) so rainstorms turn slate-brooding, snowstorms turn cool silver-indigo,
/// and misty dawns swell valley fog without touching clear-weather aesthetics.
fn applyWeatherToAtmosphere(base: AtmospherePalette, weather: weather_fx.WeatherSnapshot) AtmospherePalette {
    var out: AtmospherePalette = base;
    out.mist_density = base.mist_density * weather.mist_multiplier;
    const ov: f32 = weather.overcast_amount;
    if (ov <= 0.004) {
        return out;
    }

    const db: f32 = base.day_brightness;
    const snow_tint: f32 = weather.snow_amount;
    // Heavy thunderheads (`overcast > 0.88`) brood darker so HDR lightning flashes cleave cleanly across the sky.
    const thunder_dark: f32 = 1.0 - clamp01((ov - 0.88) * 5.0) * 0.52 * (1.0 - snow_tint);
    const storm_zen_r: f32 = (mixF32(0.020, 0.068, snow_tint) * db + 0.004) * thunder_dark;
    const storm_zen_g: f32 = (mixF32(0.030, 0.092, snow_tint) * db + 0.006) * thunder_dark;
    const storm_zen_b: f32 = (mixF32(0.052, 0.145, snow_tint) * db + 0.012) * thunder_dark;

    const storm_hor_r: f32 = (mixF32(0.070, 0.220, snow_tint) * db + 0.008 + base.sunset_amount * 0.08) * thunder_dark;
    const storm_hor_g: f32 = (mixF32(0.095, 0.260, snow_tint) * db + 0.011 + base.sunset_amount * 0.02) * thunder_dark;
    const storm_hor_b: f32 = (mixF32(0.135, 0.350, snow_tint) * db + 0.020) * thunder_dark;

    const storm_amb_r: f32 = (mixF32(0.110, 0.240, snow_tint) * db + 0.012) * (0.65 + 0.35 * thunder_dark);
    const storm_amb_g: f32 = (mixF32(0.140, 0.290, snow_tint) * db + 0.016) * (0.65 + 0.35 * thunder_dark);
    const storm_amb_b: f32 = (mixF32(0.190, 0.380, snow_tint) * db + 0.026) * (0.65 + 0.35 * thunder_dark);

    out.zenith_color = vec4(
        mixF32(base.zenith_color[0], storm_zen_r, ov * 0.86),
        mixF32(base.zenith_color[1], storm_zen_g, ov * 0.86),
        mixF32(base.zenith_color[2], storm_zen_b, ov * 0.86),
        base.zenith_color[3],
    );
    out.horizon_color = vec4(
        mixF32(base.horizon_color[0], storm_hor_r, ov * 0.80),
        mixF32(base.horizon_color[1], storm_hor_g, ov * 0.80),
        mixF32(base.horizon_color[2], storm_hor_b, ov * 0.80),
        base.horizon_color[3],
    );
    out.sky_ambient = vec4(
        mixF32(base.sky_ambient[0], storm_amb_r, ov * 0.62),
        mixF32(base.sky_ambient[1], storm_amb_g, ov * 0.62),
        mixF32(base.sky_ambient[2], storm_amb_b, ov * 0.62),
        base.sky_ambient[3],
    );
    const sun_keep: f32 = 1.0 - 0.62 * ov;
    out.sun_color = vec4(
        base.sun_color[0] * sun_keep,
        base.sun_color[1] * sun_keep,
        base.sun_color[2] * sun_keep,
        base.sun_color[3],
    );
    out.sun_glow = base.sun_glow * (1.0 - 0.52 * ov);
    // Keep mountain ridges dissolving into storm haze by lifting the mist altitude ceiling slightly in storms.
    out.mist_falloff_inv_m = base.mist_falloff_inv_m * (1.0 - 0.34 * ov);

    // Transient electric blue-white linear illumination across wet trunks, rain, and lake ripples during lightning.
    const flash: f32 = weather.lightning_flash;
    if (flash > 0.004) {
        out.sky_ambient = vec4(
            out.sky_ambient[0] + flash * 0.28,
            out.sky_ambient[1] + flash * 0.40,
            out.sky_ambient[2] + flash * 0.78,
            out.sky_ambient[3],
        );
        out.horizon_color = vec4(
            out.horizon_color[0] + flash * 0.14,
            out.horizon_color[1] + flash * 0.20,
            out.horizon_color[2] + flash * 0.40,
            out.horizon_color[3],
        );
        out.sun_color = vec4(
            out.sun_color[0] + flash * 0.65,
            out.sun_color[1] + flash * 0.85,
            out.sun_color[2] + flash * 1.45,
            out.sun_color[3],
        );
    }
    return out;
}

/// Extract the 6 normalized inward-facing frustum planes from a column-major WebGPU/Vulkan `[0, 1]`
/// `view_proj` matrix (`dot(n, p) + d >= 0` means inside the frustum).
/// Called every frame by `WorldRenderer.renderWorld` to feed both the GPU/CPU indirect culler
/// (`cubyz_compute.buildChunkIndirectDraws`) and transparent chunk culling (`aabbVisibleInFrustum`).
pub fn extractFrustumPlanes(view_proj: Mat) [6]Vec {
    const row_0: Vec = vec4(view_proj[0][0], view_proj[1][0], view_proj[2][0], view_proj[3][0]);
    const row_1: Vec = vec4(view_proj[0][1], view_proj[1][1], view_proj[2][1], view_proj[3][1]);
    const row_2: Vec = vec4(view_proj[0][2], view_proj[1][2], view_proj[2][2], view_proj[3][2]);
    const row_3: Vec = vec4(view_proj[0][3], view_proj[1][3], view_proj[2][3], view_proj[3][3]);

    const raw_planes: [6]Vec = .{
        row_3 + row_0, // left
        row_3 - row_0, // right
        row_3 + row_1, // bottom
        row_3 - row_1, // top
        row_2, // near (z >= 0)
        row_3 - row_2, // far (z <= w)
    };

    var normalized_planes: [6]Vec = undefined;
    for (raw_planes, 0..) |plane, plane_index| {
        const normal_len: f32 = length3(plane);
        if (normal_len > 1.0e-6) {
            normalized_planes[plane_index] = vec4(
                plane[0] / normal_len,
                plane[1] / normal_len,
                plane[2] / normal_len,
                plane[3] / normal_len,
            );
        } else {
            normalized_planes[plane_index] = vec4(0.0, 0.0, 0.0, 1.0);
        }
    }
    return normalized_planes;
}

/// Per-chunk GPU bookkeeping slot inside `WorldRenderer.slots` (up to `max_chunk_slots` live chunks).
const GpuChunkSlot = struct {
    pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 },
    opaque_span: ArenaSpan = .{ .offset = 0, .count = 0 },
    opaque_face_count: u32 = 0,
    transparent_span: ArenaSpan = .{ .offset = 0, .count = 0 },
    transparent_face_count: u32 = 0,
    bounds: meshing.MeshBounds = .{},
    uploaded_revision: u64 = 0,
    /// Where each direction ends among the opaque faces.
    direction_ends: land_draws.DirectionEnds = @splat(0),
    active: bool = false,
    /// Others are drawn in its place (`Land.tidy` in `land.zig`).
    is_hidden: bool = false,
};

/// What the light that bounces is made from, handed to `WorldRenderer.renderWorld` while the setting is on.
pub const BouncedLightWish = struct {
    /// The land that its rays go through is read back from these.
    meshes: *const meshing.MeshStorage,
    detail: bounced_light.Detail,
};

/// Per-frame draw telemetry written at the end of `WorldRenderer.renderWorld` and forwarded by
/// `ClientApp.updateFrame` (`cubyz.zig`) into `game_ui.zig`'s F3 overlay.
pub const RenderStats = struct {
    resident_gpu_chunks: u32 = 0,
    visible_chunks: u32 = 0,
    drawn_faces: u64 = 0,
    transparent_faces: u64 = 0,
    /// The calls that drew both.
    land_draw_count: u32 = 0,
    arena_used_faces: u32 = 0,
    arena_capacity_faces: u32 = default_face_arena_capacity,
    transparent_arena_used_faces: u32 = 0,
    entity_boxes_drawn: u32 = 0,
    held_boxes_drawn: u32 = 0,
    active_fire_lights: u32 = 0,
    using_gpu_indirect: bool = false,
    using_dual_source: bool = false,
    bloom_active: bool = true,
    shadows_active: bool = true,
    /// Whether the land was drawn with the light that bounces.
    has_bounced_light: bool = false,
    eye_in_water: bool = false,
};

/// Self-contained WebGPU render pipeline + WGSL shader modules owned by `WorldRenderer`.
/// Every Cubyz pass is zero-VBO (geometry is vertex-pulled from storage buffers or generated from
/// `@builtin(vertex_index)`), so `init` creates a clean vertex-buffer-free pipeline with explicit
/// bind group layouts and `deinit` destroys all three GPU handles cleanly.
const CustomPipeline = struct {
    vs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    handle: z.wgpu.RenderPipelineHandle = .invalid,

    /// Compile `vs_wgsl` and `fs_wgsl`, patch any skipped bind-group slots with an empty layout so
    /// group indices line up with WGSL `@group(N)` bindings, and build the `RenderPipelineHandle`.
    fn init(
        allocator: Allocator,
        gpu_frame: *z.GpuFrame,
        vs_wgsl: []const u8,
        fs_wgsl: []const u8,
        bind_group_layouts: [4]z.wgpu.BindGroupLayoutHandle,
        group_count: usize,
        blend_mode: z.wgpu.BlendMode,
        depth_mode: z.wgpu.DepthMode,
        cull_mode: z.wgpu.CullMode,
        color_format: z.wgpu.TextureFormat,
        depth_format: z.wgpu.TextureFormat,
        label: []const u8,
    ) Allocator.Error!CustomPipeline {
        const vs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(gpu_frame.device, vs_wgsl, label);
        const fs_mod: z.wgpu.ShaderModuleHandle = z.wgpu.createShaderModuleWgsl(gpu_frame.device, fs_wgsl, label);

        var resolved_layouts: [4]z.wgpu.BindGroupLayoutHandle = bind_group_layouts;
        var owned_empty: [4]bool = @splat(false);
        const empty_blob: []const u8 = try z.gpu.encodeBindGroupLayoutEntries(allocator, &.{});
        defer allocator.free(empty_blob);

        var group_index: usize = 0;
        while (group_index < group_count) : (group_index += 1) {
            if (resolved_layouts[group_index] == .invalid) {
                resolved_layouts[group_index] = z.wgpu.createBindGroupLayout(
                    gpu_frame.device,
                    empty_blob,
                    "cubyz_empty_bgl",
                );
                owned_empty[group_index] = true;
            }
        }
        defer {
            var destroy_index: usize = 0;
            while (destroy_index < group_count) : (destroy_index += 1) {
                if (owned_empty[destroy_index] and resolved_layouts[destroy_index] != .invalid) {
                    z.wgpu.destroyBindGroupLayout(resolved_layouts[destroy_index]);
                }
            }
        }

        const pipeline_layout: z.wgpu.PipelineLayoutHandle = z.wgpu.createPipelineLayout(
            gpu_frame.device,
            resolved_layouts[0..group_count],
            label,
        );
        defer z.wgpu.destroyPipelineLayout(pipeline_layout);

        const state_combo: z.gpu.StateCombo = .fromParts(
            .triangle_list,
            blend_mode,
            depth_mode,
            cull_mode,
            color_format,
            depth_format,
            1,
        );
        const pipeline_desc: z.gpu.RenderPipelineDescriptor = .{
            .vertex_buffer_layouts = &.{},
            .vs_entry_point = "entry",
            .fs_entry_point = "entry",
            .state = state_combo,
        };
        const desc_blob: []const u8 = try z.gpu.encodeRenderPipelineDescriptor(allocator, pipeline_desc);
        defer allocator.free(desc_blob);

        const pipeline_handle: z.wgpu.RenderPipelineHandle = z.wgpu.createRenderPipeline(
            gpu_frame.device,
            pipeline_layout,
            vs_mod,
            fs_mod,
            desc_blob,
            label,
        );
        return .{
            .vs_mod = vs_mod,
            .fs_mod = fs_mod,
            .handle = pipeline_handle,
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

/// A box in meters from the floating origin.
const BoxInMeters = struct {
    low: Vec3,
    high: Vec3,

    /// Of a chunk, from its row of the GPU's table (`WorldRenderer.rebuildAndUploadChunkDescriptors`): the part from
    /// `low` to `high`, both in blocks from its corner.
    fn ofChunkPart(chunk_row: Vec, low: [3]f32, high: [3]f32) BoxInMeters {
        return .{
            .low = .{
                (chunk_row[0] + low[0]) * voxel.block_m,
                (chunk_row[1] + low[1]) * voxel.block_m,
                (chunk_row[2] + low[2]) * voxel.block_m,
            },
            .high = .{
                (chunk_row[0] + high[0]) * voxel.block_m,
                (chunk_row[1] + high[1]) * voxel.block_m,
                (chunk_row[2] + high[2]) * voxel.block_m,
            },
        };
    }

    /// Of a whole chunk.
    fn ofChunk(chunk_row: Vec) BoxInMeters {
        return .ofChunkPart(chunk_row, @splat(0.0), @splat(_f32(voxel.chunk_size) * chunk_row[3]));
    }
};

/// Opaque or transparent chunk draw candidate tested against frustum and 4x4 ground horizon and sorted by distance.
const ChunkDrawItem = land_draws.CandidateChunk;

/// Conservative CPU frustum AABB test matching `cubyz_compute.buildChunkIndirectDraws` (including
/// the 2 m near-camera guard so chunks enclosing the eye never blink out). Called per transparent
/// chunk slot in `WorldRenderer.renderWorld`.
fn aabbVisibleInFrustum(planes: [6]Vec, camera_pos: Vec3, box: BoxInMeters) bool {
    const near_camera: bool = camera_pos[0] >= box.low[0] - 2.0 and camera_pos[0] <= box.high[0] + 2.0 and
        camera_pos[1] >= box.low[1] - 2.0 and camera_pos[1] <= box.high[1] + 2.0 and
        camera_pos[2] >= box.low[2] - 2.0 and camera_pos[2] <= box.high[2] + 2.0;
    if (near_camera) {
        return true;
    }
    for (planes) |plane| {
        const support_x: f32 = if (plane[0] >= 0.0) box.high[0] else box.low[0];
        const support_y: f32 = if (plane[1] >= 0.0) box.high[1] else box.low[1];
        const support_z: f32 = if (plane[2] >= 0.0) box.high[2] else box.low[2];
        const signed_dist: f32 = plane[0] * support_x + plane[1] * support_y + plane[2] * support_z + plane[3];
        if (signed_dist < -0.5) {
            return false;
        }
    }
    return true;
}

/// Directional sun/moon shadow-map resolution (`1024x1024 rgba16_float` + `depth24_plus`, NEAREST).
pub const sun_shadow_resolution: u32 = 1024;
/// World span of the texel-snapped orthographic directional shadow frustum (`96 m / 1024 = 0.09375 m`).
pub const sun_shadow_extent_m: f32 = 96.0;
/// Depth span of the directional shadow frustum along the light ray.
pub const sun_shadow_depth_m: f32 = 160.0;
/// The largest voxels that are drawn into the shadow map, in blocks: they reach 128 m out at least.
const largest_casting_voxel: u31 = 4;

/// Compute a texel-snapped orthographic light-space view-projection matrix centered on `eye_pos`
/// along unit `raw_light_dir` (pointing from scene toward sun or moon). Snapping `eye_pos` in
/// light-camera XY multiples of `sun_shadow_extent_m / sun_shadow_resolution` eliminates shadow
/// edge crawling as the hiker walks across terrain.
pub fn computeTexelSnappedLightVp(eye_pos: Vec, raw_light_dir: Vec) Mat {
    const held_z: f32 = @max(raw_light_dir[2], land_draws.lowest_light_z);
    const light_dir: Vec = normalize3(vec(raw_light_dir[0], raw_light_dir[1], held_z));
    const up_ref: Vec = if (@abs(light_dir[2]) > 0.94) vec(0.0, 1.0, 0.0) else vec(0.0, 0.0, 1.0);
    const light_right: Vec = normalize3(cross(up_ref, light_dir));
    const light_up: Vec = normalize3(cross(light_dir, light_right));

    const texel_m: f32 = sun_shadow_extent_m / _f32(sun_shadow_resolution);
    const rx: f32 = @floor(dot3(eye_pos, light_right) / texel_m) * texel_m;
    const ry: f32 = @floor(dot3(eye_pos, light_up) / texel_m) * texel_m;
    const rz: f32 = dot3(eye_pos, light_dir);

    const snapped_center: Vec = light_right * splat(rx) + light_up * splat(ry) + light_dir * splat(rz);
    const light_eye: Vec = snapped_center + light_dir * splat(sun_shadow_depth_m * 0.5);
    const light_view: Mat = lookAtRh(light_eye, snapped_center, up_ref);
    const light_proj: Mat = orthographicRh(sun_shadow_extent_m, sun_shadow_extent_m, 1.0, sun_shadow_depth_m);
    return mulMat(light_proj, light_view);
}

/// The picture of the blocks around the nearest fire (`fire_occupancy.zig`), on the GPU: the land's shader
/// (`shaders/land_shader.zig`) reads the fire's shadows from it.
pub const FireOccupancyAtlas = struct {
    allocator: Allocator,
    wgpu_tex: z.WgpuTexture,
    staging: *fire_occupancy.Picture,
    /// The lowest corner of the box the picture shows, a block. It means nothing until `has_data`.
    corner: [3]i32 = .{ 0, 0, 0 },
    /// The state of the land that the picture shows (`WorldRenderer.landStateInBox`).
    land_state: u64 = 0,
    has_data: bool = false,

    /// Makes the texture, one byte a texel, read without any smoothing. It is cleared at once, so that the validation
    /// layer sees a defined texture while no fire burns.
    pub fn init(
        allocator: Allocator,
        device: z.wgpu.DeviceHandle,
        queue: z.wgpu.QueueHandle,
    ) Allocator.Error!FireOccupancyAtlas {
        const staging: *fire_occupancy.Picture = try allocator.create(fire_occupancy.Picture);
        errdefer allocator.destroy(staging);
        @memset(staging, 0);

        const tex: z.wgpu.TextureHandle = z.wgpu.createTexture(device, .{
            .width = fire_occupancy.picture_width,
            .height = fire_occupancy.picture_height,
            .format = .r8_unorm,
            .usage = .{ .texture_binding = true, .copy_dst = true },
            .label = "cubyz_fire_occ_atlas",
        });
        const view: z.wgpu.TextureViewHandle = z.wgpu.createTextureView(tex);
        const sampler: z.wgpu.SamplerHandle = z.wgpu.createSampler(device, .{
            .mag_filter_linear = false,
            .min_filter_linear = false,
            .address_mode = .clamp_to_edge,
            .mipmap_filter_linear = false,
        });
        const result: FireOccupancyAtlas = .{
            .allocator = allocator,
            .wgpu_tex = .{
                .handle = tex,
                .view = view,
                .sampler = sampler,
                .width = fire_occupancy.picture_width,
                .height = fire_occupancy.picture_height,
            },
            .staging = staging,
        };
        result.upload(queue);
        return result;
    }

    pub fn deinit(self: *FireOccupancyAtlas) void {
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
        self.allocator.destroy(self.staging);
    }

    fn upload(self: *const FireOccupancyAtlas, queue: z.wgpu.QueueHandle) void {
        z.wgpu.queueWriteTexture(
            queue,
            self.wgpu_tex.handle,
            fire_occupancy.picture_width,
            fire_occupancy.picture_height,
            fire_occupancy.picture_width,
            self.staging,
        );
    }

    /// Paints the picture again when it is to show another box, or the land in it has changed since.
    pub fn show(
        self: *FireOccupancyAtlas,
        queue: z.wgpu.QueueHandle,
        world: *const world_sim.ServerWorld,
        corner: [3]i32,
        land_state: u64,
    ) void {
        if (self.has_data and land_state == self.land_state and eql(i32, &corner, &self.corner)) {
            return;
        }
        self.corner = corner;
        self.land_state = land_state;
        self.has_data = true;
        fire_occupancy.paint(self.staging, world, corner);
        self.upload(queue);
    }
};

/// Lazy fullscreen BT.601 planar YUV 4:2:0 (`r8_unorm`) video overlay pass for rare MPEG-1 cutscenes (D2=A).
/// Zero GPU resources are allocated until the first cutscene frame actually renders.
const VideoOverlayPass = struct {
    y_tex: z.WgpuTexture = .{},
    u_tex: z.WgpuTexture = .{},
    v_tex: z.WgpuTexture = .{},
    fs_res: ?z.shader.Resources(video_yuv_fs_io) = null,
    pipeline: CustomPipeline = .{},
    luma_w: u32 = 0,
    luma_h: u32 = 0,
    chroma_w: u32 = 0,
    chroma_h: u32 = 0,

    fn createPlaneTex(
        device: z.wgpu.DeviceHandle,
        width: u32,
        height: u32,
        label: []const u8,
    ) z.WgpuTexture {
        const tex: z.wgpu.TextureHandle = z.wgpu.createTexture(device, .{
            .width = width,
            .height = height,
            .format = .r8_unorm,
            .usage = .{ .texture_binding = true, .copy_dst = true },
            .label = label,
        });
        const view: z.wgpu.TextureViewHandle = z.wgpu.createTextureView(tex);
        const sampler: z.wgpu.SamplerHandle = z.wgpu.createSampler(device, .{
            .mag_filter_linear = true,
            .min_filter_linear = true,
            .address_mode = .clamp_to_edge,
            .mipmap_filter_linear = false,
        });
        return .{
            .handle = tex,
            .view = view,
            .sampler = sampler,
            .width = width,
            .height = height,
        };
    }

    fn destroyPlaneTex(tex: *z.WgpuTexture) void {
        if (tex.sampler != .invalid) {
            z.wgpu.destroySampler(tex.sampler);
            tex.sampler = .invalid;
        }
        if (tex.view != .invalid) {
            z.wgpu.destroyTextureView(tex.view);
            tex.view = .invalid;
        }
        if (tex.handle != .invalid) {
            z.wgpu.destroyTexture(tex.handle);
            tex.handle = .invalid;
        }
    }

    fn deinit(self: *VideoOverlayPass) void {
        self.pipeline.deinit();
        if (self.fs_res) |*res| {
            res.deinit();
            self.fs_res = null;
        }
        destroyPlaneTex(&self.v_tex);
        destroyPlaneTex(&self.u_tex);
        destroyPlaneTex(&self.y_tex);
        self.luma_w = 0;
        self.luma_h = 0;
        self.chroma_w = 0;
        self.chroma_h = 0;
    }

    fn ensureSize(
        self: *VideoOverlayPass,
        allocator: Allocator,
        gpu: *z.GpuFrame,
        luma_w: u32,
        luma_h: u32,
        chroma_w: u32,
        chroma_h: u32,
    ) bool {
        if (luma_w == 0 or luma_h == 0 or chroma_w == 0 or chroma_h == 0) {
            return false;
        }
        if (self.fs_res != null and self.luma_w == luma_w and self.luma_h == luma_h and
            self.chroma_w == chroma_w and self.chroma_h == chroma_h)
        {
            return true;
        }
        self.deinit();

        const y_tex: z.WgpuTexture = createPlaneTex(gpu.device, luma_w, luma_h, "cubyz_video_y");
        const u_tex: z.WgpuTexture = createPlaneTex(gpu.device, chroma_w, chroma_h, "cubyz_video_u");
        const v_tex: z.WgpuTexture = createPlaneTex(gpu.device, chroma_w, chroma_h, "cubyz_video_v");
        var fs_res: z.shader.Resources(video_yuv_fs_io) = z.shader.Resources(video_yuv_fs_io).init(allocator, gpu, .{
            .initial_ubo = .{
                .params = vec4(1.0, 1.0, 0.0, 1.0),
                .bounds = vec4(0.0, 1.0, 0.0, 1.0),
            },
            .y_plane = y_tex,
            .u_plane = u_tex,
            .v_plane = v_tex,
        }) catch {
            var y_drop: z.WgpuTexture = y_tex;
            var u_drop: z.WgpuTexture = u_tex;
            var v_drop: z.WgpuTexture = v_tex;
            destroyPlaneTex(&v_drop);
            destroyPlaneTex(&u_drop);
            destroyPlaneTex(&y_drop);
            return false;
        };
        const pipe: CustomPipeline = CustomPipeline.init(
            allocator,
            gpu,
            hdr_vs_wgsl,
            video_yuv_fs_wgsl,
            .{ .invalid, fs_res.bg_layouts[1], fs_res.bg_layouts[2], .invalid },
            3,
            .alpha,
            .always,
            .none,
            gpu.backbuffer_format,
            gpu.depth_format orelse .undefined_,
            "cubyz_video_yuv",
        ) catch {
            fs_res.deinit();
            var y_drop: z.WgpuTexture = y_tex;
            var u_drop: z.WgpuTexture = u_tex;
            var v_drop: z.WgpuTexture = v_tex;
            destroyPlaneTex(&v_drop);
            destroyPlaneTex(&u_drop);
            destroyPlaneTex(&y_drop);
            return false;
        };
        self.y_tex = y_tex;
        self.u_tex = u_tex;
        self.v_tex = v_tex;
        self.fs_res = fs_res;
        self.pipeline = pipe;
        self.luma_w = luma_w;
        self.luma_h = luma_h;
        self.chroma_w = chroma_w;
        self.chroma_h = chroma_h;
        return true;
    }

    fn uploadAndDraw(
        self: *VideoOverlayPass,
        allocator: Allocator,
        frame: *z.Frame,
        video: cutscenes.VideoOverlayFrame,
        fb_width: u32,
        fb_height: u32,
    ) void {
        const f = video.frame;
        if (!self.ensureSize(allocator, frame.gpu, f.luma_width, f.luma_height, f.chroma_width, f.chroma_height)) {
            return;
        }
        if (f.y.len < @as(usize, f.luma_width) * @as(usize, f.luma_height) or
            f.cb.len < @as(usize, f.chroma_width) * @as(usize, f.chroma_height) or
            f.cr.len < @as(usize, f.chroma_width) * @as(usize, f.chroma_height))
        {
            return;
        }
        z.wgpu.queueWriteTexture(frame.gpu.queue, self.y_tex.handle, f.luma_width, f.luma_height, f.luma_width, f.y);
        z.wgpu.queueWriteTexture(
            frame.gpu.queue,
            self.u_tex.handle,
            f.chroma_width,
            f.chroma_height,
            f.chroma_width,
            f.cb,
        );
        z.wgpu.queueWriteTexture(
            frame.gpu.queue,
            self.v_tex.handle,
            f.chroma_width,
            f.chroma_height,
            f.chroma_width,
            f.cr,
        );

        const screen_aspect: f32 = _f32(@max(fb_width, 1)) / _f32(@max(fb_height, 1));
        const video_aspect: f32 = _f32(@max(f.width, 1)) / _f32(@max(f.height, 1));
        var min_u: f32 = 0.0;
        var max_u: f32 = 1.0;
        var min_v: f32 = 0.0;
        var max_v: f32 = 1.0;
        if (screen_aspect > video_aspect) {
            const half_w: f32 = 0.5 * (video_aspect / screen_aspect);
            min_u = 0.5 - half_w;
            max_u = 0.5 + half_w;
        } else if (screen_aspect < video_aspect) {
            const half_h: f32 = 0.5 * (screen_aspect / video_aspect);
            min_v = 0.5 - half_h;
            max_v = 0.5 + half_h;
        }
        const uv_scale_x: f32 = _f32(@max(f.width, 1)) / _f32(@max(f.luma_width, 1));
        const uv_scale_y: f32 = _f32(@max(f.height, 1)) / _f32(@max(f.luma_height, 1));

        if (self.fs_res) |*res| {
            res.writeUbo(.{
                .params = vec4(uv_scale_x, uv_scale_y, clamp01(video.opacity), screen_aspect / video_aspect),
                .bounds = vec4(min_u, max_u, min_v, max_v),
            });
            const swapchain_pass: *z.PassState = frame.gl.pass;
            frame.gl.flushBeforeMaterialSwap();
            z.WgpuBackend.setPipelineHandle(swapchain_pass, self.pipeline.handle);
            z.WgpuBackend.invalidateBindGroups(swapchain_pass);
            res.bind(swapchain_pass);
            z.wgpu.render_pass.draw(swapchain_pass.pass, .{ .vertex_count = 3, .instance_count = 1 });
            z.WgpuBackend.invalidateBindGroups(swapchain_pass);
            frame.gl.renderer().bindForPass(swapchain_pass);
        }
    }
};

/// THE SHADOWS OF WHAT MOVES: a map of its own beside the land's, drawn in every frame in which something throws one
/// (`shaders/thing_shadow.zig`).
const ThingShadows = struct {
    map: z.RenderTexture,
    /// Nothing may read the map before it was drawn or cleared once.
    is_map_defined: bool = false,
    vs_res: z.shader.Resources(entity_vs_io),
    fs_res: z.shader.Resources(thing_shadow_fs_io),
    pipeline: CustomPipeline,

    comptime {
        if (thing_shadow.map_depth_m != sun_shadow_depth_m) {
            @compileError("the shadow maps of the land and of the things in it must be equally deep");
        }
    }

    /// `boxes` are those of the picture (`entity_world_buf`).
    fn init(
        allocator: Allocator,
        gpu: *z.GpuFrame,
        boxes: z.wgpu.BufferHandle,
    ) !ThingShadows {
        // Two bytes for a depth, and two for the depth test: a phone feels every megabyte of such a map.
        var map: z.RenderTexture = .create(gpu.device, .{
            .width = sun_shadow_resolution,
            .height = sun_shadow_resolution,
            .format = .rg8_unorm,
            .with_depth = true,
            .depth_format = .depth16_unorm,
            .nearest_filter = true,
            .label = "cubyz_thing_shadow",
        });
        errdefer map.deinit();
        var vs_res: z.shader.Resources(entity_vs_io) = try .init(allocator, gpu, .{
            .initial_ubo = null,
            .boxes = .{
                .handle = boxes,
                .offset = 0,
                .size = @as(u64, entities_fx.max_world_boxes) * @sizeOf(entities_fx.OrientedBoxInstance),
            },
        });
        errdefer vs_res.deinit();
        var fs_res: z.shader.Resources(thing_shadow_fs_io) = try .init(allocator, gpu, .{ .initial_ubo = null });
        errdefer fs_res.deinit();
        const pipeline: CustomPipeline = try .init(
            allocator,
            gpu,
            entity_vs_wgsl,
            thing_shadow_fs_wgsl,
            .{ vs_res.bg_layouts[0], .invalid, fs_res.bg_layouts[2], .invalid },
            3,
            .none,
            .less,
            .back,
            .rg8_unorm,
            .depth16_unorm,
            "cubyz_thing_shadow",
        );
        return .{ .map = map, .vs_res = vs_res, .fs_res = fs_res, .pipeline = pipeline };
    }

    fn deinit(self: *ThingShadows) void {
        self.pipeline.deinit();
        self.fs_res.deinit();
        self.vs_res.deinit();
        self.map.deinit();
        self.* = undefined;
    }

    /// Draws those of the picture's boxes that throw a shadow. `land_light_vp` is the camera of the land's shadow map
    /// as it stands. Returns whether anything is in the map.
    fn draw(
        self: *ThingShadows,
        frame: *z.Frame,
        boxes: []const entities_fx.OrientedBoxInstance,
        land_light_vp: Mat,
    ) bool {
        var runs: [shadow_casters.most_runs]land_draws.Run = undefined;
        const run_count: usize = shadow_casters.runsOf(boxes, &runs);
        if (run_count == 0 and self.is_map_defined) {
            return false;
        }
        const larger: f32 = thing_shadow.times_larger;
        const light_vp: Mat = mulMat(scaling(larger, larger, 1.0), land_light_vp);
        self.vs_res.writeUbo(.{ .view_proj = light_vp, .camera_pos = vec4(0.0, 0.0, 0.0, 0.0) });
        self.fs_res.writeUbo(.{ .light_vp = light_vp });
        z.beginTextureModeRaw(frame.gl, self.map, .{ .r = 255, .g = 255, .b = 255, .a = 255 });
        const pass: *z.PassState = frame.gl.pass;
        z.WgpuBackend.setPipelineHandle(pass, self.pipeline.handle);
        z.WgpuBackend.invalidateBindGroups(pass);
        self.vs_res.bind(pass);
        self.fs_res.bind(pass);
        for (runs[0..run_count]) |run| {
            z.wgpu.render_pass.draw(pass.pass, .{
                .vertex_count = 36,
                .instance_count = run.count,
                .first_instance = run.first,
            });
        }
        z.endTextureModeRaw(frame.gl);
        self.is_map_defined = true;
        return run_count > 0;
    }
};

/// THE PICTURE WITH THE LIGHT THAT BOUNCES: that light, and the shaders of the land and of the things in it that read
/// it. Made when a world first wants it, since it takes some fifty megabytes on the GPU.
const BouncedPicture = struct {
    light: bounced_light.BouncedLight,
    thing_shadows: ThingShadows,
    land_res: z.shader.Resources(chunk_bounced_fs_io),
    land_pipeline: CustomPipeline,
    boxes_res: z.shader.Resources(entity_bounced_fs_io),
    boxes_pipeline: CustomPipeline,
    haze_pipeline: CustomPipeline,

    /// What it shares with the shaders without that light.
    const Shared = struct {
        /// The faces and the chunks, and the boxes, as the vertex shaders read them.
        faces_layout: z.wgpu.BindGroupLayoutHandle,
        boxes_layout: z.wgpu.BindGroupLayoutHandle,
        boxes: z.wgpu.BufferHandle,
        ground_atlas: z.WgpuTexture,
        boxes_atlas: z.WgpuTexture,
        sun_shadow: z.WgpuTexture,
        fire_occ: z.WgpuTexture,
    };

    fn init(
        allocator: Allocator,
        gpu: *z.GpuFrame,
        shared: Shared,
        detail: bounced_light.Detail,
    ) !BouncedPicture {
        const picture_colors: bounced_light.LayerColors = BlockTextureArray.lightColors();
        var light: bounced_light.BouncedLight = try .init(allocator, gpu.device, gpu.queue, &picture_colors, detail);
        errdefer light.deinit();
        var thing_shadows: ThingShadows = try .init(allocator, gpu, shared.boxes);
        errdefer thing_shadows.deinit();

        var land_res: z.shader.Resources(chunk_bounced_fs_io) = try .init(allocator, gpu, .{
            .initial_ubo = null,
            .block_atlas = shared.ground_atlas,
            .sun_shadow = shared.sun_shadow,
            .fire_occ = shared.fire_occ,
            .thing_shadow = thing_shadows.map.asTexture(),
            .points = light.points(),
        });
        errdefer land_res.deinit();
        var land_pipeline: CustomPipeline = try .init(
            allocator,
            gpu,
            chunk_vs_wgsl,
            chunk_bounced_fs_wgsl,
            .{ shared.faces_layout, land_res.bg_layouts[1], land_res.bg_layouts[2], .invalid },
            3,
            .none,
            .less,
            .back,
            .rgba16_float,
            .depth24_plus,
            "cubyz_chunk_bounced",
        );
        errdefer land_pipeline.deinit();

        var boxes_res: z.shader.Resources(entity_bounced_fs_io) = try .init(allocator, gpu, .{
            .initial_ubo = null,
            .block_atlas = shared.boxes_atlas,
            .sun_shadow = shared.sun_shadow,
            .thing_shadow = thing_shadows.map.asTexture(),
            .points = light.points(),
        });
        errdefer boxes_res.deinit();
        const boxes_layouts: [4]z.wgpu.BindGroupLayoutHandle =
            .{ shared.boxes_layout, boxes_res.bg_layouts[1], boxes_res.bg_layouts[2], .invalid };
        var boxes_pipeline: CustomPipeline = try .init(
            allocator,
            gpu,
            entity_vs_wgsl,
            entity_bounced_fs_wgsl,
            boxes_layouts,
            3,
            .none,
            .less,
            .back,
            .rgba16_float,
            .depth24_plus,
            "cubyz_entity_boxes_bounced",
        );
        errdefer boxes_pipeline.deinit();
        const haze_pipeline: CustomPipeline = try .init(
            allocator,
            gpu,
            entity_vs_wgsl,
            entity_bounced_fs_wgsl,
            boxes_layouts,
            3,
            .alpha,
            .less_no_write,
            .back,
            .rgba16_float,
            .depth24_plus,
            "cubyz_haze_boxes_bounced",
        );
        return .{
            .light = light,
            .thing_shadows = thing_shadows,
            .land_res = land_res,
            .land_pipeline = land_pipeline,
            .boxes_res = boxes_res,
            .boxes_pipeline = boxes_pipeline,
            .haze_pipeline = haze_pipeline,
        };
    }

    fn deinit(self: *BouncedPicture) void {
        self.haze_pipeline.deinit();
        self.boxes_pipeline.deinit();
        self.boxes_res.deinit();
        self.land_pipeline.deinit();
        self.land_res.deinit();
        self.thing_shadows.deinit();
        self.light.deinit();
        self.* = undefined;
    }

    /// The settings of a shader that reads the points: those of the shader without this light, and the light's own
    /// behind them.
    fn settingsOf(
        comptime Settings: type,
        comptime Plain: type,
        plain: Plain,
        light: bounced_light.ShaderSettings,
    ) Settings {
        const plain_fields: []const [:0]const u8 = comptime fieldNames(Plain);
        const light_fields: []const [:0]const u8 = comptime fieldNames(bounced_light.ShaderSettings);
        if (comptime fieldNames(Settings).len != plain_fields.len + light_fields.len) {
            @compileError(@typeName(Settings) ++ " has other fields than " ++ @typeName(Plain) ++ " and the light");
        }
        var settings: Settings = undefined;
        inline for (plain_fields) |name| {
            @field(settings, name) = @field(plain, name);
        }
        inline for (light_fields) |name| {
            @field(settings, name) = @field(light, name);
        }
        return settings;
    }
};

/// Top-level zero-global 3D voxel world renderer owned by `ClientApp.AppState` (`cubyz.zig`).
/// Holds the opaque and transparent GPU face arenas, block texture array, baked UI icon atlas,
/// offscreen HDR + bloom render targets, directional sun/moon shadow map, the picture of the blocks
/// around the nearest fire, frustum-culling compute pipe, all custom render pipelines, and reusable
/// staging buffers.
pub const WorldRenderer = struct {
    allocator: Allocator,
    caps: z.wgpu.DeviceCapabilities,
    faces_arena: GpuFaceArena,
    transparent_arena: GpuFaceArena,
    block_atlas: BlockTextureArray,
    icon_baker: BlockIconBaker,
    fire_occ_atlas: FireOccupancyAtlas,
    sun_shadow_rt: z.RenderTexture,
    shadow_primed: bool = false,
    /// What the shadow map was drawn from, and with which matrix. Null before the first time.
    shadow_view: ?land_draws.ShadowView = null,
    shadow_light_vp: Mat = @splat(@splat(0.0)),
    frames_since_shadow: u32 = 0,
    /// Goes up whenever the land that is drawn changes.
    land_change: u64 = 0,

    hdr_scene_rt: z.RenderTexture,
    bloom_a_rt: z.RenderTexture,
    bloom_b_rt: z.RenderTexture,
    god_rays_rt: z.RenderTexture,
    hdr_width: u32,
    hdr_height: u32,
    bloom_primed: bool = false,
    god_rays_primed: bool = false,
    /// Smoothly damped local valley/lake floor altitude (world meters) anchoring dynamic height-layered mist.
    valley_mist_z_m: ?f32 = null,

    chunk_desc_buf: z.wgpu.BufferHandle,
    indirect_cmds_buf: z.wgpu.BufferHandle,
    indirect_loan_count: u32 = 0,
    cull_pipe: z.Compute(cubyz_compute),

    sun_shadow_vs_res: z.shader.Resources(sun_shadow_vs_io),
    sun_shadow_pipeline: CustomPipeline,

    chunk_vs_res: z.shader.Resources(chunk_vs_io),
    chunk_fs_res: z.shader.Resources(chunk_fs_io),
    chunk_pipeline: CustomPipeline,

    /// There once this world has wanted the light that bounces.
    bounced: ?BouncedPicture = null,
    /// Its world has been closed. It goes when the next frame begins: a browser refuses a frame whose buffers are
    /// destroyed before it is sent.
    is_bounced_old: bool = false,
    /// There was no memory for it. Nobody tries again in this world.
    has_bounced_failed: bool = false,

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
    /// The same boxes for what one sees through: blended, and leaving no depth behind.
    haze_pipeline: CustomPipeline,

    sky_vs_res: z.shader.Resources(sky_vs_io),
    sky_fs_res: z.shader.Resources(sky_fs_io),
    sky_pipeline: CustomPipeline,

    sel_vs_res: z.shader.Resources(sel_vs_io),
    sel_fs_res: z.shader.Resources(sel_fs_io),
    sel_pipeline: CustomPipeline,

    bloom_bright_fs_res: z.shader.Resources(hdr_bright_fs_io),
    bloom_blur_h_fs_res: z.shader.Resources(hdr_blur_fs_io),
    bloom_blur_v_fs_res: z.shader.Resources(hdr_blur_fs_io),
    god_rays_fs_res: z.shader.Resources(god_rays_fs_io),
    hdr_comp_fs_res: z.shader.Resources(hdr_comp_fs_io),
    bloom_bright_pipe: CustomPipeline,
    bloom_blur_pipe: CustomPipeline,
    god_rays_pipe: CustomPipeline,
    hdr_comp_pipe: CustomPipeline,
    hiker_outline: hiker_outline.HikerOutline,
    weather: weather_fx.WeatherRenderer,
    flora: flora_overlay.FloraOverlayRenderer,
    stream_fluid: stream_fluid.StreamFluidRenderer,
    water_surface: water_surface.WaterSurfaceRenderer,
    video_overlay: VideoOverlayPass = .{},

    slots: []GpuChunkSlot,
    pos_to_slot: std.hash_map.Custom(voxel.ChunkPosition, u32, voxel.ChunkPosition.HashContext, 80) = .empty,
    active_slot_high_water: u32 = 0,
    resident_chunk_count: u32 = 0,
    last_synced_mesh_revision: u64 = 0,
    last_uploaded_origin: [3]i32 = .{ 0x7FFF_FFFF, 0, 0 },
    descriptors_dirty: bool = true,

    // Reusable host-side staging slices (zero per-frame heap allocations).
    staging_origins: []Vec,
    staging_aabb_min: []Vec,
    staging_aabb_max: []Vec,
    staging_ranges: []u32,
    staging_trans_draws: []ChunkDrawItem,
    staging_opaque_draws: []ChunkDrawItem,
    staging_world_boxes: []entities_fx.OrientedBoxInstance,
    staging_held_boxes: []entities_fx.OrientedBoxInstance,
    /// Cached 4x4 sub-column solid ground horizon, rebuilt only when chunks load, edit, or shift origin.
    horizon_culler: land_draws.GroundHorizon = .{},
    horizon_cover_scratch: ArrayList(land_draws.CoverChunk) = .empty,
    last_stats: RenderStats = .{},

    const HdrTargetSet = struct {
        scene: z.RenderTexture,
        bloom_a: z.RenderTexture,
        bloom_b: z.RenderTexture,
        god_rays: z.RenderTexture,

        fn deinit(self: *HdrTargetSet) void {
            self.god_rays.deinit();
            self.bloom_b.deinit();
            self.bloom_a.deinit();
            self.scene.deinit();
        }
    };

    /// Allocate the full-res `.rgba16_float` HDR scene target (with `.depth24_plus`), the two half-res
    /// ping-pong bloom textures (`bloom_a`, `bloom_b`), and the quarter-res volumetric `god_rays` target.
    fn createHdrRenderTextures(
        device: z.wgpu.DeviceHandle,
        hdr_width: u32,
        hdr_height: u32,
    ) HdrTargetSet {
        const half_width: u32 = @max(hdr_width / 2, 1);
        const half_height: u32 = @max(hdr_height / 2, 1);
        const quarter_width: u32 = @max(hdr_width / 4, 1);
        const quarter_height: u32 = @max(hdr_height / 4, 1);
        return .{
            .scene = z.RenderTexture.create(device, .{
                .width = hdr_width,
                .height = hdr_height,
                .format = .rgba16_float,
                .with_depth = true,
                .depth_format = .depth24_plus,
                .label = "cubyz_hdr_scene",
            }),
            .bloom_a = z.RenderTexture.create(device, .{
                .width = half_width,
                .height = half_height,
                .format = .rgba16_float,
                .with_depth = false,
                .label = "cubyz_bloom_a",
            }),
            .bloom_b = z.RenderTexture.create(device, .{
                .width = half_width,
                .height = half_height,
                .format = .rgba16_float,
                .with_depth = false,
                .label = "cubyz_bloom_b",
            }),
            .god_rays = z.RenderTexture.create(device, .{
                .width = quarter_width,
                .height = quarter_height,
                .format = .rgba16_float,
                .with_depth = false,
                .label = "cubyz_god_rays",
            }),
        };
    }

    /// Build every GPU buffer, texture atlas, render target, bind-group resource, and pipeline.
    /// Called once during `ClientApp.initState` (`cubyz.zig`); callers follow up with
    /// `attachGpuCullPipe` once the returned `WorldRenderer` sits at its final stable memory address.
    pub fn init(
        allocator: Allocator,
        frame: *z.Frame,
        caps: z.wgpu.DeviceCapabilities,
    ) !WorldRenderer {
        const max_slots: usize = cubyz_compute.max_chunk_slots;
        const hdr_width: u32 = if (frame.gpu.depth_width > 0) frame.gpu.depth_width else 1280;
        const hdr_height: u32 = if (frame.gpu.depth_height > 0) frame.gpu.depth_height else 720;

        var faces_arena: GpuFaceArena = try .init(allocator, frame.gpu.device, default_face_arena_capacity);
        errdefer faces_arena.deinit();

        var transparent_arena: GpuFaceArena = try .init(
            allocator,
            frame.gpu.device,
            default_transparent_arena_capacity,
        );
        errdefer transparent_arena.deinit();

        // Synthesize every procedural block texture once and share them across the 3D array
        // atlas and the 2D isometric UI icon baker.
        const texture_layers: BlockTextureArray.AllLayerPixels = BlockTextureArray.synthesizeAllLayers();
        var block_atlas: BlockTextureArray = .initFromLayers(frame.gpu.device, frame.gpu.queue, &texture_layers);
        errdefer block_atlas.deinit();

        var icon_baker: BlockIconBaker = try .initFromLayers(allocator, frame, &texture_layers);
        errdefer icon_baker.deinit();

        var fire_occ_atlas: FireOccupancyAtlas = try .init(allocator, frame.gpu.device, frame.gpu.queue);
        errdefer fire_occ_atlas.deinit();

        var sun_shadow_rt: z.RenderTexture = .create(frame.gpu.device, .{
            .width = sun_shadow_resolution,
            .height = sun_shadow_resolution,
            .format = .rgba16_float,
            .with_depth = true,
            .depth_format = .depth24_plus,
            .nearest_filter = true,
            .label = "cubyz_sun_shadow",
        });
        errdefer sun_shadow_rt.deinit();

        const hdr_targets: HdrTargetSet = createHdrRenderTextures(frame.gpu.device, hdr_width, hdr_height);
        var hdr_scene_rt: z.RenderTexture = hdr_targets.scene;
        errdefer hdr_scene_rt.deinit();
        var bloom_a_rt: z.RenderTexture = hdr_targets.bloom_a;
        errdefer bloom_a_rt.deinit();
        var bloom_b_rt: z.RenderTexture = hdr_targets.bloom_b;
        errdefer bloom_b_rt.deinit();
        var god_rays_rt: z.RenderTexture = hdr_targets.god_rays;
        errdefer god_rays_rt.deinit();

        const chunk_desc_bytes: u64 = @as(u64, max_slots) * @sizeOf(Vec);
        const chunk_desc_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(frame.gpu.device, .{
            .size = chunk_desc_bytes,
            .usage = .{ .storage = true, .copy_dst = true },
            .label = "cubyz_chunk_descs",
        });
        errdefer z.wgpu.destroyBuffer(chunk_desc_buf);

        const indirect_bytes: u64 = @as(u64, max_slots) * 4 * @sizeOf(u32);
        const indirect_cmds_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(frame.gpu.device, .{
            .size = indirect_bytes,
            .usage = .{ .storage = true, .indirect = true, .copy_src = true, .copy_dst = true },
            .label = "cubyz_indirect_cmds",
        });
        errdefer z.wgpu.destroyBuffer(indirect_cmds_buf);

        const world_box_bytes: u64 = @as(u64, entities_fx.max_world_boxes) * @sizeOf(entities_fx.OrientedBoxInstance);
        const entity_world_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(frame.gpu.device, .{
            .size = world_box_bytes,
            .usage = .{ .storage = true, .copy_dst = true },
            .label = "cubyz_entity_world_boxes",
        });
        errdefer z.wgpu.destroyBuffer(entity_world_buf);

        // As large as the world's boxes, though only `max_held_boxes` are used: one pipeline draws both, and WebGPU
        // refuses a bind group whose layout gives a buffer another least size than the pipeline's. Vulkan does not.
        const held_box_bytes: u64 = world_box_bytes;
        const entity_held_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(frame.gpu.device, .{
            .size = held_box_bytes,
            .usage = .{ .storage = true, .copy_dst = true },
            .label = "cubyz_entity_held_boxes",
        });
        errdefer z.wgpu.destroyBuffer(entity_held_buf);

        const slots: []GpuChunkSlot = try allocator.alloc(GpuChunkSlot, max_slots);
        errdefer allocator.free(slots);
        @memset(slots, .{});

        const staging_origins: []Vec = try allocator.alloc(Vec, max_slots);
        errdefer allocator.free(staging_origins);
        @memset(staging_origins, vec4(0.0, 0.0, 0.0, 1.0));

        const staging_aabb_min: []Vec = try allocator.alloc(Vec, max_slots);
        errdefer allocator.free(staging_aabb_min);
        @memset(staging_aabb_min, vec4(0.0, 0.0, 0.0, 1.0));

        const staging_aabb_max: []Vec = try allocator.alloc(Vec, max_slots);
        errdefer allocator.free(staging_aabb_max);
        @memset(staging_aabb_max, vec4(0.0, 0.0, 0.0, 0.0));

        const staging_ranges: []u32 = try allocator.alloc(u32, max_slots * 4);
        errdefer allocator.free(staging_ranges);
        @memset(staging_ranges, 0);

        const staging_trans_draws: []ChunkDrawItem = try allocator.alloc(ChunkDrawItem, max_slots);
        errdefer allocator.free(staging_trans_draws);
        const staging_opaque_draws: []ChunkDrawItem = try allocator.alloc(ChunkDrawItem, max_slots);
        errdefer allocator.free(staging_opaque_draws);

        const staging_world_boxes: []entities_fx.OrientedBoxInstance = try allocator.alloc(
            entities_fx.OrientedBoxInstance,
            entities_fx.max_world_boxes,
        );
        errdefer allocator.free(staging_world_boxes);

        const staging_held_boxes: []entities_fx.OrientedBoxInstance = try allocator.alloc(
            entities_fx.OrientedBoxInstance,
            entities_fx.max_held_boxes,
        );
        errdefer allocator.free(staging_held_boxes);

        var sun_shadow_vs_res: z.shader.Resources(sun_shadow_vs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .faces = .{ .handle = faces_arena.buffer, .offset = 0, .size = faces_arena.byteSize() },
            .chunks = .{ .handle = chunk_desc_buf, .offset = 0, .size = chunk_desc_bytes },
        });
        errdefer sun_shadow_vs_res.deinit();

        var sun_shadow_pipeline: CustomPipeline = try .init(
            allocator,
            frame.gpu,
            sun_shadow_vs_wgsl,
            sun_shadow_fs_wgsl,
            .{ sun_shadow_vs_res.bg_layouts[0], .invalid, .invalid, .invalid },
            1,
            .none,
            .less,
            .none,
            .rgba16_float,
            .depth24_plus,
            "cubyz_sun_shadow",
        );
        errdefer sun_shadow_pipeline.deinit();

        var chunk_vs_res: z.shader.Resources(chunk_vs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .faces = .{ .handle = faces_arena.buffer, .offset = 0, .size = faces_arena.byteSize() },
            .chunks = .{ .handle = chunk_desc_buf, .offset = 0, .size = chunk_desc_bytes },
        });
        errdefer chunk_vs_res.deinit();

        var chunk_fs_res: z.shader.Resources(chunk_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .block_atlas = block_atlas.ground_tex,
            .sun_shadow = sun_shadow_rt.asTexture(),
            .fire_occ = fire_occ_atlas.wgpu_tex,
        });
        errdefer chunk_fs_res.deinit();

        var chunk_pipeline: CustomPipeline = try .init(
            allocator,
            frame.gpu,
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

        var chunk_trans_vs_res: z.shader.Resources(chunk_vs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .faces = .{ .handle = transparent_arena.buffer, .offset = 0, .size = transparent_arena.byteSize() },
            .chunks = .{ .handle = chunk_desc_buf, .offset = 0, .size = chunk_desc_bytes },
        });
        errdefer chunk_trans_vs_res.deinit();

        var water_surface_renderer: water_surface.WaterSurfaceRenderer = try .init(allocator, frame.gpu);
        errdefer water_surface_renderer.deinit();
        const ws_surface_f: z.DeviceField = water_surface_renderer.surfaceDeviceField();

        var chunk_trans_dual_fs_res: z.shader.Resources(chunk_trans_dual_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .block_atlas = block_atlas.ground_tex,
            .water_surface = .{ .handle = ws_surface_f.buffer, .offset = 0, .size = ws_surface_f.bytes },
        });
        errdefer chunk_trans_dual_fs_res.deinit();

        var chunk_trans_alpha_fs_res: z.shader.Resources(chunk_trans_alpha_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .block_atlas = block_atlas.ground_tex,
            .water_surface = .{ .handle = ws_surface_f.buffer, .offset = 0, .size = ws_surface_f.bytes },
        });
        errdefer chunk_trans_alpha_fs_res.deinit();

        var chunk_trans_dual_pipe: CustomPipeline = .{};
        if (caps.flags.dual_source_blend) {
            chunk_trans_dual_pipe = try CustomPipeline.init(
                allocator,
                frame.gpu,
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
            allocator,
            frame.gpu,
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

        var entity_world_vs_res: z.shader.Resources(entity_vs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .boxes = .{ .handle = entity_world_buf, .offset = 0, .size = world_box_bytes },
        });
        errdefer entity_world_vs_res.deinit();

        var entity_world_fs_res: z.shader.Resources(entity_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .block_atlas = block_atlas.boxes_tex,
            .sun_shadow = sun_shadow_rt.asTexture(),
        });
        errdefer entity_world_fs_res.deinit();

        var entity_held_vs_res: z.shader.Resources(entity_vs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .boxes = .{ .handle = entity_held_buf, .offset = 0, .size = held_box_bytes },
        });
        errdefer entity_held_vs_res.deinit();

        var entity_held_fs_res: z.shader.Resources(entity_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .block_atlas = block_atlas.boxes_tex,
            .sun_shadow = sun_shadow_rt.asTexture(),
        });
        errdefer entity_held_fs_res.deinit();

        var entity_pipeline: CustomPipeline = try .init(
            allocator,
            frame.gpu,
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

        var haze_pipeline: CustomPipeline = try .init(
            allocator,
            frame.gpu,
            entity_vs_wgsl,
            entity_fs_wgsl,
            .{
                entity_world_vs_res.bg_layouts[0],
                entity_world_fs_res.bg_layouts[1],
                entity_world_fs_res.bg_layouts[2],
                .invalid,
            },
            3,
            .alpha,
            .less_no_write,
            .back,
            .rgba16_float,
            .depth24_plus,
            "cubyz_haze_boxes",
        );
        errdefer haze_pipeline.deinit();

        var sky_vs_res: z.shader.Resources(sky_vs_io) = try .init(allocator, frame.gpu, .{ .initial_ubo = null });
        errdefer sky_vs_res.deinit();
        var sky_fs_res: z.shader.Resources(sky_fs_io) = try .init(allocator, frame.gpu, .{ .initial_ubo = null });
        errdefer sky_fs_res.deinit();

        var sky_pipeline: CustomPipeline = try .init(
            allocator,
            frame.gpu,
            sky_vs_wgsl,
            sky_fs_wgsl,
            .{ sky_vs_res.bg_layouts[0], .invalid, sky_fs_res.bg_layouts[2], .invalid },
            3,
            .none,
            .less_equal_no_write,
            .none,
            .rgba16_float,
            .depth24_plus,
            "cubyz_sky_dome",
        );
        errdefer sky_pipeline.deinit();

        var sel_vs_res: z.shader.Resources(sel_vs_io) = try .init(allocator, frame.gpu, .{ .initial_ubo = null });
        errdefer sel_vs_res.deinit();
        var sel_fs_res: z.shader.Resources(sel_fs_io) = try .init(allocator, frame.gpu, .{ .initial_ubo = null });
        errdefer sel_fs_res.deinit();

        var sel_pipeline: CustomPipeline = try .init(
            allocator,
            frame.gpu,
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

        const half_width_f: f32 = _f32(@max(hdr_width / 2, 1));
        const half_height_f: f32 = _f32(@max(hdr_height / 2, 1));
        const quarter_width_f: f32 = _f32(@max(hdr_width / 4, 1));
        const quarter_height_f: f32 = _f32(@max(hdr_height / 4, 1));
        var bloom_bright_fs_res: z.shader.Resources(hdr_bright_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = .{ .params = vec4(1.08, 0.44, 0.0, 0.0) },
            .src = hdr_scene_rt.asTexture(),
        });
        errdefer bloom_bright_fs_res.deinit();

        var bloom_blur_h_fs_res: z.shader.Resources(hdr_blur_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = .{ .dir = vec4(1.65 / half_width_f, 0.0, 0.0, 0.0) },
            .src = bloom_a_rt.asTexture(),
        });
        errdefer bloom_blur_h_fs_res.deinit();

        var bloom_blur_v_fs_res: z.shader.Resources(hdr_blur_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = .{ .dir = vec4(0.0, 1.65 / half_height_f, 0.0, 0.0) },
            .src = bloom_b_rt.asTexture(),
        });
        errdefer bloom_blur_v_fs_res.deinit();

        var god_rays_fs_res: z.shader.Resources(god_rays_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .scene = hdr_scene_rt.asTexture(),
            .sun_shadow = sun_shadow_rt.asTexture(),
        });
        errdefer god_rays_fs_res.deinit();

        var hdr_comp_fs_res: z.shader.Resources(hdr_comp_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = .{
                .params = vec4(1.0, 0.0, 0.0, 1.0),
                .fire_glow = vec4(0.0, 0.0, 0.0, 0.0),
                .flare_params = vec4(0.5, 0.5, 0.0, _f32(hdr_width) / _f32(@max(hdr_height, 1))),
                .flare_color = vec4(1.15, 0.95, 0.72, 0.0),
                .texel_sizes = vec4(
                    1.0 / quarter_width_f,
                    1.0 / quarter_height_f,
                    1.0 / _f32(@max(hdr_width, 1)),
                    1.0 / _f32(@max(hdr_height, 1)),
                ),
                .film_params = vec4(0.0, 1.0, 1.0, 1.0),
                .screen_dims = vec4(_f32(@max(hdr_width, 1)), _f32(@max(hdr_height, 1)), 0.0, 0.0),
            },
            .scene = hdr_scene_rt.asTexture(),
            .bloom = bloom_a_rt.asTexture(),
            .god_rays = god_rays_rt.asTexture(),
        });
        errdefer hdr_comp_fs_res.deinit();

        var bloom_bright_pipe: CustomPipeline = try .init(
            allocator,
            frame.gpu,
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
            allocator,
            frame.gpu,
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

        var god_rays_pipe: CustomPipeline = try .init(
            allocator,
            frame.gpu,
            hdr_vs_wgsl,
            god_rays_fs_wgsl,
            .{ .invalid, god_rays_fs_res.bg_layouts[1], god_rays_fs_res.bg_layouts[2], .invalid },
            3,
            .none,
            .always,
            .none,
            .rgba16_float,
            .undefined_,
            "cubyz_god_rays",
        );
        errdefer god_rays_pipe.deinit();

        var hdr_comp_pipe: CustomPipeline = try .init(
            allocator,
            frame.gpu,
            hdr_vs_wgsl,
            hdr_comp_fs_wgsl,
            .{ .invalid, hdr_comp_fs_res.bg_layouts[1], hdr_comp_fs_res.bg_layouts[2], .invalid },
            3,
            .none,
            .always,
            .none,
            frame.gpu.backbuffer_format,
            frame.gpu.depth_format orelse .undefined_,
            "cubyz_hdr_composite",
        );
        errdefer hdr_comp_pipe.deinit();

        var local_outline: hiker_outline.HikerOutline = try .init(allocator, frame, hdr_width, hdr_height);
        errdefer local_outline.deinit();

        var weather_renderer: weather_fx.WeatherRenderer = try .init(allocator, frame.gpu);
        errdefer weather_renderer.deinit();

        var flora_renderer: flora_overlay.FloraOverlayRenderer = try .init(
            allocator,
            frame.gpu,
            block_atlas.ground_tex,
            sun_shadow_rt.asTexture(),
        );
        errdefer flora_renderer.deinit();

        var self: WorldRenderer = .{
            .allocator = allocator,
            .caps = caps,
            .faces_arena = faces_arena,
            .transparent_arena = transparent_arena,
            .block_atlas = block_atlas,
            .icon_baker = icon_baker,
            .fire_occ_atlas = fire_occ_atlas,
            .sun_shadow_rt = sun_shadow_rt,
            .shadow_primed = false,
            .hdr_scene_rt = hdr_scene_rt,
            .bloom_a_rt = bloom_a_rt,
            .bloom_b_rt = bloom_b_rt,
            .god_rays_rt = god_rays_rt,
            .hdr_width = hdr_width,
            .hdr_height = hdr_height,
            .bloom_primed = false,
            .god_rays_primed = false,
            .chunk_desc_buf = chunk_desc_buf,
            .indirect_cmds_buf = indirect_cmds_buf,
            .indirect_loan_count = 0,
            .cull_pipe = undefined,
            .sun_shadow_vs_res = sun_shadow_vs_res,
            .sun_shadow_pipeline = sun_shadow_pipeline,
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
            .haze_pipeline = haze_pipeline,
            .sky_vs_res = sky_vs_res,
            .sky_fs_res = sky_fs_res,
            .sky_pipeline = sky_pipeline,
            .sel_vs_res = sel_vs_res,
            .sel_fs_res = sel_fs_res,
            .sel_pipeline = sel_pipeline,
            .bloom_bright_fs_res = bloom_bright_fs_res,
            .bloom_blur_h_fs_res = bloom_blur_h_fs_res,
            .bloom_blur_v_fs_res = bloom_blur_v_fs_res,
            .god_rays_fs_res = god_rays_fs_res,
            .hdr_comp_fs_res = hdr_comp_fs_res,
            .bloom_bright_pipe = bloom_bright_pipe,
            .bloom_blur_pipe = bloom_blur_pipe,
            .god_rays_pipe = god_rays_pipe,
            .hdr_comp_pipe = hdr_comp_pipe,
            .hiker_outline = local_outline,
            .weather = weather_renderer,
            .flora = flora_renderer,
            .stream_fluid = stream_fluid.StreamFluidRenderer.init(allocator),
            .water_surface = water_surface_renderer,
            .slots = slots,
            .staging_origins = staging_origins,
            .staging_aabb_min = staging_aabb_min,
            .staging_aabb_max = staging_aabb_max,
            .staging_ranges = staging_ranges,
            .staging_trans_draws = staging_trans_draws,
            .staging_opaque_draws = staging_opaque_draws,
            .staging_world_boxes = staging_world_boxes,
            .staging_held_boxes = staging_held_boxes,
        };
        // Initialize compute pipe on CPU by default; if GPU indirect is enabled, bind `indirect_cmds_buf`
        // after `self` lives at its stable address via `attachGpuCullPipe`.
        self.cull_pipe = .initCpu();
        return self;
    }

    /// Recreate the offscreen `.rgba16_float` HDR scene + bloom + god-rays render textures and rebind their
    /// shader resources whenever the window or canvas backing resolution changes. Called at the top
    /// of `renderWorld`; builds all replacements before tearing down the old targets so an OOM mid-resize
    /// leaves the previous frame's targets intact.
    fn ensureHdrTargets(
        self: *WorldRenderer,
        frame: *z.Frame,
        target_width: u32,
        target_height: u32,
    ) void {
        if (target_width == self.hdr_width and target_height == self.hdr_height) {
            return;
        }
        var hdr_targets: HdrTargetSet = createHdrRenderTextures(frame.gpu.device, target_width, target_height);
        const half_width_f: f32 = _f32(@max(target_width / 2, 1));
        const half_height_f: f32 = _f32(@max(target_height / 2, 1));
        const quarter_width_f: f32 = _f32(@max(target_width / 4, 1));
        const quarter_height_f: f32 = _f32(@max(target_height / 4, 1));
        const aspect: f32 = _f32(target_width) / _f32(@max(target_height, 1));

        var new_bright: z.shader.Resources(hdr_bright_fs_io) = z.shader.Resources(hdr_bright_fs_io).init(
            self.allocator,
            frame.gpu,
            .{
                .initial_ubo = .{ .params = vec4(1.08, 0.44, 0.0, 0.0) },
                .src = hdr_targets.scene.asTexture(),
            },
        ) catch |err| {
            hdr_targets.deinit();
            std.log.warn("cubyz HDR resize bright res failed: {s}", .{@errorName(err)});
            return;
        };
        var new_blur_h: z.shader.Resources(hdr_blur_fs_io) = z.shader.Resources(hdr_blur_fs_io).init(
            self.allocator,
            frame.gpu,
            .{
                .initial_ubo = .{ .dir = vec4(1.65 / half_width_f, 0.0, 0.0, 0.0) },
                .src = hdr_targets.bloom_a.asTexture(),
            },
        ) catch |err| {
            new_bright.deinit();
            hdr_targets.deinit();
            std.log.warn("cubyz HDR resize blur_h res failed: {s}", .{@errorName(err)});
            return;
        };
        var new_blur_v: z.shader.Resources(hdr_blur_fs_io) = z.shader.Resources(hdr_blur_fs_io).init(
            self.allocator,
            frame.gpu,
            .{
                .initial_ubo = .{ .dir = vec4(0.0, 1.65 / half_height_f, 0.0, 0.0) },
                .src = hdr_targets.bloom_b.asTexture(),
            },
        ) catch |err| {
            new_blur_h.deinit();
            new_bright.deinit();
            hdr_targets.deinit();
            std.log.warn("cubyz HDR resize blur_v res failed: {s}", .{@errorName(err)});
            return;
        };
        var new_god_rays: z.shader.Resources(god_rays_fs_io) = z.shader.Resources(god_rays_fs_io).init(
            self.allocator,
            frame.gpu,
            .{
                .initial_ubo = null,
                .scene = hdr_targets.scene.asTexture(),
                .sun_shadow = self.sun_shadow_rt.asTexture(),
            },
        ) catch |err| {
            new_blur_v.deinit();
            new_blur_h.deinit();
            new_bright.deinit();
            hdr_targets.deinit();
            std.log.warn("cubyz HDR resize god_rays res failed: {s}", .{@errorName(err)});
            return;
        };
        const new_comp: z.shader.Resources(hdr_comp_fs_io) = z.shader.Resources(hdr_comp_fs_io).init(
            self.allocator,
            frame.gpu,
            .{
                .initial_ubo = .{
                    .params = vec4(1.0, 0.0, 0.0, 1.0),
                    .fire_glow = vec4(0.0, 0.0, 0.0, 0.0),
                    .flare_params = vec4(0.5, 0.5, 0.0, aspect),
                    .flare_color = vec4(1.15, 0.95, 0.72, 0.0),
                    .texel_sizes = vec4(
                        1.0 / quarter_width_f,
                        1.0 / quarter_height_f,
                        1.0 / _f32(@max(target_width, 1)),
                        1.0 / _f32(@max(target_height, 1)),
                    ),
                    .film_params = vec4(0.0, 1.0, 1.0, 1.0),
                    .screen_dims = vec4(_f32(@max(target_width, 1)), _f32(@max(target_height, 1)), 0.0, 0.0),
                },
                .scene = hdr_targets.scene.asTexture(),
                .bloom = hdr_targets.bloom_a.asTexture(),
                .god_rays = hdr_targets.god_rays.asTexture(),
            },
        ) catch |err| {
            new_god_rays.deinit();
            new_blur_v.deinit();
            new_blur_h.deinit();
            new_bright.deinit();
            hdr_targets.deinit();
            std.log.warn("cubyz HDR resize comp res failed: {s}", .{@errorName(err)});
            return;
        };

        self.hdr_comp_fs_res.deinit();
        self.god_rays_fs_res.deinit();
        self.bloom_blur_v_fs_res.deinit();
        self.bloom_blur_h_fs_res.deinit();
        self.bloom_bright_fs_res.deinit();
        self.god_rays_rt.deinit();
        self.bloom_b_rt.deinit();
        self.bloom_a_rt.deinit();
        self.hdr_scene_rt.deinit();

        self.hdr_scene_rt = hdr_targets.scene;
        self.bloom_a_rt = hdr_targets.bloom_a;
        self.bloom_b_rt = hdr_targets.bloom_b;
        self.god_rays_rt = hdr_targets.god_rays;
        self.bloom_bright_fs_res = new_bright;
        self.bloom_blur_h_fs_res = new_blur_h;
        self.bloom_blur_v_fs_res = new_blur_v;
        self.god_rays_fs_res = new_god_rays;
        self.hdr_comp_fs_res = new_comp;
        self.hdr_width = target_width;
        self.hdr_height = target_height;
        self.bloom_primed = false;
        self.god_rays_primed = false;
        self.hiker_outline.ensureTarget(frame, target_width, target_height);
    }

    /// Upgrade `cull_pipe` from the CPU fallback to GPU compute borrowing `indirect_cmds_buf`.
    /// Called by `ClientApp.initState` (`cubyz.zig`) right after `app_state.world_renderer` lands at
    /// its final address so `&self.indirect_loan_count` stays valid for the lifetime of the app.
    ///
    /// NOT ON A QUALCOMM GPU: there the CPU keeps making the list. On an Adreno 7xx (Galaxy S23 FE, Android 16,
    /// Chrome 159, Dec 23) the device was lost within two seconds of the first indirect draws, at full and at quarter
    /// resolution; with the kernel running but its list not drawn, and with the CPU's list, everything ran at 60 fps.
    pub fn attachGpuCullPipe(self: *WorldRenderer, frame: *z.Frame) !void {
        var gpu_name_buf: [192]u8 = undefined;
        const gpu_name: []const u8 = z.wgpu.adapterInfo(&gpu_name_buf);
        const loses_device_on_indirect_draws: bool = findIgnoreCase(gpu_name, "qualcomm") != null;
        if (!self.caps.flags.indirect_first_instance or loses_device_on_indirect_draws) {
            return;
        }
        const indirect_bytes: u64 = @as(u64, cubyz_compute.max_chunk_slots) * 4 * @sizeOf(u32);
        self.indirect_loan_count = 1;
        errdefer self.indirect_loan_count = 0;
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
            frame.gpu.device,
            frame.gpu.queue,
            &.{.{ .name = "buildChunkIndirectDraws", .wgsl = cull_wgsl }},
            &borrowed,
        );
        self.descriptors_dirty = true;
    }

    /// Destroy every pipeline, bind-group resource, staging buffer, GPU buffer, render target, and
    /// texture atlas in strict reverse dependency order. Called by `ClientApp.deinitState` (`cubyz.zig`).
    pub fn deinit(self: *WorldRenderer) void {
        self.video_overlay.deinit();
        self.dropBouncedPicture();
        self.cull_pipe.deinit();
        self.flora.deinit();
        self.stream_fluid.deinit();
        self.weather.deinit();
        self.hiker_outline.deinit();
        self.hdr_comp_pipe.deinit();
        self.god_rays_pipe.deinit();
        self.bloom_blur_pipe.deinit();
        self.bloom_bright_pipe.deinit();
        self.hdr_comp_fs_res.deinit();
        self.god_rays_fs_res.deinit();
        self.bloom_blur_v_fs_res.deinit();
        self.bloom_blur_h_fs_res.deinit();
        self.bloom_bright_fs_res.deinit();
        self.sel_pipeline.deinit();
        self.sel_fs_res.deinit();
        self.sel_vs_res.deinit();
        self.sky_pipeline.deinit();
        self.sky_fs_res.deinit();
        self.sky_vs_res.deinit();
        self.haze_pipeline.deinit();
        self.entity_pipeline.deinit();
        self.entity_held_fs_res.deinit();
        self.entity_held_vs_res.deinit();
        self.entity_world_fs_res.deinit();
        self.entity_world_vs_res.deinit();
        self.chunk_trans_alpha_pipe.deinit();
        self.chunk_trans_dual_pipe.deinit();
        self.chunk_trans_alpha_fs_res.deinit();
        self.chunk_trans_dual_fs_res.deinit();
        self.water_surface.deinit();
        self.chunk_trans_vs_res.deinit();
        self.chunk_pipeline.deinit();
        self.chunk_fs_res.deinit();
        self.chunk_vs_res.deinit();
        self.sun_shadow_pipeline.deinit();
        self.sun_shadow_vs_res.deinit();

        self.horizon_cover_scratch.deinit(self.allocator);
        self.horizon_culler.deinit(self.allocator);
        self.pos_to_slot.deinit(self.allocator);
        self.allocator.free(self.staging_held_boxes);
        self.allocator.free(self.staging_world_boxes);
        self.allocator.free(self.staging_opaque_draws);
        self.allocator.free(self.staging_trans_draws);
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
        self.sun_shadow_rt.deinit();
        self.fire_occ_atlas.deinit();
        self.god_rays_rt.deinit();
        self.bloom_b_rt.deinit();
        self.bloom_a_rt.deinit();
        self.hdr_scene_rt.deinit();
        self.icon_baker.deinit();
        self.block_atlas.deinit();
        self.transparent_arena.deinit();
        self.faces_arena.deinit();
    }

    /// Wipe all resident chunk slots and reset both GPU face arenas in O(1).
    /// Called by `ClientApp.tearDownActiveWorld` (`cubyz.zig`) when switching worlds or returning to title.
    pub fn clearChunks(self: *WorldRenderer) void {
        @memset(self.slots, .{});
        self.faces_arena.reset();
        self.transparent_arena.reset();
        self.pos_to_slot.clearRetainingCapacity();
        self.active_slot_high_water = 0;
        self.resident_chunk_count = 0;
        self.last_synced_mesh_revision = 0;
        self.last_uploaded_origin = .{ 0x7FFF_FFFF, 0, 0 };
        self.flora.reset();
        self.fire_occ_atlas.has_data = false;
        self.shadow_view = null;
        self.is_bounced_old = true;
        self.descriptors_dirty = true;
        self.last_stats = .{};
        self.stream_fluid.resetWorld();
        self.water_surface.resetWorld();
    }

    fn dropBouncedPicture(self: *WorldRenderer) void {
        if (self.bounced) |*picture| {
            picture.deinit();
        }
        self.bounced = null;
        self.is_bounced_old = false;
        self.has_bounced_failed = false;
    }

    /// Lets the light that bounces do its part of a frame, and returns what the shaders need of it: null while there is
    /// none to show.
    fn stepBouncedLight(
        self: *WorldRenderer,
        frame: *z.Frame,
        wish: BouncedLightWish,
        eye: bounced_light.Eye,
        hour: bounced_light.Hour,
        lamps: []const backcountry.ClusteredFireLight,
    ) ?bounced_light.ShaderSettings {
        if (self.has_bounced_failed) {
            return null;
        }
        if (self.bounced == null) {
            self.bounced = BouncedPicture.init(self.allocator, frame.gpu, .{
                .faces_layout = self.chunk_vs_res.bg_layouts[0],
                .boxes_layout = self.entity_world_vs_res.bg_layouts[0],
                .boxes = self.entity_world_buf,
                .ground_atlas = self.block_atlas.ground_tex,
                .boxes_atlas = self.block_atlas.boxes_tex,
                .sun_shadow = self.sun_shadow_rt.asTexture(),
                .fire_occ = self.fire_occ_atlas.wgpu_tex,
            }, wish.detail) catch |err| {
                self.giveUpBouncedLight(err);
                return null;
            };
        }
        return self.bounced.?.light.step(wish.meshes, eye, hour, lamps, frame.time.delta_time) catch |err| {
            self.giveUpBouncedLight(err);
            return null;
        };
    }

    fn giveUpBouncedLight(self: *WorldRenderer, err: anyerror) void {
        std.log.warn("cubyz: no light that bounces in this world: {s}", .{@errorName(err)});
        self.has_bounced_failed = true;
    }

    /// Return the existing GPU slot index for `pos`, or claim the lowest free slot in `self.slots`.
    /// Called by `syncMeshes` when uploading a chunk mesh that is not yet resident on the GPU.
    fn acquireSlot(self: *WorldRenderer, pos: voxel.ChunkPosition) Allocator.Error!?u32 {
        if (self.pos_to_slot.get(pos)) |existing| {
            return existing;
        }
        var slot_index: u32 = 0;
        while (slot_index < self.slots.len) : (slot_index += 1) {
            if (!self.slots[slot_index].active) {
                self.slots[slot_index] = .{
                    .pos = pos,
                    .active = true,
                };
                try self.pos_to_slot.put(self.allocator, pos, slot_index);
                if (slot_index + 1 > self.active_slot_high_water) {
                    self.active_slot_high_water = slot_index + 1;
                }
                return slot_index;
            }
        }
        return null;
    }

    /// A number that is another one as soon as a chunk in the box at `corner` comes, goes, or has a block changed: the
    /// revisions of their meshes, one after the other. Chunks without a face count as gone.
    fn landStateInBox(self: *const WorldRenderer, corner: [3]i32) u64 {
        const chunks: fire_occupancy.ChunksInBox = .of(corner);
        var state: u64 = 0;
        for (0..chunks.total()) |number| {
            const revision: u64 = if (self.pos_to_slot.get(chunks.at(number))) |slot_index|
                self.slots[slot_index].uploaded_revision
            else
                0;
            state = state *% 0x9E37_79B9_7F4A_7C15 +% revision;
        }
        return state;
    }

    /// Upload one chunk's opaque or transparent face slice into `arena`, reusing its existing span
    /// in place whenever it fits with <= 2x slack so single-block edits rarely churn the free list.
    /// Called twice per dirty chunk by `syncMeshes`.
    fn uploadArenaSlotFaces(
        arena: *GpuFaceArena,
        queue: z.wgpu.QueueHandle,
        span: *ArenaSpan,
        face_count: *u32,
        faces: []const meshing.FaceData,
    ) Allocator.Error!bool {
        const needed_count: u32 = @intCast(faces.len);
        if (needed_count == 0) {
            if (span.count > 0) {
                try arena.free(span.*);
                span.* = .{ .offset = 0, .count = 0 };
            }
            face_count.* = 0;
            return true;
        }
        // Reuse existing arena span in-place when capacity fits without excessive slack (<= 2x).
        const reusable_span: bool = span.count >= needed_count and span.count <= needed_count * 2;
        if (reusable_span) {
            arena.uploadFaces(queue, span.*, faces);
            face_count.* = needed_count;
            return true;
        }
        if (span.count > 0) {
            try arena.free(span.*);
            span.* = .{ .offset = 0, .count = 0 };
        }
        if (arena.alloc(needed_count)) |new_span| {
            arena.uploadFaces(queue, new_span, faces);
            span.* = new_span;
            face_count.* = needed_count;
            return true;
        }
        face_count.* = 0;
        return false;
    }

    /// Synchronize dirty CPU meshes (both opaque terrain and transparent water/glass) into our two
    /// persistent GPU face arenas.
    ///
    /// Called once right after world launch by `ClientApp.launchSessionWithWorld` and then once per
    /// active frame by `ClientApp.stepPlayerAndWorldInteractions` (`cubyz.zig`). Short-circuits in
    /// O(1) whenever `meshes.next_revision` has not moved since the last complete upload. Any chunk
    /// that was mined completely empty gives back its GPU arena spans and slot, shrinking
    /// `active_slot_high_water` so the frustum-cull dispatch never scans dead trailing slots.
    pub fn syncMeshes(
        self: *WorldRenderer,
        queue: z.wgpu.QueueHandle,
        meshes: *const meshing.MeshStorage,
    ) Allocator.Error!void {
        if (meshes.next_revision == self.last_synced_mesh_revision) {
            return;
        }

        var any_upload: bool = false;
        var any_slot_changed: bool = false;
        var all_uploaded_ok: bool = true;

        // 0. Reclaim GPU arena spans and slots for distant chunks evicted from CPU `MeshStorage`.
        var evict_idx: u32 = 0;
        while (evict_idx < self.active_slot_high_water) : (evict_idx += 1) {
            const slot: *GpuChunkSlot = &self.slots[evict_idx];
            if (!slot.active) {
                continue;
            }
            if (!meshes.entries.contains(slot.pos)) {
                const evicted_pos: voxel.ChunkPosition = slot.pos;
                if (slot.opaque_span.count > 0) {
                    try self.faces_arena.free(slot.opaque_span);
                }
                if (slot.transparent_span.count > 0) {
                    try self.transparent_arena.free(slot.transparent_span);
                }
                slot.* = .{};
                _ = self.pos_to_slot.remove(evicted_pos);
                any_slot_changed = true;
            }
        }
        while (self.active_slot_high_water > 0 and !self.slots[self.active_slot_high_water - 1].active) {
            self.active_slot_high_water -= 1;
        }

        var entry_iter: meshing.MeshStorage.EntryMap.Iterator = meshes.entries.iterator();
        while (entry_iter.next()) |entry| {
            const chunk_pos: voxel.ChunkPosition = entry.key_ptr.*;
            const cpu_mesh: *const meshing.ChunkMeshEntry = entry.value_ptr.*;
            const maybe_slot: ?u32 = self.pos_to_slot.get(chunk_pos);
            const has_any_faces: bool = cpu_mesh.opaque_faces.items.len > 0 or
                cpu_mesh.transparent_faces.items.len > 0;
            if (maybe_slot) |slot_index| {
                if (self.slots[slot_index].is_hidden != cpu_mesh.is_hidden) {
                    self.slots[slot_index].is_hidden = cpu_mesh.is_hidden;
                    any_slot_changed = true;
                }
            }
            const needs_upload: bool = if (maybe_slot) |slot_index|
                self.slots[slot_index].uploaded_revision != cpu_mesh.revision
            else
                has_any_faces;

            if (!needs_upload) {
                continue;
            }

            // Recycle slots whose chunks became completely empty (e.g. mined out).
            if (!has_any_faces) {
                if (maybe_slot) |slot_index| {
                    const slot: *GpuChunkSlot = &self.slots[slot_index];
                    if (slot.opaque_span.count > 0) {
                        try self.faces_arena.free(slot.opaque_span);
                    }
                    if (slot.transparent_span.count > 0) {
                        try self.transparent_arena.free(slot.transparent_span);
                    }
                    slot.* = .{};
                    _ = self.pos_to_slot.remove(chunk_pos);
                    while (self.active_slot_high_water > 0 and
                        !self.slots[self.active_slot_high_water - 1].active)
                    {
                        self.active_slot_high_water -= 1;
                    }
                    any_slot_changed = true;
                }
                continue;
            }

            if (!any_upload) {
                z.wgpu.beginUploadBatch(queue);
                any_upload = true;
            }

            const slot_index: u32 = (try self.acquireSlot(chunk_pos)) orelse {
                all_uploaded_ok = false;
                continue;
            };
            const slot: *GpuChunkSlot = &self.slots[slot_index];
            const opaque_ok: bool = try uploadArenaSlotFaces(
                &self.faces_arena,
                queue,
                &slot.opaque_span,
                &slot.opaque_face_count,
                cpu_mesh.opaque_faces.items,
            );
            const transparent_ok: bool = try uploadArenaSlotFaces(
                &self.transparent_arena,
                queue,
                &slot.transparent_span,
                &slot.transparent_face_count,
                cpu_mesh.transparent_faces.items,
            );
            slot.direction_ends = if (opaque_ok)
                land_draws.directionEnds(cpu_mesh.opaque_faces.items)
            else
                @splat(0);
            slot.bounds = cpu_mesh.bounds;
            slot.is_hidden = cpu_mesh.is_hidden;
            if (opaque_ok and transparent_ok) {
                slot.uploaded_revision = cpu_mesh.revision;
            } else {
                all_uploaded_ok = false;
            }
            any_slot_changed = true;
        }

        if (any_upload) {
            z.wgpu.endUploadBatch(queue);
        }
        if (any_slot_changed) {
            self.land_change += 1;
            self.descriptors_dirty = true;
        }
        if (all_uploaded_ok) {
            self.last_synced_mesh_revision = meshes.next_revision;
        }
    }

    /// Pack every resident slot's chunk corner, tight AABB, and opaque draw range into CPU staging
    /// arrays and upload them to `chunk_desc_buf` plus the `cull_pipe` storage buffers. The corner
    /// is in whole blocks from the floating origin, as low as the chunk is drawn, with its voxels'
    /// width in w (`shaders/block_size.zig`); the AABB is in meters.
    ///
    /// Called lazily by `renderWorld` only when `syncMeshes` marked `descriptors_dirty` or when
    /// `phys_world.floating_origin` shifted -- so on quiet frames with no chunk loads or origin
    /// rebases, zero descriptor bytes cross the PCIe/WebGPU bus.
    fn rebuildAndUploadChunkDescriptors(
        self: *WorldRenderer,
        queue: z.wgpu.QueueHandle,
        floating_origin: [3]i32,
    ) void {
        const slot_count: u32 = self.active_slot_high_water;
        var resident_count: u32 = 0;
        self.horizon_cover_scratch.clearRetainingCapacity();
        var cover_ok: bool = true;
        var slot_index: u32 = 0;
        while (slot_index < slot_count) : (slot_index += 1) {
            const slot: GpuChunkSlot = self.slots[slot_index];
            const range_base: usize = @as(usize, slot_index) * 4;
            const visible_lod: bool = slot.active and !slot.is_hidden;
            const has_opaque: bool = visible_lod and slot.opaque_face_count > 0 and slot.bounds.has_geometry;
            const has_trans: bool = visible_lod and slot.transparent_face_count > 0;
            if (has_opaque or has_trans) {
                resident_count += 1;
                if (cover_ok) {
                    self.horizon_cover_scratch.append(self.allocator, .{
                        .pos = slot.pos,
                        .solid_cover = slot.bounds.solid_cover,
                    }) catch {
                        cover_ok = false;
                    };
                }
                const chunk_row: Vec = vec4(
                    _f32(slot.pos.world_x - floating_origin[0] * voxel.blocks_per_m),
                    _f32(slot.pos.world_y - floating_origin[1] * voxel.blocks_per_m),
                    _f32(slot.pos.world_z - floating_origin[2] * voxel.blocks_per_m - slot.pos.drawnLowerBy()),
                    _f32(slot.pos.voxel_size),
                );
                self.staging_origins[slot_index] = chunk_row;

                if (has_opaque) {
                    const box: BoxInMeters =
                        .ofChunkPart(chunk_row, slot.bounds.min_local, slot.bounds.max_local);
                    self.staging_aabb_min[slot_index] = vec4(box.low[0], box.low[1], box.low[2], chunk_row[3]);
                    self.staging_aabb_max[slot_index] = vec4(box.high[0], box.high[1], box.high[2], 1.0);
                    self.staging_ranges[range_base + 0] = slot.opaque_face_count * 6;
                    self.staging_ranges[range_base + 1] = slot.opaque_span.offset * 6;
                    self.staging_ranges[range_base + 2] = slot_index;
                    self.staging_ranges[range_base + 3] = 0;
                } else {
                    self.staging_aabb_min[slot_index] = vec4(0.0, 0.0, 0.0, 1.0);
                    self.staging_aabb_max[slot_index] = vec4(0.0, 0.0, 0.0, 0.0);
                    self.staging_ranges[range_base + 0] = 0;
                    self.staging_ranges[range_base + 1] = 0;
                    self.staging_ranges[range_base + 2] = slot_index;
                    self.staging_ranges[range_base + 3] = 0;
                }
            } else {
                self.staging_origins[slot_index] = vec4(0.0, 0.0, 0.0, 1.0);
                self.staging_aabb_min[slot_index] = vec4(0.0, 0.0, 0.0, 1.0);
                self.staging_aabb_max[slot_index] = vec4(0.0, 0.0, 0.0, 0.0);
                self.staging_ranges[range_base + 0] = 0;
                self.staging_ranges[range_base + 1] = 0;
                self.staging_ranges[range_base + 2] = slot_index;
                self.staging_ranges[range_base + 3] = 0;
            }
        }

        if (cover_ok) {
            self.horizon_culler.rebuild(
                self.allocator,
                self.horizon_cover_scratch.items,
                floating_origin,
            ) catch {
                self.horizon_culler.columns.clearRetainingCapacity();
            };
        } else {
            self.horizon_culler.columns.clearRetainingCapacity();
        }

        self.resident_chunk_count = resident_count;
        self.last_uploaded_origin = floating_origin;
        self.descriptors_dirty = false;

        if (slot_count > 0) {
            z.wgpu.queueWriteBuffer(
                queue,
                self.chunk_desc_buf,
                0,
                sliceAsBytes(self.staging_origins[0..slot_count]),
            );
        }
    }

    /// Render the full 3D scene for one frame: lazy descriptor upload -> GPU/CPU frustum cull and
    /// back-to-front transparent chunk sort -> entity & physics rigid-body upload -> HDR scene pass
    /// (sky dome, vertex-pulled opaque chunks, 3D world entities, dual-source/alpha water & glass,
    /// targeted block highlight, depth-sliced held tool) -> half-res separable Gaussian bloom ->
    /// ACES/underwater HDR composite -> restoring 2D batch state for the HUD.
    ///
    /// `target_box` is what the player's hand is about to take, framed.
    ///
    /// `view_distance_m` is where the distance fog is complete, and nothing is drawn beyond it: it must lie inside
    /// the loaded ground (`streaming.zig`'s `viewDistanceM`), or the last chunks are seen to end.
    ///
    /// `resolution_scale` is the scene's width and height in window pixels: under 1 it is drawn smaller and stretched
    /// over the window, with the HUD still at full resolution.
    ///
    /// `changes` is how the frame differs while the costs of its parts are measured (`frame_costs.zig`).
    ///
    /// Optional close third-person camera override and local hiker silhouette segments passed to
    /// `WorldRenderer.renderWorld`. When non-null, renders from `camera` and skips the 1P held
    /// viewmodel; Neon2's Step 7a dark-ink/thin-light-rim outline pass hooks directly onto
    /// `hiker_segments` and `camera.outline_alpha`.
    pub const LocalViewOverride = struct {
        camera: camera.CameraFrame,
        hiker_segments: []const hiker.OutlineSegment = &.{},
    };

    /// Highlight frame around a voxel cell: warm cream when targeting standing land to break,
    /// luminous jade glow when aiming a carried physical cube at a valid weld cell.
    pub const TargetBox = struct {
        box: voxel.BlockBox,
        is_placement: bool = false,
    };

    /// Per-frame local active waterfall/stream settings and dynamic splash obstacles passed into `renderWorld`.
    pub const StreamViewOptions = struct {
        detail: stream_fluid.StreamDetail = .auto,
        is_phone: bool = false,
        allow_auto_adapt: bool = true,
        whole_frame_ms: f32 = 16.67,
        obstacles: []const stream_chute.WaterObstacle = &.{},
        player_vel: Vec3 = .{ 0.0, 0.0, 0.0 },
        splash_bodies: []const water_surface.DynamicSplashBody = &.{},
    };

    /// Called once per frame by `ClientApp.updateFrame` (`cubyz.zig`) whenever a 3D world is active.
    pub fn renderWorld(
        self: *WorldRenderer,
        frame: *z.Frame,
        world: *const world_sim.ServerWorld,
        phys_world: *const physics.VoxelPhysicsWorld,
        fx: *const entities_fx.WorldFxState,
        bc: *const backcountry.BackcountryState,
        falls: *const felling.Falls,
        things_store: *const things.ThingStore,
        rabbit_world: *const rabbits.RabbitWorld,
        aimed_snare_pile: ?rabbits.MakeSnarePile,
        held_stack: items.ItemStack,
        target_box: ?TargetBox,
        day_phase: f32,
        fov_degrees: f32,
        view_distance_m: f32,
        resolution_scale: f32,
        bloom_enabled: bool,
        shadows_enabled: bool,
        eye: *const eye_adaptation.EyeAdaptation,
        bounced_light_wish: ?BouncedLightWish,
        changes: frame_costs.Changes,
        quality_budgets: quality_scaler.QualityBudgets,
        local_view: ?LocalViewOverride,
        stream_opts: StreamViewOptions,
    ) void {
        if (self.is_bounced_old) {
            self.dropBouncedPicture();
        }
        const screen_width: f32 = @max(frame.window.widthf(), 1.0);
        const screen_height: f32 = @max(frame.window.heightf(), 1.0);
        const aspect: f32 = screen_width / screen_height;
        const fov_y_rad: f32 = physics.verticalFov(fov_degrees, aspect);

        // In steps of a twentieth, so that dragging the setting's slider does not build new targets every frame.
        const effective_scale: f32 = if (changes.resolution == 1.0)
            resolution_scale * quality_budgets.resolution_mul
        else
            resolution_scale;
        const scale: f32 = @max(@round(effective_scale * 20.0) / 20.0, 0.35);
        const window_width: f32 = if (frame.gpu.depth_width > 0) _f32(frame.gpu.depth_width) else screen_width;
        const window_height: f32 = if (frame.gpu.depth_height > 0) _f32(frame.gpu.depth_height) else screen_height;
        const target_width: u32 = @max(trunci(u32, window_width * scale), 1);
        const target_height: u32 = @max(trunci(u32, window_height * scale), 1);
        self.ensureHdrTargets(frame, target_width, target_height);

        const floating_origin: [3]i32 = phys_world.floating_origin;
        const eye_pos3: Vec3 = if (local_view) |view|
            view.camera.eyeLocal(floating_origin)
        else
            phys_world.eyePositionLocal();
        const look_forward3: Vec3 = if (local_view) |view|
            view.camera.look_dir
        else
            phys_world.lookForward();
        const eye_pos: Vec = vec(eye_pos3[0], eye_pos3[1], eye_pos3[2]);
        const look_forward: Vec = vec(look_forward3[0], look_forward3[1], look_forward3[2]);
        const world_up: Vec = vec(0.0, 0.0, 1.0);
        const cam_right: Vec = normalize3(cross(look_forward, world_up));
        const cam_up: Vec = normalize3(cross(cam_right, look_forward));

        const view_mat: Mat = lookAtRh(eye_pos, eye_pos + look_forward, world_up);
        const proj_mat: Mat = perspectiveFovRh(fov_y_rad, aspect, physics.camera_near_m, view_distance_m);
        const view_proj: Mat = mulMat(proj_mat, view_mat);
        const frustum_planes: [6]Vec = extractFrustumPlanes(view_proj);
        const weather_snap: weather_fx.WeatherSnapshot = self.weather.stepAndSyncShelter(
            frame.gpu,
            world,
            floating_origin,
            eye_pos3,
            look_forward3,
            frame.time.time,
            frame.time.delta_time,
        );
        self.flora.syncIfDirty(
            frame.gpu,
            world,
            floating_origin,
            eye_pos3,
            self.last_synced_mesh_revision,
            effective_scale,
            quality_budgets.flora_density,
        );
        const atmosphere: AtmospherePalette = applyWeatherToAtmosphere(evaluateAtmosphere(day_phase), weather_snap);
        const wind_params: Vec = vec4(
            weather_snap.wind_dir[0],
            weather_snap.wind_dir[1],
            weather_snap.wind_phase,
            weather_snap.foliage_sway_amp_m,
        );
        const wind_origin: Vec = weather_fx.packWindOrigin(floating_origin);
        const pixel_at_one_metre: f32 = 2.0 * tanRad(fov_y_rad * 0.5) / _f32(target_height);
        const view_axis: Vec = vec4(look_forward3[0], look_forward3[1], look_forward3[2], pixel_at_one_metre);

        // Detect whether the camera eye is currently submerged inside a fluid voxel.
        const eye_place: [3]i32 = voxel.blockAtLocal(floating_origin, eye_pos3);
        const eye_block: voxel.Block = world.getLoadedBlock(eye_place[0], eye_place[1], eye_place[2]) orelse
            voxel.Block.air;
        const eye_in_water: bool = world.block_registry.blockSpec(eye_block.typ).is_fluid;

        // 1. Rebuild & upload chunk descriptors only when meshes changed or the floating origin shifted.
        const slot_count: u32 = self.active_slot_high_water;
        const origin_changed: bool = floating_origin[0] != self.last_uploaded_origin[0] or
            floating_origin[1] != self.last_uploaded_origin[1] or
            floating_origin[2] != self.last_uploaded_origin[2];
        if (self.descriptors_dirty or origin_changed) {
            self.rebuildAndUploadChunkDescriptors(frame.gpu.queue, floating_origin);
        }

        // 2. Unified CPU frustum + 4x4 ground-horizon culling for every platform (desktop, web, and phone):
        //    collect frustum-visible opaque and transparent chunks, sweep near-to-far against the cached 4x4 solid
        //    ground horizon, then sort opaque chunks nearest-first (hardware Early-Z) and transparent chunks
        //    farthest-first (back-to-front blending).
        var visible_chunks: u32 = 0;
        var drawn_faces: u64 = 0;
        var transparent_faces: u64 = 0;
        var land_draw_count: u32 = 0;
        var opaque_draw_count: usize = 0;
        var trans_draw_count: usize = 0;
        var max_cand_d_min: f32 = 0.0;
        if (slot_count > 0 and changes.has_land) {
            var slot_index: u32 = 0;
            while (slot_index < slot_count) : (slot_index += 1) {
                const slot: GpuChunkSlot = self.slots[slot_index];
                if (!slot.active or slot.is_hidden) {
                    continue;
                }
                if (self.staging_aabb_max[slot_index][3] > 0.5) {
                    const aabb_min: Vec = self.staging_aabb_min[slot_index];
                    const aabb_max: Vec = self.staging_aabb_max[slot_index];
                    const box: BoxInMeters = .{
                        .low = .{ aabb_min[0], aabb_min[1], aabb_min[2] },
                        .high = .{ aabb_max[0], aabb_max[1], aabb_max[2] },
                    };
                    if (aabbVisibleInFrustum(frustum_planes, eye_pos3, box)) {
                        const cand: ChunkDrawItem = .fromBox(slot_index, eye_pos3, box.low, box.high);
                        max_cand_d_min = @max(max_cand_d_min, cand.d_min);
                        self.staging_opaque_draws[opaque_draw_count] = cand;
                        opaque_draw_count += 1;
                    }
                }
                if (slot.transparent_face_count > 0) {
                    const box: BoxInMeters = .ofChunk(self.staging_origins[slot_index]);
                    if (aabbVisibleInFrustum(frustum_planes, eye_pos3, box)) {
                        const cand: ChunkDrawItem = .fromBoxCenter(slot_index, eye_pos3, box.low, box.high);
                        max_cand_d_min = @max(max_cand_d_min, cand.d_min);
                        self.staging_trans_draws[trans_draw_count] = cand;
                        trans_draw_count += 1;
                    }
                }
            }
            if (opaque_draw_count > 0 or trans_draw_count > 0) {
                self.horizon_culler.prepareOccluders(
                    self.allocator,
                    frustum_planes,
                    eye_pos3,
                    max_cand_d_min,
                ) catch {
                    self.horizon_culler.occluders.clearRetainingCapacity();
                };
                opaque_draw_count = self.horizon_culler.cullSweep(
                    eye_pos3,
                    self.staging_opaque_draws[0..opaque_draw_count],
                );
                trans_draw_count = self.horizon_culler.cullSweep(
                    eye_pos3,
                    self.staging_trans_draws[0..trans_draw_count],
                );
            }
            if (opaque_draw_count > 1) {
                std.sort.pdq(
                    ChunkDrawItem,
                    self.staging_opaque_draws[0..opaque_draw_count],
                    {},
                    ChunkDrawItem.lessDistSq,
                );
            }
            if (trans_draw_count > 1) {
                std.sort.pdq(
                    ChunkDrawItem,
                    self.staging_trans_draws[0..trans_draw_count],
                    {},
                    ChunkDrawItem.greaterDistSq,
                );
            }
        }

        // 3. Build and upload 3D world entities in strict 3-tier priority so sparks/smoke can never
        //    evict co-op hikers, firewood, cooking food, trail flags, cairns, or flickering flames.
        var world_box_count_usize: usize = 0;
        fx.emitTier1RemoteHikers(floating_origin, self.staging_world_boxes, &world_box_count_usize);
        bc.emitTier1Boxes(phys_world, self.staging_world_boxes, &world_box_count_usize);
        const band_count: usize = bc.emitTrailFlags(
            phys_world,
            self.flora.roundTrunks(eye_pos3, effective_scale, quality_budgets.flora_density),
            self.flora.bandsToFill(),
            self.staging_world_boxes,
            &world_box_count_usize,
        );
        self.flora.setBands(frame.gpu, band_count);
        things_store.emitWorldBoxes(
            world.block_registry,
            phys_world,
            self.staging_world_boxes,
            &world_box_count_usize,
        );
        rabbit_world.emitWorldBoxes(
            world,
            phys_world,
            backcountry.worldTimeSec(world.world_time_ticks),
            aimed_snare_pile,
            self.staging_world_boxes,
            &world_box_count_usize,
        );
        bc.emitTier2Flames(phys_world, self.staging_world_boxes, &world_box_count_usize);
        phys_world.emitDynamicBodyInstances(world.block_registry, self.staging_world_boxes, &world_box_count_usize);
        if (world_box_count_usize < self.staging_world_boxes.len) {
            const fx_count: u32 = fx.buildWorldBoxInstances(
                world,
                floating_origin,
                self.staging_world_boxes[world_box_count_usize..],
            );
            world_box_count_usize += @intCast(fx_count);
        }
        falls.emitBoxes(floating_origin, self.staging_world_boxes, &world_box_count_usize);
        bc.emitTier3Particles(phys_world, self.staging_world_boxes, &world_box_count_usize);
        const solid_box_count: u32 = @intCast(world_box_count_usize);
        bc.emitHaze(phys_world, eye_pos3, self.staging_world_boxes, &world_box_count_usize);
        if (local_view) |view| {
            const outline_dpi_scale: f32 = _f32(target_width) / screen_width;
            self.hiker_outline.prepare(
                frame.gpu.queue,
                view.hiker_segments,
                floating_origin,
                view_proj,
                view.camera.outline_alpha,
                outline_dpi_scale,
            );
        } else {
            self.hiker_outline.prepare(frame.gpu.queue, &.{}, floating_origin, view_proj, 0.0, 1.0);
        }
        const world_box_count: u32 = @intCast(world_box_count_usize);
        if (world_box_count > 0) {
            z.wgpu.queueWriteBuffer(
                frame.gpu.queue,
                self.entity_world_buf,
                0,
                sliceAsBytes(self.staging_world_boxes[0..world_box_count]),
            );
        }
        const held_visual: entities_fx.HeldItemVisualState = .{
            .compass_needle_rel_yaw = bc.compass.needle_yaw,
            .active_flag_color = @backingInt(bc.active_flag_color),
            .match_flare_t = clamp01(bc.match_flare_timer / 0.55),
            .bow_drill_t = clamp01(bc.bow_drill_progress / 3.0),
        };
        const held_box_count: u32 = if (local_view != null) 0 else fx.buildHeldItemInstances(
            world.block_registry,
            world.item_registry,
            held_stack,
            held_visual,
            self.staging_held_boxes,
        );
        if (held_box_count > 0) {
            z.wgpu.queueWriteBuffer(
                frame.gpu.queue,
                self.entity_held_buf,
                0,
                sliceAsBytes(self.staging_held_boxes[0..held_box_count]),
            );
        }

        // 4. Push uniform buffers (with underwater Beer-Lambert marine fog override when submerged).
        const fog_end: f32 = if (eye_in_water) 22.0 else view_distance_m;
        const fog_start: f32 = if (eye_in_water) 3.0 else view_distance_m * 0.37;
        // The fog glows around the sun (its strength is in `active_fog_color`'s w) and around the moon (its strength
        // is in `active_sun_dir`'s w), as the sky behind it does. Under water it does not.
        const active_sun_dir: Vec = if (eye_in_water)
            vec4(atmosphere.sun_dir[0], atmosphere.sun_dir[1], atmosphere.sun_dir[2], 0.0)
        else
            atmosphere.sun_dir;
        const active_fog_color: Vec = if (eye_in_water)
            vec4(
                0.008 * atmosphere.day_brightness,
                0.095 * atmosphere.day_brightness,
                0.185 * atmosphere.day_brightness,
                0.0,
            )
        else
            vec4(
                atmosphere.horizon_color[0],
                atmosphere.horizon_color[1],
                atmosphere.horizon_color[2],
                atmosphere.sun_glow,
            );
        const active_sun_color: Vec = if (eye_in_water)
            vec4(atmosphere.sun_color[0] * 0.42, atmosphere.sun_color[1] * 0.84, atmosphere.sun_color[2], 1.0)
        else
            atmosphere.sun_color;
        const active_zenith: Vec = if (eye_in_water)
            vec4(
                0.005 * atmosphere.day_brightness,
                0.055 * atmosphere.day_brightness,
                0.130 * atmosphere.day_brightness,
                1.0,
            )
        else
            atmosphere.zenith_color;
        const active_ground: Vec = if (eye_in_water)
            vec4(
                0.003 * atmosphere.day_brightness,
                0.025 * atmosphere.day_brightness,
                0.065 * atmosphere.day_brightness,
                1.0,
            )
        else
            atmosphere.ground_color;
        const sea_z_m: f64 = voxel.heightOf(world.terrain_generator.sea_level_z);
        const eye_world_xy: Vec2 = .{
            @floatCast(_f64(floating_origin[0]) + _f64(eye_pos3[0])),
            @floatCast(_f64(floating_origin[1]) + _f64(eye_pos3[1])),
        };
        const lm_cell: [2]i32 = landmarks.cellOf(eye_world_xy);
        const target_mist_z_m: f32 = if (world.terrain_generator.landmarkIn(lm_cell[0], lm_cell[1])) |lm|
            (if (lm.hasLake()) @floatCast(voxel.heightOf(lm.water_z)) else @floatCast(sea_z_m))
        else
            @floatCast(sea_z_m);
        const mist_floor_z_m: f32 = if (self.valley_mist_z_m) |prev_z| blk: {
            const blend: f32 = 1.0 - exp(-@max(frame.time.delta_time, 0.0) * 1.5);
            const next_z: f32 = lerp(prev_z, target_mist_z_m, clamp01(blend));
            self.valley_mist_z_m = next_z;
            break :blk next_z;
        } else blk: {
            self.valley_mist_z_m = target_mist_z_m;
            break :blk target_mist_z_m;
        };
        const mist_base_local_z: f32 = @floatCast(_f64(mist_floor_z_m) - _f64(floating_origin[2]));
        const eye_above_mist_m: f32 = eye_pos3[2] - mist_base_local_z;
        // Slow atmospheric breathing wave so lake mist softly thickens and thins over time.
        const mist_breath: f32 = 0.80 + 0.25 * (0.5 + 0.5 * sinRad(frame.time.time * 0.045));
        const live_mist_density: f32 = if (eye_in_water) 0.0 else atmosphere.mist_density * mist_breath;
        const live_mist_falloff: f32 = atmosphere.mist_falloff_inv_m;

        // Pack valley mist parameters into unused `.w` slots shared across terrain, water, and world entities.
        const world_sun_color: Vec = vec4(
            active_sun_color[0],
            active_sun_color[1],
            active_sun_color[2],
            live_mist_density,
        );
        const world_sky_ambient: Vec = vec4(
            atmosphere.sky_ambient[0],
            atmosphere.sky_ambient[1],
            atmosphere.sky_ambient[2],
            mist_base_local_z,
        );
        const world_camera_pos: Vec = vec4(eye_pos3[0], eye_pos3[1], eye_pos3[2], live_mist_falloff);
        const tan_half_fov: f32 = tanRad(fov_y_rad * 0.5);

        self.sky_vs_res.writeUbo(.{
            .cam_forward_tan = vec4(look_forward[0], look_forward[1], look_forward[2], tan_half_fov),
            .cam_right_aspect = vec4(cam_right[0], cam_right[1], cam_right[2], aspect),
            .cam_up = vec4(cam_up[0], cam_up[1], cam_up[2], 0.0),
        });
        const cloud_steps_dial: f32 = if (effective_scale < 0.70)
            @min(quality_budgets.cloud_steps, 5.0)
        else
            quality_budgets.cloud_steps;
        self.sky_fs_res.writeUbo(.{
            .sun_dir = atmosphere.sun_dir,
            .zenith_color = vec4(active_zenith[0], active_zenith[1], active_zenith[2], live_mist_density),
            .horizon_color = active_fog_color,
            .ground_color = vec4(active_ground[0], active_ground[1], active_ground[2], live_mist_falloff),
            .params = vec4(frame.time.time, atmosphere.day_brightness, atmosphere.sunset_amount, atmosphere.sun_glow),
            .fog_range = vec4(fog_start, fog_end, eye_above_mist_m, if (eye_in_water) 1.0 else 0.0),
            .cloud_params = vec4(
                _f32(self.hdr_width),
                _f32(self.hdr_height),
                cloud_steps_dial,
                weather_snap.cloud_coverage,
            ),
            .storm_flash = vec4(
                weather_snap.lightning_dir[0],
                weather_snap.lightning_dir[1],
                weather_snap.lightning_flash,
                0.0,
            ),
        });

        // 4b. Cluster top 8 dynamic firelights (campfires + active match flare + held torch).
        var clustered_lights: [backcountry.max_clustered_fire_lights]backcountry.ClusteredFireLight = @splat(.{});
        const world_campfire_count: usize = bc.clusterFireLights(phys_world, eye_pos3, &clustered_lights);
        var fire_light_count: usize = world_campfire_count;

        const holding_torch: bool = switch (held_stack.payload) {
            .base_item => |id| id == world.item_registry.built_ins.torch,
            else => false,
        };
        const hand_anchor3: Vec3 = phys_world.eyePositionLocal();
        if (bc.match_flare_timer > 0.0 and fire_light_count < backcountry.max_clustered_fire_lights) {
            const flare_t: f32 = clamp01(bc.match_flare_timer / 0.55);
            const hand_x: f32 = hand_anchor3[0] + look_forward3[0] * 0.55;
            const hand_y: f32 = hand_anchor3[1] + look_forward3[1] * 0.55;
            const hand_z: f32 = hand_anchor3[2] + look_forward3[2] * 0.55 - 0.12;
            clustered_lights[fire_light_count] = .{
                .local_pos = .{ hand_x, hand_y, hand_z },
                .radius_m = 4.8,
                .color_rgb = .{ 1.0, 0.58, 0.20 },
                .intensity = 1.05 * flare_t,
            };
            fire_light_count += 1;
        } else if (holding_torch and fire_light_count < backcountry.max_clustered_fire_lights) {
            const flick: f32 = 1.0 + 0.06 * sinRad(frame.time.time * 16.5);
            const hand_x: f32 = hand_anchor3[0] + look_forward3[0] * 0.65;
            const hand_y: f32 = hand_anchor3[1] + look_forward3[1] * 0.65;
            const hand_z: f32 = hand_anchor3[2] + look_forward3[2] * 0.65 - 0.08;
            clustered_lights[fire_light_count] = .{
                .local_pos = .{ hand_x, hand_y, hand_z },
                .radius_m = 10.0,
                .color_rgb = .{ 1.0, 0.54, 0.18 },
                .intensity = 1.25 * flick,
            };
            fire_light_count += 1;
        }

        // Convert sRGB fire colors into scene-referred linear Rec.709 radiance (shared identically by shaders & GI!).
        var fire_pos_rad: [8]Vec = @splat(vec4(0.0, 0.0, 0.0, 0.0));
        var fire_col_int: [8]Vec = @splat(vec4(0.0, 0.0, 0.0, 0.0));
        var fl_i: usize = 0;
        while (fl_i < fire_light_count) : (fl_i += 1) {
            const cl_raw: backcountry.ClusteredFireLight = clustered_lights[fl_i];
            const lin_rgb: Vec3 = film_look.srgbToLinear3(.{
                cl_raw.color_rgb[0],
                cl_raw.color_rgb[1],
                cl_raw.color_rgb[2],
            });
            const lin_int: f32 = cl_raw.intensity * 2.10;
            clustered_lights[fl_i].color_rgb = .{ lin_rgb[0], lin_rgb[1], lin_rgb[2] };
            clustered_lights[fl_i].intensity = lin_int;
            // Dual-harmonic organic wood-crackle flicker so campfires breathe warmly across trunks & ripples.
            const fl_f: f32 = _f32(fl_i);
            const crackle: f32 = 1.0 + 0.065 * sinRad(frame.time.time * 11.4 + fl_f * 2.3) +
                0.035 * sinRad(frame.time.time * 24.7 + fl_f * 5.1);
            fire_pos_rad[fl_i] = vec4(cl_raw.local_pos[0], cl_raw.local_pos[1], cl_raw.local_pos[2], cl_raw.radius_m);
            fire_col_int[fl_i] = vec4(lin_rgb[0], lin_rgb[1], lin_rgb[2], lin_int * crackle);
        }
        // Nearest standing ground campfire feeds buoyant rising HDR embers/sparks in `weather_particle_vs`.
        const nearest_campfire_source: Vec = if (world_campfire_count > 0)
            vec4(
                clustered_lights[0].local_pos[0],
                clustered_lights[0].local_pos[1],
                clustered_lights[0].local_pos[2],
                clustered_lights[0].intensity,
            )
        else
            vec4(0.0, 0.0, 0.0, 0.0);

        // The blocks around the nearest fire, for its shadows.
        var shadow_meta: Vec = vec4(0.0, 0.0, 0.0, 0.0);
        if (shadows_enabled and fire_light_count > 0) {
            const fire_block: [3]i32 = voxel.blockAtLocal(floating_origin, clustered_lights[0].local_pos);
            // The box stays where it is until the fire has moved off its middle.
            const is_box_right: bool = self.fire_occ_atlas.has_data and
                fire_occupancy.holdsReachOf(self.fire_occ_atlas.corner, fire_block);
            const box_corner: [3]i32 = if (is_box_right)
                self.fire_occ_atlas.corner
            else
                fire_occupancy.cornerFor(fire_block);
            self.fire_occ_atlas.show(frame.gpu.queue, world, box_corner, self.landStateInBox(box_corner));
            const box_corner_m: Vec3 = voxel.localCornerOf(floating_origin, box_corner);
            shadow_meta = vec4(box_corner_m[0], box_corner_m[1], box_corner_m[2], 1.0);
        }

        // 4c. Directional sun/moon texel-snapped orthographic shadow map (`1024x1024 rgba16_float`).
        const moon_active: bool = atmosphere.sun_dir[2] < 0.0;
        const raw_shadow_dir: Vec = if (moon_active)
            vec4(-atmosphere.sun_dir[0], -atmosphere.sun_dir[1], -atmosphere.sun_dir[2], 0.0)
        else
            atmosphere.sun_dir;
        const sun_shadow_active: bool = shadows_enabled and !eye_in_water;
        const shadow_view: land_draws.ShadowView = .{
            .eye = eye_pos3,
            .toward_light = .{ raw_shadow_dir[0], raw_shadow_dir[1], raw_shadow_dir[2] },
            .floating_origin = floating_origin,
            .land_change = self.land_change,
        };
        self.frames_since_shadow +|= 1;
        const stride_ready: bool = !self.shadow_primed or self.frames_since_shadow >= quality_budgets.shadow_stride;
        const is_shadow_due: bool = changes.draws_shadows_every_frame or
            (stride_ready and land_draws.isShadowDue(self.shadow_view, shadow_view, self.frames_since_shadow));

        if (sun_shadow_active and slot_count > 0 and is_shadow_due) {
            const sun_light_vp: Mat = computeTexelSnappedLightVp(eye_pos, raw_shadow_dir);
            self.shadow_view = shadow_view;
            self.shadow_light_vp = sun_light_vp;
            self.frames_since_shadow = 0;
            self.sun_shadow_vs_res.writeUbo(.{
                .light_vp = sun_light_vp,
                .wind_params = wind_params,
                .wind_origin = wind_origin,
            });
            z.beginTextureModeRaw(frame.gl, self.sun_shadow_rt, .{ .r = 255, .g = 255, .b = 255, .a = 255 });
            const shadow_pass: *z.PassState = frame.gl.pass;
            z.WgpuBackend.setPipelineHandle(shadow_pass, self.sun_shadow_pipeline.handle);
            z.WgpuBackend.invalidateBindGroups(shadow_pass);
            self.sun_shadow_vs_res.bind(shadow_pass);

            // Drawn into the map: every chunk that can cast into it. Those are the chunks in the light's box and the
            // ones between the box and the light, so the box's near plane leaves nothing out here (all points pass
            // the plane put in its place), and `sun_shadow_vs` flattens onto it what stands before it.
            var caster_planes: [6]Vec = extractFrustumPlanes(sun_light_vp);
            caster_planes[4] = vec4(0.0, 0.0, 0.0, 1.0);
            // What faces away from the light lies behind something that faces it. The light never comes from below.
            const is_lit: land_draws.Directions = land_draws.litFrom(.{ raw_shadow_dir[0], raw_shadow_dir[1], 1.0 });
            var s_idx: u32 = 0;
            while (s_idx < slot_count) : (s_idx += 1) {
                const slot: GpuChunkSlot = self.slots[s_idx];
                if (!slot.active or slot.is_hidden or slot.opaque_face_count == 0) {
                    continue;
                }
                // Land coarser than this lies farther off than the box reaches, and only mountains cast from there.
                if (slot.pos.voxel_size > largest_casting_voxel) {
                    continue;
                }
                const box: BoxInMeters = .ofChunk(self.staging_origins[s_idx]);
                if (!aabbVisibleInFrustum(caster_planes, eye_pos3, box)) {
                    continue;
                }
                var runs: [land_draws.most_runs]land_draws.Run = undefined;
                const run_count: usize = land_draws.runsOf(slot.direction_ends, is_lit, &runs);
                for (runs[0..run_count]) |run| {
                    z.wgpu.render_pass.draw(shadow_pass.pass, .{
                        .vertex_count = run.count * 6,
                        .instance_count = 1,
                        .first_vertex = (slot.opaque_span.offset + run.first) * 6,
                        .first_instance = s_idx,
                    });
                }
            }
            z.endTextureModeRaw(frame.gl);
            self.shadow_primed = true;
        } else if (!self.shadow_primed) {
            // Prime sun_shadow_rt once on Vulkan so sampling it with shadows off stays validation-clean.
            z.beginTextureModeRaw(frame.gl, self.sun_shadow_rt, .{ .r = 255, .g = 255, .b = 255, .a = 255 });
            z.endTextureModeRaw(frame.gl);
            self.shadow_primed = true;
        }

        const sun_shadow_params: Vec = vec4(
            if (sun_shadow_active) 1.0 else 0.0,
            1.0 / _f32(sun_shadow_resolution),
            0.0018,
            if (moon_active) 1.0 else 0.0,
        );

        // 4d. The light that bounces. Its rays go out before anything is drawn with it.
        var bounced_settings: ?bounced_light.ShaderSettings = null;
        if (bounced_light_wish) |wish| {
            bounced_settings = self.stepBouncedLight(
                frame,
                wish,
                .{ .floating_origin = floating_origin, .local = eye_pos3 },
                .{
                    .toward_light = raw_shadow_dir,
                    .is_moon = moon_active,
                    .sun_color = atmosphere.sun_color,
                    .sky_ambient = atmosphere.sky_ambient,
                    .zenith_color = atmosphere.zenith_color,
                    .horizon_color = atmosphere.horizon_color,
                    .day_brightness = atmosphere.day_brightness,
                },
                clustered_lights[0..fire_light_count],
            );
        } else if (self.bounced) |*picture| {
            picture.light.rest();
        }
        if (bounced_settings) |*light_settings| {
            const casters: []const entities_fx.OrientedBoxInstance =
                if (sun_shadow_active) self.staging_world_boxes[0..solid_box_count] else &.{};
            const has_thing_shadow: bool =
                self.bounced.?.thing_shadows.draw(frame, casters, self.shadow_light_vp);
            light_settings.light_shown[1] = if (has_thing_shadow) 1.0 else 0.0;
        }

        // 4e. Local active 3D GPU waterfall/stream & 2D toroidal lake SWE ripples (outside HDR pass,
        // before opaque & transparent UBOs so wet shoreline/waterfall granite sheen and water grid match 1:1).
        const player_world_f64: [3]f64 = phys_world.worldPositionF64();
        const player_world_f32: Vec3 = .{
            @floatCast(player_world_f64[0]),
            @floatCast(player_world_f64[1]),
            @floatCast(player_world_f64[2]),
        };
        self.stream_fluid.step(frame.gpu, .{
            .world = world,
            .player_world_pos = player_world_f32,
            .cam_forward = look_forward3,
            .detail = stream_opts.detail,
            .is_phone = stream_opts.is_phone,
            .allow_auto_adapt = stream_opts.allow_auto_adapt,
            .whole_frame_ms = stream_opts.whole_frame_ms,
            .time_sec = frame.time.time,
            .dt = frame.time.delta_time,
            .obstacles = stream_opts.obstacles,
        });
        self.water_surface.step(.{
            .world = world,
            .player_world_pos = player_world_f32,
            .player_vel = stream_opts.player_vel,
            .floating_origin = floating_origin,
            .weather = weather_snap,
            .quality_notch = self.stream_fluid.currentNotch(),
            .stream_source = self.stream_fluid.activeSource(),
            .dynamic_bodies = stream_opts.splash_bodies,
            .time_sec = frame.time.time,
            .dt = frame.time.delta_time,
        });

        self.chunk_vs_res.writeUbo(.{
            .view_proj = view_proj,
            .camera_pos = vec4(eye_pos3[0], eye_pos3[1], eye_pos3[2], 0.0),
            .view_axis = view_axis,
            .wind_params = wind_params,
            .wind_origin = wind_origin,
        });
        const ws_status: water_surface.HudStatus = self.water_surface.hudStatus();
        const water_wet_shore: Vec = if (ws_status.active)
            vec4(ws_status.active_water_z_m - _f32(floating_origin[2]), 1.0, 0.0, 0.0)
        else
            vec4(0.0, 0.0, 0.0, 0.0);
        const active_stream_src: stream_chute.StreamSource = self.stream_fluid.activeSource();
        const waterfall_wet_spray: Vec = if (active_stream_src.active) blk: {
            const z_lift: f32 = if (active_stream_src.has_waterfall) 2.5 else 0.0;
            const spray_r: f32 = if (active_stream_src.has_waterfall) 10.5 else 4.5;
            break :blk vec4(
                active_stream_src.plunge_pos_m[0] - _f32(floating_origin[0]),
                active_stream_src.plunge_pos_m[1] - _f32(floating_origin[1]),
                active_stream_src.plunge_pos_m[2] + z_lift - _f32(floating_origin[2]),
                spray_r,
            );
        } else vec4(0.0, 0.0, 0.0, 0.0);

        const tone_turn_m: i32 = @trunc(growth_tone.turn_m);
        const land_settings: chunk_fs_io.Ubo = .{
            .sun_dir = active_sun_dir,
            .sun_color = world_sun_color,
            .sky_ambient = world_sky_ambient,
            .fog_color = active_fog_color,
            .camera_pos = world_camera_pos,
            .view_axis = view_axis,
            .params = vec4(fog_start, fog_end, atmosphere.day_brightness, frame.time.time),
            .fire_pos_rad = fire_pos_rad,
            .fire_col_int = fire_col_int,
            .shadow_meta = shadow_meta,
            .sun_shadow_params = sun_shadow_params,
            .sun_light_vp = self.shadow_light_vp,
            .origin_in_turn = vec4(
                _f32(@mod(floating_origin[0], tone_turn_m)),
                _f32(@mod(floating_origin[1], tone_turn_m)),
                weather_snap.wetness,
                weather_snap.snow_frost,
            ),
            .water_wet_shore = water_wet_shore,
            .waterfall_wet_spray = waterfall_wet_spray,
        };
        if (bounced_settings) |light_settings| {
            self.bounced.?.land_res.writeUbo(BouncedPicture.settingsOf(
                chunk_bounced_fs_io.Ubo,
                chunk_fs_io.Ubo,
                land_settings,
                light_settings,
            ));
        } else {
            self.chunk_fs_res.writeUbo(land_settings);
        }

        const use_dual_source: bool = self.caps.flags.dual_source_blend and
            self.chunk_trans_dual_pipe.handle != .invalid;
        if (trans_draw_count > 0) {
            self.chunk_trans_vs_res.writeUbo(.{
                .view_proj = view_proj,
                .camera_pos = vec4(eye_pos3[0], eye_pos3[1], eye_pos3[2], 0.0),
                // No overlap: where two faces of water covered a pixel, it would be blended twice.
                .view_axis = vec4(look_forward3[0], look_forward3[1], look_forward3[2], 0.0),
                .wind_params = vec4(0.0, 0.0, 0.0, 0.0),
                .wind_origin = vec4(0.0, 0.0, 0.0, 0.0),
            });
            const water_flag: f32 = if (eye_in_water) 1.0 else 0.0;
            const water_state: Vec = vec4(
                water_flag,
                atmosphere.sunset_amount,
                weather_snap.wetness,
                weather_snap.overcast_amount,
            );
            const ws_u: water_surface.ShaderUniforms = self.water_surface.shaderUniforms(
                floating_origin,
                weather_snap,
                eye_in_water,
            );
            if (use_dual_source) {
                self.chunk_trans_dual_fs_res.writeUbo(.{
                    .sun_dir = active_sun_dir,
                    .sun_color = world_sun_color,
                    .sky_ambient = world_sky_ambient,
                    .fog_color = active_fog_color,
                    .camera_pos = world_camera_pos,
                    .view_axis = view_axis,
                    .params = vec4(fog_start, fog_end, atmosphere.day_brightness, frame.time.time),
                    .water_state = water_state,
                    .water_grid = ws_u.water_grid,
                    .water_env = ws_u.water_env,
                    .water_weather = ws_u.water_weather,
                    .fire_pos_rad = fire_pos_rad,
                    .fire_col_int = fire_col_int,
                });
            } else {
                self.chunk_trans_alpha_fs_res.writeUbo(.{
                    .sun_dir = active_sun_dir,
                    .sun_color = world_sun_color,
                    .sky_ambient = world_sky_ambient,
                    .fog_color = active_fog_color,
                    .camera_pos = world_camera_pos,
                    .view_axis = view_axis,
                    .params = vec4(fog_start, fog_end, atmosphere.day_brightness, frame.time.time),
                    .water_state = water_state,
                    .water_grid = ws_u.water_grid,
                    .water_env = ws_u.water_env,
                    .water_weather = ws_u.water_weather,
                    .fire_pos_rad = fire_pos_rad,
                    .fire_col_int = fire_col_int,
                });
            }
        }

        if (world_box_count > 0) {
            self.entity_world_vs_res.writeUbo(.{
                .view_proj = view_proj,
                .camera_pos = vec4(eye_pos3[0], eye_pos3[1], eye_pos3[2], 0.0),
            });
            const box_settings: entity_fs_io.Ubo = .{
                .sun_dir = active_sun_dir,
                .sun_color = world_sun_color,
                .sky_ambient = world_sky_ambient,
                .fog_color = active_fog_color,
                .camera_pos = world_camera_pos,
                .params = vec4(fog_start, fog_end, atmosphere.day_brightness, 1.0),
                .fire_pos_rad = fire_pos_rad,
                .fire_col_int = fire_col_int,
                .daylight = vec4(eye.skyLight(), 1.0, frame.time.time, 0.0),
                .sun_shadow_params = sun_shadow_params,
                .sun_light_vp = self.shadow_light_vp,
            };
            if (bounced_settings) |light_settings| {
                self.bounced.?.boxes_res.writeUbo(BouncedPicture.settingsOf(
                    entity_bounced_fs_io.Ubo,
                    entity_fs_io.Ubo,
                    box_settings,
                    light_settings,
                ));
            } else {
                self.entity_world_fs_res.writeUbo(box_settings);
            }
        }

        if (held_box_count > 0) {
            const held_view: Mat = lookAtRh(vec(0.0, 0.0, 0.0), vec(0.0, 1.0, 0.0), world_up);
            const held_proj: Mat = perspectiveFovRh(physics.verticalFov(65.0, aspect), aspect, 0.05, 8.0);
            const held_view_proj: Mat = mulMat(held_proj, held_view);
            const held_sun: Vec = normalize3(vec(-0.36, -0.44, 0.82));
            var held_fire_pos: [8]Vec = @splat(vec4(0.0, 0.0, 0.0, 0.0));
            var held_fire_col: [8]Vec = @splat(vec4(0.0, 0.0, 0.0, 0.0));
            const warm_hand: f32 = @max(bc.vitals.fire_warmth * 1.15, clamp01(bc.match_flare_timer / 0.55));
            if (warm_hand > 0.02) {
                held_fire_pos[0] = vec4(-0.15, 0.90, -0.10, 4.5);
                held_fire_col[0] = vec4(1.0, 0.50, 0.16, warm_hand);
            }
            self.entity_held_vs_res.writeUbo(.{
                .view_proj = held_view_proj,
                .camera_pos = vec4(0.0, 0.0, 0.0, 0.0),
            });
            self.entity_held_fs_res.writeUbo(.{
                .sun_dir = vec4(held_sun[0], held_sun[1], held_sun[2], 0.0),
                .sun_color = vec4(active_sun_color[0], active_sun_color[1], active_sun_color[2], 0.0),
                .sky_ambient = atmosphere.sky_ambient,
                .fog_color = active_fog_color,
                .camera_pos = vec4(0.0, 0.0, 0.0, 0.0),
                .params = vec4(10.0, 20.0, @max(atmosphere.day_brightness, 0.55), 0.0),
                .fire_pos_rad = held_fire_pos,
                .fire_col_int = held_fire_col,
                .daylight = vec4(eye.skyLight(), eye.sun_share, frame.time.time, 0.0),
                .sun_shadow_params = vec4(0.0, 0.0, 0.0, 0.0),
                .sun_light_vp = self.shadow_light_vp,
            });
        }

        if (target_box) |target| {
            // A little larger than what it frames, or the two would lie in the same planes.
            const margin_m: f32 = 0.004;
            const low_m: Vec3 = voxel.localCornerOf(floating_origin, target.box.low);
            const beyond: [3]i32 = .{ target.box.high[0] + 1, target.box.high[1] + 1, target.box.high[2] + 1 };
            const high_m: Vec3 = voxel.localCornerOf(floating_origin, beyond);
            self.sel_vs_res.writeUbo(.{
                .view_proj = view_proj,
                .box_low = vec4(low_m[0] - margin_m, low_m[1] - margin_m, low_m[2] - margin_m, 0.0),
                .box_size = vec4(
                    high_m[0] - low_m[0] + 2.0 * margin_m,
                    high_m[1] - low_m[1] + 2.0 * margin_m,
                    high_m[2] - low_m[2] + 2.0 * margin_m,
                    0.0,
                ),
            });
            const pulse: f32 = 0.90 + 0.10 * sinRad(frame.time.time * 4.2);
            self.sel_fs_res.writeUbo(.{
                .border_color = if (target.is_placement)
                    vec4(0.56, 0.98, 0.76, 0.96)
                else
                    vec4(0.98, 0.94, 0.72, 0.92),
                .params = if (target.is_placement)
                    vec4(0.065, 0.22 * pulse, frame.time.time, 0.0)
                else
                    vec4(0.042, 0.08, frame.time.time, 0.0),
            });
        }

        // 5. Render the entire 3D scene into the full-res `.rgba16_float` + `.depth24_plus` HDR target.
        // Alpha starts at 0 so only Early-Z-passing sky pixels write sky transmittance (`10..12`) for god rays.
        z.beginTextureModeRaw(frame.gl, self.hdr_scene_rt, .{ .r = 10, .g = 14, .b = 22, .a = 0 });
        const hdr_pass: *z.PassState = frame.gl.pass;

        // The land and the boxes are drawn by the shaders that read the light that bounces, as soon as there is any.
        const bounced: ?*BouncedPicture = if (bounced_settings != null) &self.bounced.? else null;

        // 5b. Opaque voxel terrain chunks (vertex-pulled, depth-tested, back-face culled, nearest-first + seenFrom).
        if (opaque_draw_count > 0 and changes.has_land) {
            const land_pipeline: CustomPipeline =
                if (bounced) |picture| picture.land_pipeline else self.chunk_pipeline;
            z.WgpuBackend.setPipelineHandle(hdr_pass, land_pipeline.handle);
            z.WgpuBackend.invalidateBindGroups(hdr_pass);
            self.chunk_vs_res.bind(hdr_pass);
            if (bounced) |picture| {
                picture.land_res.bind(hdr_pass);
            } else {
                self.chunk_fs_res.bind(hdr_pass);
            }

            for (self.staging_opaque_draws[0..opaque_draw_count]) |item| {
                const slot: *const GpuChunkSlot = &self.slots[item.slot_index];
                const is_seen: land_draws.Directions = if (changes.draws_hidden_faces)
                    @splat(true)
                else
                    land_draws.seenFrom(eye_pos3, item.low, item.high);
                var runs: [land_draws.most_runs]land_draws.Run = undefined;
                const run_count: usize = land_draws.runsOf(slot.direction_ends, is_seen, &runs);
                for (runs[0..run_count]) |run| {
                    for (0..changes.parts_a_draw) |part| {
                        const piece: land_draws.Run = land_draws.partOf(run, @intCast(part), changes.parts_a_draw);
                        if (piece.count == 0) {
                            continue;
                        }
                        z.wgpu.render_pass.draw(hdr_pass.pass, .{
                            .vertex_count = piece.count * 6,
                            .instance_count = 1,
                            .first_vertex = (slot.opaque_span.offset + piece.first) * 6,
                            .first_instance = item.slot_index,
                        });
                        land_draw_count += 1;
                    }
                    drawn_faces += run.count;
                }
                visible_chunks += 1;
            }
        }

        // 5b2. Wave 3 visual-only organic softening: smooth 12-sided cylindrical tree trunks + zero-discard
        // 3D wind-swaying meadow grass, alpine wildflowers & feathery conifer/broadleaf boughs.
        // Drawn before entities and sky dome so hardware Early-Z masks sky & volumetric god rays around boughs.
        if (changes.has_land) {
            self.flora.draw(hdr_pass, .{
                .view_proj = view_proj,
                .eye_pos_local = eye_pos3,
                .floating_origin = floating_origin,
                .wind_params = wind_params,
                .wind_origin = wind_origin,
                .sun_dir = active_sun_dir,
                .sun_color = world_sun_color,
                .sky_ambient = world_sky_ambient,
                .fog_color = active_fog_color,
                .camera_pos_falloff = world_camera_pos,
                .params = land_settings.params,
                .fire_pos_rad = fire_pos_rad,
                .fire_col_int = fire_col_int,
                .sun_shadow_params = sun_shadow_params,
                .sun_light_vp = self.shadow_light_vp,
                .origin_weather = land_settings.origin_in_turn,
                .resolution_scale = effective_scale,
                .flora_density = quality_budgets.flora_density,
                .time_sec = frame.time.time,
            });
        }

        // 5c. 3D world entities (articulated mobs, spinning drops, voxel break particles, 3D signs).
        if (solid_box_count > 0) {
            const boxes_pipeline: CustomPipeline =
                if (bounced) |picture| picture.boxes_pipeline else self.entity_pipeline;
            z.WgpuBackend.setPipelineHandle(hdr_pass, boxes_pipeline.handle);
            z.WgpuBackend.invalidateBindGroups(hdr_pass);
            self.entity_world_vs_res.bind(hdr_pass);
            if (bounced) |picture| {
                picture.boxes_res.bind(hdr_pass);
            } else {
                self.entity_world_fs_res.bind(hdr_pass);
            }
            z.wgpu.render_pass.draw(hdr_pass.pass, .{
                .vertex_count = 36,
                .instance_count = solid_box_count,
            });
        }

        // 5a-after. Sky dome drawn after opaque terrain and entities (`z = 1.0`, `.less_equal_no_write`) so hardware
        // Early-Z skips shading sky on every pixel already covered by land or solid entities.
        z.WgpuBackend.setPipelineHandle(hdr_pass, self.sky_pipeline.handle);
        z.WgpuBackend.invalidateBindGroups(hdr_pass);
        self.sky_vs_res.bind(hdr_pass);
        self.sky_fs_res.bind(hdr_pass);
        z.wgpu.render_pass.draw(hdr_pass.pass, .{ .vertex_count = 3, .instance_count = 1 });

        // 5d. Transparent voxel chunks (dual-source Beer-Lambert water & tinted glass, back-to-front).
        if (trans_draw_count > 0 and changes.has_land) {
            if (use_dual_source) {
                z.WgpuBackend.setPipelineHandle(hdr_pass, self.chunk_trans_dual_pipe.handle);
                z.WgpuBackend.invalidateBindGroups(hdr_pass);
                self.chunk_trans_vs_res.bind(hdr_pass);
                self.chunk_trans_dual_fs_res.bind(hdr_pass);
            } else {
                z.WgpuBackend.setPipelineHandle(hdr_pass, self.chunk_trans_alpha_pipe.handle);
                z.WgpuBackend.invalidateBindGroups(hdr_pass);
                self.chunk_trans_vs_res.bind(hdr_pass);
                self.chunk_trans_alpha_fs_res.bind(hdr_pass);
            }
            for (self.staging_trans_draws[0..trans_draw_count]) |draw_item| {
                const slot: GpuChunkSlot = self.slots[draw_item.slot_index];
                if (slot.active and slot.transparent_face_count > 0) {
                    z.wgpu.render_pass.draw(hdr_pass.pass, .{
                        .vertex_count = slot.transparent_face_count * 6,
                        .instance_count = 1,
                        .first_vertex = slot.transparent_span.offset * 6,
                        .first_instance = draw_item.slot_index,
                    });
                    land_draw_count += 1;
                    transparent_faces += slot.transparent_face_count;
                }
            }
        }

        // 5d2. Local active 3D GPU waterfall & rocky stream (distant ribbon > 45 m + universal HDR droplets & mist).
        const stream_light_dir: Vec = if (moon_active)
            vec4(-atmosphere.sun_dir[0], -atmosphere.sun_dir[1], -atmosphere.sun_dir[2], active_sun_dir[3])
        else
            active_sun_dir;
        const stream_light_color: Vec = if (moon_active)
            vec4(0.32, 0.50, 0.98, 1.0)
        else
            active_sun_color;
        const stream_draw_args: stream_fluid.StreamFluidRenderer.DrawArgs = .{
            .view_proj = view_proj,
            .eye_pos_local = eye_pos3,
            .cam_right = cam_right,
            .cam_up = cam_up,
            .cam_forward = look_forward3,
            .pixel_scale = pixel_at_one_metre,
            .floating_origin = floating_origin,
            .active_light_dir = stream_light_dir,
            .active_light_color = stream_light_color,
            .sky_ambient = atmosphere.sky_ambient,
            .fog_color_glow = active_fog_color,
            .fog_params = vec4(fog_start, fog_end, live_mist_density, live_mist_falloff),
            .mist_info = vec4(
                eye_above_mist_m,
                mist_base_local_z,
                _f32(floating_origin[0]),
                _f32(floating_origin[1]),
            ),
            .day_brightness = atmosphere.day_brightness,
            .sunset_amount = atmosphere.sunset_amount,
            .moon_active = moon_active,
            .weather = weather_snap,
            .time_sec = frame.time.time,
            .fire_pos_rad = fire_pos_rad[0],
            .fire_col_int = fire_col_int[0],
            .detail = stream_opts.detail,
            .is_phone = stream_opts.is_phone,
            .tan_half_fov = tan_half_fov,
            .aspect = aspect,
            .hdr_width = self.hdr_width,
            .hdr_height = self.hdr_height,
        };
        self.stream_fluid.draw(frame.gpu, hdr_pass, stream_draw_args);

        // 5e. Smoke, steam and breath over all that, back to front.
        if (world_box_count > solid_box_count) {
            const haze_pipeline: CustomPipeline =
                if (bounced) |picture| picture.haze_pipeline else self.haze_pipeline;
            z.WgpuBackend.setPipelineHandle(hdr_pass, haze_pipeline.handle);
            z.WgpuBackend.invalidateBindGroups(hdr_pass);
            self.entity_world_vs_res.bind(hdr_pass);
            if (bounced) |picture| {
                picture.boxes_res.bind(hdr_pass);
            } else {
                self.entity_world_fs_res.bind(hdr_pass);
            }
            z.wgpu.render_pass.draw(hdr_pass.pass, .{
                .vertex_count = 36,
                .instance_count = world_box_count - solid_box_count,
                .first_instance = solid_box_count,
            });
        }

        // 5e2. Single-draw GPU-instanced alpine rain streaks, snowflakes, drifting leaves & forest motes.
        const weather_light_dir: Vec = if (moon_active)
            vec4(-atmosphere.sun_dir[0], -atmosphere.sun_dir[1], -atmosphere.sun_dir[2], 0.0)
        else
            atmosphere.sun_dir;
        const weather_light_color: Vec = if (moon_active)
            vec4(0.32, 0.50, 0.98, 1.0)
        else
            active_sun_color;
        self.weather.draw(hdr_pass, .{
            .view_proj = view_proj,
            .eye_pos_local = eye_pos3,
            .cam_right = cam_right,
            .cam_up = cam_up,
            .floating_origin = floating_origin,
            .active_light_dir = weather_light_dir,
            .active_light_color = weather_light_color,
            .sky_ambient = atmosphere.sky_ambient,
            .day_brightness = atmosphere.day_brightness,
            .sunset_amount = atmosphere.sunset_amount,
            .moon_active = moon_active,
            .time_sec = frame.time.time,
            .resolution_scale = effective_scale,
            .quality_density = quality_budgets.weather_density,
            .fire_source = nearest_campfire_source,
            .eye_in_water = eye_in_water,
            .snap = weather_snap,
        });

        // 5f. Highlight outline of what the hand would take (`less_equal_no_write`, alpha blended).
        if (target_box != null) {
            z.WgpuBackend.setPipelineHandle(hdr_pass, self.sel_pipeline.handle);
            z.WgpuBackend.invalidateBindGroups(hdr_pass);
            self.sel_vs_res.bind(hdr_pass);
            self.sel_fs_res.bind(hdr_pass);
            z.wgpu.render_pass.draw(hdr_pass.pass, .{ .vertex_count = 36, .instance_count = 1 });
        }

        // 5g. First-person held tool/block inside `0.0..0.001` depth-sliced viewport (zero terrain clip).
        if (held_box_count > 0) {
            const viewport_w: f32 = _f32(self.hdr_width);
            const viewport_h: f32 = _f32(self.hdr_height);
            z.wgpu.render_pass.setViewport(hdr_pass.pass, 0.0, 0.0, viewport_w, viewport_h, 0.0, 0.001);
            z.WgpuBackend.setPipelineHandle(hdr_pass, self.entity_pipeline.handle);
            z.WgpuBackend.invalidateBindGroups(hdr_pass);
            self.entity_held_vs_res.bind(hdr_pass);
            self.entity_held_fs_res.bind(hdr_pass);
            z.wgpu.render_pass.draw(hdr_pass.pass, .{
                .vertex_count = 36,
                .instance_count = held_box_count,
            });
            z.wgpu.render_pass.setViewport(hdr_pass.pass, 0.0, 0.0, viewport_w, viewport_h, 0.0, 1.0);
        }
        // 5g2. Desktop Rich zero-copy 2-pass narrow-range SSFR liquid curtain + plunge mist (no-op on lower tiers).
        self.stream_fluid.drawSmooth(frame, self.hdr_scene_rt, stream_draw_args);
        // 5h. Two-channel local hiker silhouette mask sharing `hdr_scene_rt.depth_view` read-only.
        self.hiker_outline.renderMask(frame, self.hdr_scene_rt.depth_view);
        z.endTextureModeRaw(frame.gl);

        // 6. Half-res `.rgba16_float` HDR Bloom chain (bright extraction + 2x separable Gaussian blur).
        if (bloom_enabled) {
            z.beginTextureModeRaw(frame.gl, self.bloom_a_rt, .{ .r = 0, .g = 0, .b = 0, .a = 255 });
            const bright_pass: *z.PassState = frame.gl.pass;
            z.WgpuBackend.setPipelineHandle(bright_pass, self.bloom_bright_pipe.handle);
            z.WgpuBackend.invalidateBindGroups(bright_pass);
            self.bloom_bright_fs_res.bind(bright_pass);
            z.wgpu.render_pass.draw(bright_pass.pass, .{ .vertex_count = 3, .instance_count = 1 });
            z.endTextureModeRaw(frame.gl);

            var blur_iter: u32 = 0;
            while (blur_iter < 2) : (blur_iter += 1) {
                z.beginTextureModeRaw(frame.gl, self.bloom_b_rt, .{ .r = 0, .g = 0, .b = 0, .a = 255 });
                const horiz_pass: *z.PassState = frame.gl.pass;
                z.WgpuBackend.setPipelineHandle(horiz_pass, self.bloom_blur_pipe.handle);
                z.WgpuBackend.invalidateBindGroups(horiz_pass);
                self.bloom_blur_h_fs_res.bind(horiz_pass);
                z.wgpu.render_pass.draw(horiz_pass.pass, .{ .vertex_count = 3, .instance_count = 1 });
                z.endTextureModeRaw(frame.gl);

                z.beginTextureModeRaw(frame.gl, self.bloom_a_rt, .{ .r = 0, .g = 0, .b = 0, .a = 255 });
                const vert_pass: *z.PassState = frame.gl.pass;
                z.WgpuBackend.setPipelineHandle(vert_pass, self.bloom_blur_pipe.handle);
                z.WgpuBackend.invalidateBindGroups(vert_pass);
                self.bloom_blur_v_fs_res.bind(vert_pass);
                z.wgpu.render_pass.draw(vert_pass.pass, .{ .vertex_count = 3, .instance_count = 1 });
                z.endTextureModeRaw(frame.gl);
            }
            self.bloom_primed = true;
        } else if (!self.bloom_primed) {
            // Prime bloom_a_rt layout once on Vulkan so sampling it with intensity=0 stays validation-clean.
            z.beginTextureModeRaw(frame.gl, self.bloom_a_rt, .{ .r = 0, .g = 0, .b = 0, .a = 255 });
            z.endTextureModeRaw(frame.gl);
            self.bloom_primed = true;
        }

        // 6b. Quarter-res `.rgba16_float` hybrid 3D shadow-map + screen-space volumetric god rays (sun & moon).
        const is_moon_shaft: bool = atmosphere.sun_dir[2] <= -0.06;
        const active_light_dir: Vec = if (is_moon_shaft)
            vec4(-atmosphere.sun_dir[0], -atmosphere.sun_dir[1], -atmosphere.sun_dir[2], 0.0)
        else
            atmosphere.sun_dir;
        const z_cam: f32 = dot3(active_light_dir, look_forward);
        const x_cam: f32 = dot3(active_light_dir, cam_right);
        const y_cam: f32 = dot3(active_light_dir, cam_up);
        const light_u: f32 = if (z_cam > 0.08)
            0.5 + 0.5 * (x_cam / (z_cam * aspect * tan_half_fov))
        else
            -4.0;
        const light_v: f32 = if (z_cam > 0.08)
            0.5 - 0.5 * (y_cam / (z_cam * tan_half_fov))
        else
            -4.0;

        const facing_fade: f32 = smoothstepF32(0.14, 0.54, z_cam);
        const elev_fade: f32 = smoothstepF32(-0.04, 0.06, active_light_dir[2]);
        // True 3D shadow-map shafts run at ALL 360-deg camera angles; radial shafts add cloud-break fans sunward.
        const vol_3d_base: f32 = if (is_moon_shaft)
            0.36 * atmosphere.night_amount
        else
            0.36 + 0.62 * atmosphere.sunset_amount;
        const vol_3d_intensity: f32 = if (eye_in_water or !sun_shadow_active)
            0.0
        else
            elev_fade * vol_3d_base * weather_snap.god_ray_scale;

        const radial_base: f32 = if (is_moon_shaft)
            0.24 * atmosphere.night_amount
        else
            0.18 + 0.36 * atmosphere.sunset_amount;
        const radial_intensity: f32 = if (eye_in_water)
            0.0
        else
            facing_fade * elev_fade * radial_base * weather_snap.god_ray_scale;

        const quarter_w: f32 = _f32(@max(self.hdr_width / 4, 1));
        const quarter_h: f32 = _f32(@max(self.hdr_height / 4, 1));
        const vol_steps_dial: f32 = if (effective_scale < 0.70)
            @min(quality_budgets.god_ray_steps, 12.0)
        else
            quality_budgets.god_ray_steps;
        const run_god_rays: bool = !eye_in_water and (vol_3d_intensity > 0.004 or radial_intensity > 0.004);
        if (run_god_rays) {
            const shaft_color: Vec = if (is_moon_shaft)
                vec4(0.24, 0.44, 0.96, aspect)
            else
                vec4(
                    lerp(@as(f32, 1.05), @as(f32, 1.55), atmosphere.sunset_amount),
                    lerp(@as(f32, 0.90), @as(f32, 0.58), atmosphere.sunset_amount),
                    lerp(@as(f32, 0.65), @as(f32, 0.12), atmosphere.sunset_amount),
                    aspect,
                );
            const source_spread: f32 = if (is_moon_shaft)
                3.8
            else
                lerp(@as(f32, 4.2), @as(f32, 2.1), atmosphere.sunset_amount);
            self.god_rays_fs_res.writeUbo(.{
                .light_uv_params = vec4(light_u, light_v, radial_intensity, 0.88),
                .shaft_color_aspect = shaft_color,
                .res_time = vec4(quarter_w, quarter_h, frame.time.time, source_spread),
                .cam_forward_tan = vec4(look_forward[0], look_forward[1], look_forward[2], tan_half_fov),
                .cam_right_aspect = vec4(cam_right[0], cam_right[1], cam_right[2], aspect),
                .cam_up_steps = vec4(cam_up[0], cam_up[1], cam_up[2], vol_steps_dial),
                .camera_pos_mist_z = vec4(eye_pos3[0], eye_pos3[1], eye_pos3[2], mist_base_local_z),
                .active_light_mist = vec4(
                    active_light_dir[0],
                    active_light_dir[1],
                    active_light_dir[2],
                    live_mist_density,
                ),
                .vol_params = vec4(
                    if (sun_shadow_active) 1.0 else 0.0,
                    vol_3d_intensity,
                    live_mist_falloff,
                    atmosphere.sunset_amount,
                ),
                .sun_light_vp = self.shadow_light_vp,
            });
            z.beginTextureModeRaw(frame.gl, self.god_rays_rt, .{ .r = 0, .g = 0, .b = 0, .a = 255 });
            const rays_pass: *z.PassState = frame.gl.pass;
            z.WgpuBackend.setPipelineHandle(rays_pass, self.god_rays_pipe.handle);
            z.WgpuBackend.invalidateBindGroups(rays_pass);
            self.god_rays_fs_res.bind(rays_pass);
            z.wgpu.render_pass.draw(rays_pass.pass, .{ .vertex_count = 3, .instance_count = 1 });
            z.endTextureModeRaw(frame.gl);
            self.god_rays_primed = true;
        } else if (!self.god_rays_primed) {
            // Prime god_rays_rt layout once on Vulkan so sampling it with strength=0 stays validation-clean.
            z.beginTextureModeRaw(frame.gl, self.god_rays_rt, .{ .r = 0, .g = 0, .b = 0, .a = 255 });
            z.endTextureModeRaw(frame.gl);
            self.god_rays_primed = true;
        }

        // 7. Composite linear HDR scene + Black Pro-Mist + halation + god rays + flares + 70mm film emulsion.
        const fb_width: u32 = if (frame.gpu.depth_width > 0) frame.gpu.depth_width else trunci(u32, screen_width);
        const fb_height: u32 = if (frame.gpu.depth_height > 0) frame.gpu.depth_height else trunci(u32, screen_height);
        const on_screen_margin: f32 = @max(@abs(light_u - 0.5) * 2.0, @abs(light_v - 0.5) * 2.0);
        const edge_fade: f32 = 1.0 - smoothstepF32(0.88, 1.06, on_screen_margin);
        const flare_base: f32 = if (is_moon_shaft)
            0.22 * atmosphere.night_amount
        else
            0.36 + 0.44 * atmosphere.sunset_amount;
        const flare_intensity: f32 = if (eye_in_water or z_cam <= 0.15)
            0.0
        else
            facing_fade * elev_fade * edge_fade * flare_base;
        const flare_color: Vec = if (is_moon_shaft)
            vec4(0.38, 0.56, 1.05, 0.0)
        else
            vec4(
                lerp(@as(f32, 1.15), @as(f32, 2.10), atmosphere.sunset_amount),
                lerp(@as(f32, 0.95), @as(f32, 0.70), atmosphere.sunset_amount),
                lerp(@as(f32, 0.72), @as(f32, 0.20), atmosphere.sunset_amount),
                0.0,
            );
        const glow_scale: f32 = if (atmosphere.sun_dir[2] < 0.0) 1.0 else 0.35;
        const fire_glow: f32 = clamp01(bc.vitals.fire_warmth * glow_scale);
        const optics_ok_f: f32 = if (quality_budgets.tier == .minimal) 0.0 else 1.0;
        self.hdr_comp_fs_res.writeUbo(.{
            .params = vec4(
                if (bloom_enabled) 1.0 else 0.0,
                if (eye_in_water) 1.0 else 0.0,
                frame.time.time,
                eye.exposure(atmosphere.day_brightness, bc.vitals.fire_warmth),
            ),
            .fire_glow = vec4(
                fire_glow,
                atmosphere.sunset_amount,
                if (run_god_rays) 1.0 else 0.0,
                if (is_moon_shaft) 1.0 else 0.0,
            ),
            .flare_params = vec4(light_u, light_v, flare_intensity, aspect),
            .flare_color = flare_color,
            .texel_sizes = vec4(
                1.0 / quarter_w,
                1.0 / quarter_h,
                1.0 / _f32(@max(self.hdr_width, 1)),
                1.0 / _f32(@max(self.hdr_height, 1)),
            ),
            .film_params = vec4(
                _f32(@backingInt(world.film_stock)),
                world.film_strength,
                atmosphere.day_brightness,
                optics_ok_f,
            ),
            .screen_dims = vec4(_f32(@max(fb_width, 1)), _f32(@max(fb_height, 1)), 0.0, 0.0),
        });
        const swapchain_pass: *z.PassState = frame.gl.pass;
        frame.gl.flushBeforeMaterialSwap();
        z.WgpuBackend.setPipelineHandle(swapchain_pass, self.hdr_comp_pipe.handle);
        z.WgpuBackend.invalidateBindGroups(swapchain_pass);
        self.hdr_comp_fs_res.bind(swapchain_pass);
        z.wgpu.render_pass.draw(swapchain_pass.pass, .{ .vertex_count = 3, .instance_count = 1 });

        // 7b. Local hiker see-through dark-ink + light-rim silhouette contour (post-tonemap, pre-HUD/reticle).
        self.hiker_outline.drawContour(swapchain_pass, fb_width, fb_height);

        // 8. Restore 2D batch pipeline & bind groups for crisp HUD/UI rendering on top.
        z.WgpuBackend.invalidateBindGroups(swapchain_pass);
        frame.gl.renderer().bindForPass(swapchain_pass);

        self.last_stats = .{
            .resident_gpu_chunks = self.resident_chunk_count,
            .visible_chunks = visible_chunks,
            .drawn_faces = drawn_faces,
            .transparent_faces = transparent_faces,
            .land_draw_count = land_draw_count,
            .arena_used_faces = self.faces_arena.used_faces,
            .arena_capacity_faces = self.faces_arena.capacity_faces,
            .transparent_arena_used_faces = self.transparent_arena.used_faces,
            .entity_boxes_drawn = world_box_count,
            .held_boxes_drawn = held_box_count,
            .active_fire_lights = @intCast(fire_light_count),
            .using_gpu_indirect = false,
            .using_dual_source = use_dual_source,
            .bloom_active = bloom_enabled,
            .shadows_active = shadows_enabled,
            .has_bounced_light = bounced_settings != null,
            .eye_in_water = eye_in_water,
        };
    }

    /// Upload and alpha-blend a decoded MPEG-1 YUV 4:2:0 cutscene frame onto the swapchain before UI overlay.
    pub fn drawVideoOverlay(
        self: *WorldRenderer,
        frame: *z.Frame,
        video: cutscenes.VideoOverlayFrame,
        fb_width: u32,
        fb_height: u32,
    ) void {
        self.video_overlay.uploadAndDraw(self.allocator, frame, video, fb_width, fb_height);
    }
};
