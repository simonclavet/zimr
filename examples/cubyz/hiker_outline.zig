//! examples/cubyz/hiker_outline.zig - Step 7(a) see-through silhouette outline for the local hiker.
//!
//! Renders `hiker.OutlineSegment` capsules into a two-channel screen-resolution mask (`hiker_mask_rt`)
//! sharing `hdr_scene_rt`'s depth buffer read-only:
//!   - `G` (`DepthMode.always`): union silhouette of every body part, fusing overlapping limb joints
//!     seamlessly and staying continuous behind foreground trees/walls so no fake contour appears along
//!     an occluding tree trunk;
//!   - `R` (`DepthMode.less_equal_no_write`): fragments that pass the terrain/entity depth test.
//!
//! After HDR tone-mapping (and before 2D HUD/reticle), draws one alpha-blended fullscreen pass on the
//! already-open swapchain pass: dark ink (~1.7 pt) inside visible silhouette borders + a thin light rim
//! (~1.05 pt) immediately outside them, keeping the torso interior 100% see-through around the centered
//! reticle and fading smoothly via `camera.outline_alpha` in tight crawlspaces.
//!
//! Pure CPU capsule packing (`packSegments`) compiles and runs unit tests in `test-cubyz` even when
//! `cubyz_opts.enable_client == false`; GPU resources compile when `cubyz_opts.enable_client == true`.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const sliceAsBytes = std.mem.sliceAsBytes;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const _f32 = zm._f32;
const _f64 = zm._f64;
const ceili = zm.ceili;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const floori = zm.floori;
const mulMatPoint = zm.mulMatPoint;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const _u32 = zm._u32;

const cubyz_opts = @import("cubyz_opts");
const hiker = @import("hiker.zig");

const has_client: bool = cubyz_opts.enable_client;
const z = if (has_client) @import("zimr") else void;
const capsule_vs_io = if (has_client) @import("cubyz_hiker_capsule_vs_io") else void;
const mask_fs_io = if (has_client) @import("cubyz_hiker_mask_fs_io") else void;
const outline_fs_io = if (has_client) @import("cubyz_hiker_outline_fs_io") else void;

const capsule_vs_wgsl = if (has_client) @embedFile("hiker_capsule_vs.wgsl") else "";
const mask_fs_wgsl = if (has_client) @embedFile("hiker_mask_fs.wgsl") else "";
const hdr_fullscreen_vs_wgsl = if (has_client) @embedFile("hdr_fullscreen_vs.wgsl") else "";
const outline_fs_wgsl = if (has_client) @embedFile("hiker_outline_fs.wgsl") else "";

/// Maximum capsule instances uploaded per frame (matches `hiker.max_outline_segments`).
pub const max_capsules: usize = hiker.max_outline_segments;

/// Vertices emitted per smooth capsule instance in `hiker_capsule_vs.zig` (16 slices x 7 bands x 6 verts).
pub const capsule_vertex_count: u32 = 16 * 7 * 6;

/// Logical contour stroke width in points (scaled by DPR on HiDPI displays -> ~1.8 pt dark ink + ~1.1 pt light rim).
pub const stroke_width_pt: f32 = 1.85;

/// Minimum and maximum clamped capsule radius in meters so degenerate inputs never vanish or explode.
const min_radius_m: f32 = 0.015;
const max_radius_m: f32 = 0.50;

/// Sleek neck radius and natural skull proportions when an animated skeleton emits both a `neck->head`
/// segment and an extended `head->crown` segment (prevents an elongated cylinder silhouette).
const neck_taper_radius_m: f32 = 0.056;
const skull_radius_m: f32 = 0.102;
const max_skull_axis_m: f32 = 0.045;

/// Minimum `outline_alpha` below which both the mask pass and contour draw are skipped entirely.
pub const min_visible_alpha: f32 = 0.01;

/// Deep cool-charcoal ink drawn along the interior edge of the silhouette (reads against sky, snow, grass, stone).
pub const default_ink_color: Vec = vec4(0.050, 0.075, 0.110, 0.92);

/// Crisp light outer rim drawn just outside visible silhouette edges (reads in dark pine woods and night firelight).
pub const default_rim_color: Vec = vec4(0.94, 0.97, 1.00, 0.76);

/// Convert `segments` into floating-origin-local `[2 * count]Vec` SSBO pairs (`(from, radius)` and `(to, 0)`).
/// When a motion-matched skeleton emits two `.head` segments (`neck->head` plus a `head->crown` extension),
/// tapers the first into a clean neck and caps the crown axis length so the skull reads with natural human
/// proportions. Returns the number of capsule instances written (`0..max_capsules`).
pub fn packSegments(
    segments: []const hiker.OutlineSegment,
    floating_origin: [3]i32,
    out_vecs: *[max_capsules * 2]Vec,
) u32 {
    var head_segment_count: usize = 0;
    for (segments) |seg| {
        if (seg.part == .head) {
            head_segment_count += 1;
        }
    }

    var count: usize = 0;
    var head_seen: usize = 0;
    for (segments) |seg| {
        if (count >= max_capsules) {
            break;
        }
        const ep: hiker.LocalEndpoints = seg.toLocalEndpoints(floating_origin);
        const from: [3]f32 = ep.from;
        var to: [3]f32 = ep.to;
        var radius: f32 = clamp(seg.radius_m, min_radius_m, max_radius_m);

        if (seg.part == .head and head_segment_count >= 2) {
            if (head_seen == 0) {
                // First `.head` segment is `neck -> head` in LAFAN1: taper into a clean neck below the skull.
                radius = @min(radius, neck_taper_radius_m);
            } else {
                // Second `.head` segment is `head -> crown`: clamp capsule length so skull height stays ~25 cm.
                radius = @min(radius, skull_radius_m);
                const dx: f32 = to[0] - from[0];
                const dy: f32 = to[1] - from[1];
                const dz: f32 = to[2] - from[2];
                const len: f32 = sqrt(dx * dx + dy * dy + dz * dz);
                if (len > max_skull_axis_m) {
                    const keep: f32 = max_skull_axis_m / len;
                    to = .{
                        from[0] + dx * keep,
                        from[1] + dy * keep,
                        from[2] + dz * keep,
                    };
                }
            }
            head_seen += 1;
        }

        const base: usize = count * 2;
        out_vecs[base + 0] = vec4(from[0], from[1], from[2], radius);
        out_vecs[base + 1] = vec4(to[0], to[1], to[2], 0.0);
        count += 1;
    }
    return @intCast(count);
}

/// Owned GPU pipeline handle pair for `HikerOutline` (client builds only).
const OutlinePipeline = if (has_client) struct {
    vs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    fs_mod: z.wgpu.ShaderModuleHandle = .invalid,
    handle: z.wgpu.RenderPipelineHandle = .invalid,

    fn init(
        allocator: Allocator,
        gpu_frame: *z.GpuFrame,
        vs_wgsl: []const u8,
        fs_wgsl: []const u8,
        bind_group_layouts: [4]z.wgpu.BindGroupLayoutHandle,
        group_count: usize,
        blend_mode: z.wgpu.BlendMode,
        depth_mode: z.wgpu.DepthMode,
        color_format: z.wgpu.TextureFormat,
        depth_format: z.wgpu.TextureFormat,
        label: []const u8,
    ) Allocator.Error!OutlinePipeline {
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
                    "cubyz_hiker_outline_empty_bgl",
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
            .none,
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
        const encoded_desc: []const u8 = try z.gpu.encodeRenderPipelineDescriptor(allocator, pipeline_desc);
        defer allocator.free(encoded_desc);

        return .{
            .vs_mod = vs_mod,
            .fs_mod = fs_mod,
            .handle = z.wgpu.createRenderPipeline(
                gpu_frame.device,
                pipeline_layout,
                vs_mod,
                fs_mod,
                encoded_desc,
                label,
            ),
        };
    }

    fn deinit(self: *OutlinePipeline) void {
        if (self.handle != .invalid) {
            z.wgpu.destroyRenderPipeline(self.handle);
        }
        if (self.fs_mod != .invalid) {
            z.wgpu.destroyShaderModule(self.fs_mod);
        }
        if (self.vs_mod != .invalid) {
            z.wgpu.destroyShaderModule(self.vs_mod);
        }
        self.* = .{};
    }
} else struct {};

/// GPU owner of the two-pass local hiker silhouette outline (mask target + capsule SSBO + contour pipeline).
pub const HikerOutline = if (has_client) struct {
    allocator: Allocator,
    mask_rt: z.RenderTexture,
    width: u32,
    height: u32,
    capsule_buf: z.wgpu.BufferHandle,
    capsule_vs_res: z.shader.Resources(capsule_vs_io),
    mask_full_fs_res: z.shader.Resources(mask_fs_io),
    mask_vis_fs_res: z.shader.Resources(mask_fs_io),
    mask_full_pipe: OutlinePipeline,
    mask_vis_pipe: OutlinePipeline,
    contour_fs_res: z.shader.Resources(outline_fs_io),
    contour_pipe: OutlinePipeline,
    staging_capsules: [max_capsules * 2]Vec = @splat(vec4(0.0, 0.0, 0.0, 0.0)),
    active_capsule_count: u32 = 0,
    active_alpha: f32 = 0.0,
    scissor_uv: [4]f32 = .{ 0.0, 0.0, 1.0, 1.0 },
    scissor_pad_px: f32 = 8.0,

    fn createMaskTarget(
        device: z.wgpu.DeviceHandle,
        width: u32,
        height: u32,
    ) z.RenderTexture {
        return z.RenderTexture.create(device, .{
            .width = width,
            .height = height,
            .format = .rgba8_unorm,
            .with_depth = false,
            .nearest_filter = false,
            .label = "cubyz_hiker_mask",
        });
    }

    pub fn init(
        allocator: Allocator,
        frame: *z.Frame,
        width: u32,
        height: u32,
    ) !HikerOutline {
        const mask_w: u32 = @max(width, 1);
        const mask_h: u32 = @max(height, 1);

        var mask_rt: z.RenderTexture = createMaskTarget(frame.gpu.device, mask_w, mask_h);
        errdefer mask_rt.deinit();

        const capsule_bytes: u64 = @as(u64, max_capsules * 2) * @sizeOf(Vec);
        const capsule_buf: z.wgpu.BufferHandle = z.wgpu.createBuffer(frame.gpu.device, .{
            .size = capsule_bytes,
            .usage = .{ .storage = true, .copy_dst = true },
            .label = "cubyz_hiker_capsules",
        });
        errdefer z.wgpu.destroyBuffer(capsule_buf);

        var capsule_vs_res: z.shader.Resources(capsule_vs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = null,
            .capsules = .{ .handle = capsule_buf, .offset = 0, .size = capsule_bytes },
        });
        errdefer capsule_vs_res.deinit();

        // Immutable per-channel UBOs so the two mask draws never race on a shared UBO write.
        var mask_full_fs_res: z.shader.Resources(mask_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = .{ .mask_color = vec4(0.0, 1.0, 0.0, 1.0) },
        });
        errdefer mask_full_fs_res.deinit();

        var mask_vis_fs_res: z.shader.Resources(mask_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = .{ .mask_color = vec4(1.0, 1.0, 0.0, 1.0) },
        });
        errdefer mask_vis_fs_res.deinit();

        const mask_layouts: [4]z.wgpu.BindGroupLayoutHandle =
            .{ capsule_vs_res.bg_layouts[0], .invalid, mask_full_fs_res.bg_layouts[2], .invalid };
        var mask_full_pipe: OutlinePipeline = try .init(
            allocator,
            frame.gpu,
            capsule_vs_wgsl,
            mask_fs_wgsl,
            mask_layouts,
            3,
            .none,
            .always,
            .rgba8_unorm,
            .depth24_plus,
            "cubyz_hiker_mask_full",
        );
        errdefer mask_full_pipe.deinit();

        var mask_vis_pipe: OutlinePipeline = try .init(
            allocator,
            frame.gpu,
            capsule_vs_wgsl,
            mask_fs_wgsl,
            mask_layouts,
            3,
            .none,
            .less_equal_no_write,
            .rgba8_unorm,
            .depth24_plus,
            "cubyz_hiker_mask_visible",
        );
        errdefer mask_vis_pipe.deinit();

        var contour_fs_res: z.shader.Resources(outline_fs_io) = try .init(allocator, frame.gpu, .{
            .initial_ubo = .{
                .texel_params = vec4(1.0 / _f32(mask_w), 1.0 / _f32(mask_h), 0.0, stroke_width_pt),
                .ink_color = default_ink_color,
                .rim_color = default_rim_color,
            },
            .mask = mask_rt.asTexture(),
        });
        errdefer contour_fs_res.deinit();

        var contour_pipe: OutlinePipeline = try .init(
            allocator,
            frame.gpu,
            hdr_fullscreen_vs_wgsl,
            outline_fs_wgsl,
            .{ .invalid, contour_fs_res.bg_layouts[1], contour_fs_res.bg_layouts[2], .invalid },
            3,
            .alpha,
            .always,
            frame.gpu.backbuffer_format,
            frame.gpu.depth_format orelse .undefined_,
            "cubyz_hiker_outline_contour",
        );
        errdefer contour_pipe.deinit();

        return .{
            .allocator = allocator,
            .mask_rt = mask_rt,
            .width = mask_w,
            .height = mask_h,
            .capsule_buf = capsule_buf,
            .capsule_vs_res = capsule_vs_res,
            .mask_full_fs_res = mask_full_fs_res,
            .mask_vis_fs_res = mask_vis_fs_res,
            .mask_full_pipe = mask_full_pipe,
            .mask_vis_pipe = mask_vis_pipe,
            .contour_fs_res = contour_fs_res,
            .contour_pipe = contour_pipe,
        };
    }

    pub fn deinit(self: *HikerOutline) void {
        self.contour_pipe.deinit();
        self.contour_fs_res.deinit();
        self.mask_vis_pipe.deinit();
        self.mask_full_pipe.deinit();
        self.mask_vis_fs_res.deinit();
        self.mask_full_fs_res.deinit();
        self.capsule_vs_res.deinit();
        if (self.capsule_buf != .invalid) {
            z.wgpu.destroyBuffer(self.capsule_buf);
            self.capsule_buf = .invalid;
        }
        self.mask_rt.deinit();
    }

    /// Resize `mask_rt` and rebind `contour_fs_res` whenever the HDR scene target changes resolution.
    pub fn ensureTarget(
        self: *HikerOutline,
        frame: *z.Frame,
        target_width: u32,
        target_height: u32,
    ) void {
        const w: u32 = @max(target_width, 1);
        const h: u32 = @max(target_height, 1);
        if (w == self.width and h == self.height) {
            return;
        }
        var new_mask: z.RenderTexture = createMaskTarget(frame.gpu.device, w, h);
        const new_res: z.shader.Resources(outline_fs_io) = z.shader.Resources(outline_fs_io).init(
            self.allocator,
            frame.gpu,
            .{
                .initial_ubo = .{
                    .texel_params = vec4(1.0 / _f32(w), 1.0 / _f32(h), 0.0, stroke_width_pt),
                    .ink_color = default_ink_color,
                    .rim_color = default_rim_color,
                },
                .mask = new_mask.asTexture(),
            },
        ) catch |err| {
            new_mask.deinit();
            std.log.warn("cubyz hiker outline resize failed: {s}", .{@errorName(err)});
            return;
        };
        self.contour_fs_res.deinit();
        self.mask_rt.deinit();
        self.mask_rt = new_mask;
        self.contour_fs_res = new_res;
        self.width = w;
        self.height = h;
    }

    /// Upload the frame's local hiker capsules and UBOs BEFORE opening the offscreen render passes,
    /// and compute a tight projected UV bounding box so `drawContour` scissors out empty screen area.
    pub fn prepare(
        self: *HikerOutline,
        queue: z.wgpu.QueueHandle,
        segments: []const hiker.OutlineSegment,
        floating_origin: [3]i32,
        view_proj: Mat,
        outline_alpha: f32,
        dpi_scale: f32,
    ) void {
        self.active_capsule_count = 0;
        self.active_alpha = 0.0;
        self.scissor_uv = .{ 0.0, 0.0, 1.0, 1.0 };
        const clamped_alpha: f32 = clamp01(outline_alpha);
        if (segments.len == 0 or clamped_alpha <= min_visible_alpha) {
            return;
        }
        const count: u32 = packSegments(segments, floating_origin, &self.staging_capsules);
        if (count == 0) {
            return;
        }
        z.wgpu.queueWriteBuffer(
            queue,
            self.capsule_buf,
            0,
            sliceAsBytes(self.staging_capsules[0 .. @as(usize, count) * 2]),
        );
        self.capsule_vs_res.writeUbo(.{ .view_proj = view_proj });
        const stroke_px: f32 = stroke_width_pt * @max(dpi_scale, 1.0);
        self.contour_fs_res.writeUbo(.{
            .texel_params = vec4(1.0 / _f32(self.width), 1.0 / _f32(self.height), clamped_alpha, stroke_px),
            .ink_color = default_ink_color,
            .rim_color = default_rim_color,
        });
        self.scissor_pad_px = stroke_px * 2.5 + 8.0;
        self.scissor_uv = projectCapsuleBoundsUv(self.staging_capsules[0 .. @as(usize, count) * 2], view_proj);
        self.active_capsule_count = count;
        self.active_alpha = clamped_alpha;
    }

    fn projectCapsuleBoundsUv(capsules: []const Vec, view_proj: Mat) [4]f32 {
        var min_x: f32 = 1.0e9;
        var min_y: f32 = 1.0e9;
        var min_z: f32 = 1.0e9;
        var max_x: f32 = -1.0e9;
        var max_y: f32 = -1.0e9;
        var max_z: f32 = -1.0e9;
        var idx: usize = 0;
        while (idx + 1 < capsules.len) : (idx += 2) {
            const from: Vec = capsules[idx + 0];
            const to: Vec = capsules[idx + 1];
            const r: f32 = from[3];
            min_x = @min(min_x, @min(from[0], to[0]) - r);
            min_y = @min(min_y, @min(from[1], to[1]) - r);
            min_z = @min(min_z, @min(from[2], to[2]) - r);
            max_x = @max(max_x, @max(from[0], to[0]) + r);
            max_y = @max(max_y, @max(from[1], to[1]) + r);
            max_z = @max(max_z, @max(from[2], to[2]) + r);
        }
        var u_min: f32 = 1.0;
        var v_min: f32 = 1.0;
        var u_max: f32 = 0.0;
        var v_max: f32 = 0.0;
        const xs = [2]f32{ min_x, max_x };
        const ys = [2]f32{ min_y, max_y };
        const zs = [2]f32{ min_z, max_z };
        for (xs) |cx| {
            for (ys) |cy| {
                for (zs) |cz| {
                    const clip: Vec = mulMatPoint(view_proj, vec3(cx, cy, cz));
                    if (clip[3] <= 0.05) {
                        return .{ 0.0, 0.0, 1.0, 1.0 };
                    }
                    const inv_w: f32 = 1.0 / clip[3];
                    const u: f32 = 0.5 + 0.5 * clip[0] * inv_w;
                    const v: f32 = 0.5 - 0.5 * clip[1] * inv_w;
                    u_min = @min(u_min, u);
                    v_min = @min(v_min, v);
                    u_max = @max(u_max, u);
                    v_max = @max(v_max, v);
                }
            }
        }
        return .{ clamp01(u_min), clamp01(v_min), clamp01(u_max), clamp01(v_max) };
    }

    /// Render the two-channel union mask (`G` = whole body, `R` = terrain-visible body) immediately after
    /// the HDR 3D pass, sharing `scene_depth_view` read-only with zero swapchain round-trip.
    pub fn renderMask(
        self: *HikerOutline,
        frame: *z.Frame,
        scene_depth_view: ?z.wgpu.TextureViewHandle,
    ) void {
        if (self.active_capsule_count == 0) {
            return;
        }
        z.nextTextureModeRawReadOnlyDepth(
            frame.gl,
            self.mask_rt,
            scene_depth_view,
            .{ .r = 0, .g = 0, .b = 0, .a = 0 },
        );
        const mask_pass: *z.PassState = frame.gl.pass;

        // Pass 1: whole union silhouette into `G` (no depth test) so limbs fuse and foreground trees create no seam.
        z.WgpuBackend.setPipelineHandle(mask_pass, self.mask_full_pipe.handle);
        z.WgpuBackend.invalidateBindGroups(mask_pass);
        self.capsule_vs_res.bind(mask_pass);
        self.mask_full_fs_res.bind(mask_pass);
        z.wgpu.render_pass.draw(mask_pass.pass, .{
            .vertex_count = capsule_vertex_count,
            .instance_count = self.active_capsule_count,
        });

        // Pass 2: terrain-visible fragments into `R` (preserving `G = 1`), hardware depth-tested read-only.
        z.WgpuBackend.setPipelineHandle(mask_pass, self.mask_vis_pipe.handle);
        z.WgpuBackend.invalidateBindGroups(mask_pass);
        self.capsule_vs_res.bind(mask_pass);
        self.mask_vis_fs_res.bind(mask_pass);
        z.wgpu.render_pass.draw(mask_pass.pass, .{
            .vertex_count = capsule_vertex_count,
            .instance_count = self.active_capsule_count,
        });
    }

    /// Composite the dark-ink + thin-light-rim silhouette contour directly onto the already-open swapchain
    /// render pass right after HDR tone-mapping and before the 2D reticle/HUD, scissored tightly around the hiker.
    pub fn drawContour(
        self: *HikerOutline,
        swapchain_pass: *z.PassState,
        fb_width: u32,
        fb_height: u32,
    ) void {
        if (self.active_capsule_count == 0 or fb_width == 0 or fb_height == 0) {
            return;
        }
        const fw: f32 = _f32(fb_width);
        const fh: f32 = _f32(fb_height);
        const pad: f32 = self.scissor_pad_px;
        const x0_f: f32 = clamp(self.scissor_uv[0] * fw - pad, 0.0, fw);
        const y0_f: f32 = clamp(self.scissor_uv[1] * fh - pad, 0.0, fh);
        const x1_f: f32 = clamp(self.scissor_uv[2] * fw + pad, 0.0, fw);
        const y1_f: f32 = clamp(self.scissor_uv[3] * fh + pad, 0.0, fh);
        const x0: u32 = @min(floori(u32, x0_f), fb_width);
        const y0: u32 = @min(floori(u32, y0_f), fb_height);
        const x1: u32 = @min(ceili(u32, x1_f), fb_width);
        const y1: u32 = @min(ceili(u32, y1_f), fb_height);
        if (x1 <= x0 or y1 <= y0) {
            return;
        }

        z.wgpu.render_pass.setScissorRect(swapchain_pass.pass, x0, y0, x1 - x0, y1 - y0);
        z.WgpuBackend.setPipelineHandle(swapchain_pass, self.contour_pipe.handle);
        z.WgpuBackend.invalidateBindGroups(swapchain_pass);
        self.contour_fs_res.bind(swapchain_pass);
        z.wgpu.render_pass.draw(swapchain_pass.pass, .{ .vertex_count = 3, .instance_count = 1 });
        z.wgpu.render_pass.setScissorRect(swapchain_pass.pass, 0, 0, fb_width, fb_height);
    }
} else struct {};

test "packSegments converts world endpoints to floating-origin local coords, clamps radii, and caps at max_capsules" {
    var segs: [max_capsules + 4]hiker.OutlineSegment = undefined;
    for (&segs, 0..) |*s, idx| {
        const fi: f64 = _f64(idx);
        s.* = .{
            .from_world = .{ 100.0 + fi, -50.0, 20.5 },
            .to_world = .{ 100.0 + fi, -50.0, 21.0 },
            .radius_m = if (idx == 0) 0.001 else if (idx == 1) 2.5 else 0.14,
            .part = .chest,
        };
    }

    var packed_vecs: [max_capsules * 2]Vec = undefined;
    const count: u32 = packSegments(&segs, .{ 100, -50, 20 }, &packed_vecs);
    try expectEqual(_u32(max_capsules), count);

    // First segment: local x = 0, y = 0, z = 0.5 -> 1.0, radius clamped up to min_radius_m.
    try expectApproxEqAbs(@as(f32, 0.0), packed_vecs[0][0], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.0), packed_vecs[0][1], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.5), packed_vecs[0][2], 1.0e-5);
    try expectApproxEqAbs(min_radius_m, packed_vecs[0][3], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 1.0), packed_vecs[1][2], 1.0e-5);

    // Second segment: oversized radius clamped down to max_radius_m.
    try expectApproxEqAbs(@as(f32, 1.0), packed_vecs[2][0], 1.0e-5);
    try expectApproxEqAbs(max_radius_m, packed_vecs[2][3], 1.0e-5);

    // Third segment: normal anatomical radius preserved verbatim.
    try expectApproxEqAbs(@as(f32, 0.14), packed_vecs[4][3], 1.0e-5);
    try expect(capsule_vertex_count == 672);
}

test "packSegments tapers neck and clamps skull height when skeleton emits two head segments" {
    const segs = [_]hiker.OutlineSegment{
        .{
            .from_world = .{ 0.0, 0.0, 1.40 },
            .to_world = .{ 0.0, 0.0, 1.52 },
            .radius_m = 0.108,
            .part = .head,
        },
        .{
            .from_world = .{ 0.0, 0.0, 1.52 },
            .to_world = .{ 0.0, 0.0, 1.67 },
            .radius_m = 0.108,
            .part = .head,
        },
    };
    var packed_vecs: [max_capsules * 2]Vec = undefined;
    const count: u32 = packSegments(&segs, .{ 0, 0, 0 }, &packed_vecs);
    try expectEqual(@as(u32, 2), count);
    // First head segment (`neck->head`) tapers cleanly to neck thickness.
    try expectApproxEqAbs(neck_taper_radius_m, packed_vecs[0][3], 1.0e-5);
    // Second head segment (`head->crown`) caps skull radius and length to natural head height.
    try expectApproxEqAbs(skull_radius_m, packed_vecs[2][3], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 1.52) + max_skull_axis_m, packed_vecs[3][2], 1.0e-5);
}
