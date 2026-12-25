//! src/gpu/rt_kernels_tests.zig - the tests of `rt_kernels.zig`, and the root of `zbuild test-raytracer-v2`.
//!
//! The kernels run here on the processor, one invocation after another: against brute force over every triangle,
//! against each other (`.bvh2` and `.qbvh8` must draw the same pixels), against the builders' own bounds (`bvtree`),
//! against the light that must be neither made nor lost (the white furnaces), and lamps against closed formulas.
//! `runWavefrontTileCpu` and `runDenoiseAndTonemapCpu` run a whole tile that way, in the order `raytracer.zig`
//! dispatches it.

const std = @import("std");
const zm = @import("zm");
const lights = @import("raytracer_lights");
const rk = @import("rt_kernels");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Random = std.Random;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const testing_allocator = std.testing.allocator;
const zeroes = std.mem.zeroes;

const Camera3D = zm.Camera3D;
const RayCamera = zm.RayCamera;
const Vec = zm.Vec;
const angle3 = zm.angle3;
const cosTurns = zm.cosTurns;
const cross = zm.cross;
const dot3 = zm.dot3;
const inf = zm.inf;
const length3 = zm.length3;
const normalize3 = zm.normalize3;
const orderedU32ToFloat = zm.orderedU32ToFloat;
const pi = zm.pi;
const pow = zm.pow;
const splat = zm.splat;
const vec = zm.vec;
const vec4 = zm.vec4;
const _f32 = zm._f32;
const _u32 = zm._u32;
const lerp = zm.lerp;

const bvh = rk.bvh;
const tex_atlas_width = rk.tex_atlas_width;
const tex_atlas_base = rk.declared_layout.tex_atlas_base;
const material_vec4s = rk.material_vec4s;
const stat_rays = rk.stat_rays;
const stat_shadow_rays = rk.stat_shadow_rays;
const stat_stack_overflows = rk.stat_stack_overflows;
const stat_nan_guards = rk.stat_nan_guards;
const stat_hits = rk.stat_hits;
const stat_max_node_steps = rk.stat_max_node_steps;
const stat_max_tri_tests = rk.stat_max_tri_tests;
const stat_bounds_min_x = rk.stat_bounds_min_x;
const stat_bounds_min_y = rk.stat_bounds_min_y;
const stat_bounds_min_z = rk.stat_bounds_min_z;
const stat_bounds_max_x = rk.stat_bounds_max_x;
const stat_bounds_max_y = rk.stat_bounds_max_y;
const stat_bounds_max_z = rk.stat_bounds_max_z;
const stat_refit_nodes = rk.stat_refit_nodes;
const material_diffuse = rk.material_diffuse;
const material_metal = rk.material_metal;
const material_dielectric = rk.material_dielectric;
const material_emissive = rk.material_emissive;
const material_principled = rk.material_principled;
const debug_shaded = rk.debug_shaded;
const light_directional_sky = rk.light_directional_sky;
const light_indoor_point = rk.light_indoor_point;
const light_furnace = rk.light_furnace;
const light_lamps_only = rk.light_lamps_only;
const integrator_path_trace = rk.integrator_path_trace;
const integrator_direct = rk.integrator_direct;
const Material = rk.Material;
const Params = rk.Params;
const RenderBudget = rk.RenderBudget;
const GpuArenaLayout = rk.GpuArenaLayout;
const g = rk.g;
const GpuHit = rk.GpuHit;
const loadBvh2Node = rk.loadBvh2Node;
const loadQbvh8Node = rk.loadQbvh8Node;
const qbvh8NodeWorldBounds = rk.qbvh8NodeWorldBounds;
const sampleAtlasBilinear = rk.sampleAtlasBilinear;
const acesFilmic = rk.acesFilmic;
const linearToSrgbChannel = rk.linearToSrgbChannel;
const packRgba8 = rk.packRgba8;
const pixelRayDirection = rk.pixelRayDirection;
const traceBvh2Gpu = rk.traceBvh2Gpu;
const traceQbvh8Gpu = rk.traceQbvh8Gpu;
const HitNormals = rk.HitNormals;
const resolveHitNormals = rk.resolveHitNormals;
const r2Sample = rk.r2Sample;
const misPowerWeight = rk.misPowerWeight;
const writePrimaryGbuffer = rk.writePrimaryGbuffer;
const wfInitRays = rk.wfInitRays;
const wfTraceBvh2 = rk.wfTraceBvh2;
const wfTraceQbvh8 = rk.wfTraceQbvh8;
const wfShadowBvh2 = rk.wfShadowBvh2;
const wfShadowQbvh8 = rk.wfShadowQbvh8;
const wfShadeBounce = rk.wfShadeBounce;
const wfPickLight = rk.wfPickLight;
const wfShadeDebug = rk.wfShadeDebug;
const wfAccumulate = rk.wfAccumulate;
const wfDenoisePrefilter = rk.wfDenoisePrefilter;
const wfDenoiseAtrous = rk.wfDenoiseAtrous;
const tonemapDisplay = rk.tonemapDisplay;
const computeBoundsAtomic = rk.computeBoundsAtomic;
const refitBvh2Level = rk.refitBvh2Level;
const refitBvh2LevelPushed = rk.refitBvh2LevelPushed;
const refitQbvh8Level = rk.refitQbvh8Level;
const refitQbvh8LevelPushed = rk.refitQbvh8LevelPushed;

/// CPU-twin test driver matching `raytracer.dispatchDenoiseAndTonemap`: runs
/// `wfDenoisePrefilter` -> 3x `wfDenoiseAtrous` (`step = 1, 2, 4`) -> `tonemapDisplay`
/// when `enable_denoise != 0` in shaded view, or direct `tonemapDisplay` otherwise.
fn runDenoiseAndTonemapCpu(base_params: Params) void {
    var p: Params = base_params;
    if (p.enable_denoise != 0 and p.debug_view == debug_shaded) {
        p.tile_x = 0;
        p.tile_y = 0;
        p.tile_width = p.width;
        p.tile_height = p.height;
        const full_pixels: u32 = p.width * p.height;

        g.P = p;
        var pid: u32 = 0;
        while (pid < full_pixels) : (pid += 1) {
            wfDenoisePrefilter(pid);
        }

        const steps = [_]u32{ 1, 2, 4 };
        for (steps, 0..) |st, idx| {
            p.denoise_step = st;
            p.denoise_src_is_pong = @intCast(idx & 1);
            g.P = p;
            pid = 0;
            while (pid < full_pixels) : (pid += 1) {
                wfDenoiseAtrous(pid);
            }
        }

        p.denoise_src_is_pong = 1;
        g.P = p;
        pid = 0;
        while (pid < full_pixels) : (pid += 1) {
            tonemapDisplay(pid);
        }
    } else {
        const tile_pixels: u32 = p.tile_width * p.tile_height;
        g.P = p;
        var pid: u32 = 0;
        while (pid < tile_pixels) : (pid += 1) {
            tonemapDisplay(pid);
        }
    }
}

/// CPU-twin test driver matching `raytracer.dispatchWavefrontTile`: executes
/// `wfInitRays` -> (`wfTrace*` -> `wfShadeBounce`/`wfShadeDebug` -> optional `wfPickLight` and `wfShadow*`)
/// -> `wfAccumulate` -> optional SVGF denoise + `tonemapDisplay` across all tile pixels.
fn runWavefrontTileCpu(
    comptime node_format: bvh.NodeFormat,
    base_params: Params,
    include_tonemap: bool,
) void {
    const total_pixels: u32 = base_params.tile_width * base_params.tile_height;
    const is_path_mode: bool = base_params.debug_view == debug_shaded and
        base_params.integrator_mode == integrator_path_trace;
    const spp: u32 = if (is_path_mode) @max(base_params.samples_per_frame, 1) else 1;
    const base_sample: u32 = @max(base_params.sample_count, 1);

    var s_idx: u32 = 0;
    while (s_idx < spp) : (s_idx += 1) {
        var step_params: Params = base_params;
        step_params.sample_count = base_sample + s_idx;
        step_params.clear_accum = if (s_idx == 0) base_params.clear_accum else 0;
        g.P = step_params;

        var tid: u32 = 0;
        while (tid < total_pixels) : (tid += 1) {
            wfInitRays(tid);
        }

        if (is_path_mode) {
            const passes: u32 = @max(step_params.max_bounces, 1) + step_params.glass_passes;
            const run_shadows: bool = step_params.enable_shadows != 0 and
                step_params.light_kind != light_furnace;
            var pass: u32 = 0;
            while (pass < passes) : (pass += 1) {
                tid = 0;
                while (tid < total_pixels) : (tid += 1) {
                    if (node_format == .qbvh8) {
                        wfTraceQbvh8(tid);
                    } else {
                        wfTraceBvh2(tid);
                    }
                }
                tid = 0;
                while (tid < total_pixels) : (tid += 1) {
                    wfShadeBounce(tid);
                }
                if (run_shadows and step_params.light_count != 0) {
                    tid = 0;
                    while (tid < total_pixels) : (tid += 1) {
                        wfPickLight(tid);
                    }
                }
                if (run_shadows) {
                    tid = 0;
                    while (tid < total_pixels) : (tid += 1) {
                        if (node_format == .qbvh8) {
                            wfShadowQbvh8(tid);
                        } else {
                            wfShadowBvh2(tid);
                        }
                    }
                }
            }
        } else {
            tid = 0;
            while (tid < total_pixels) : (tid += 1) {
                if (node_format == .qbvh8) {
                    wfTraceQbvh8(tid);
                } else {
                    wfTraceBvh2(tid);
                }
            }
            tid = 0;
            while (tid < total_pixels) : (tid += 1) {
                wfShadeDebug(tid);
            }
            if (step_params.debug_view == debug_shaded and step_params.enable_shadows != 0) {
                if (step_params.light_count != 0) {
                    tid = 0;
                    while (tid < total_pixels) : (tid += 1) {
                        wfPickLight(tid);
                    }
                }
                tid = 0;
                while (tid < total_pixels) : (tid += 1) {
                    if (node_format == .qbvh8) {
                        wfShadowQbvh8(tid);
                    } else {
                        wfShadowBvh2(tid);
                    }
                }
            }
        }

        tid = 0;
        while (tid < total_pixels) : (tid += 1) {
            wfAccumulate(tid);
        }
        if (include_tonemap and s_idx + 1 == spp) {
            runDenoiseAndTonemapCpu(step_params);
        }
    }
}

test "rt_kernels: Params alignment, IEC sRGB transfer curve, and ACES safety" {
    try expectEqual(@as(usize, 0), @sizeOf(Params) % 16);
    try expectEqual(@as(u32, 0xFF000000), packRgba8(vec(0.0, 0.0, 0.0)));
    try expectEqual(@as(u32, 0xFFFFFFFF), packRgba8(vec(1.0, 1.0, 1.0)));

    // IEC 61966-2-1 sRGB linear toe below 0.0031308 and mid-gray (~0.5 linear -> ~0.735 sRGB).
    try expectApproxEqAbs(@as(f32, 0.01292), linearToSrgbChannel(0.001), 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.73536), linearToSrgbChannel(0.5), 1.0e-4);

    // ACES clamps negative inputs safely and preserves strict channel ordering.
    const mapped: Vec = acesFilmic(vec(1.0, 0.5, -2.0));
    try expect(mapped[0] > mapped[1] and mapped[1] > mapped[2]);
    try expect(mapped[0] <= 1.0 and mapped[2] == 0.0);
}

test "rt_kernels: GpuArenaLayout, counted by hand for pictures of 720p, 1080p and a phone" {
    // 1280 x 720, 600,000 triangles, 2048 x 2048 texels: the lengths the arrays had when they were constants.
    const desktop: GpuArenaLayout = .compute(.twin);
    try expectEqual(@as(u32, 9_600_000), desktop.nodes);
    try expectEqual(@as(u32, 5_400_000), desktop.prims);
    try expectEqual(@as(u32, 4_800_000 + 4_194_304), desktop.prim_meta);
    // 8,192 entities, then 4,096 lights, then the lists of 2,048 places.
    try expectEqual(@as(u32, 32_768), desktop.light_base);
    try expectEqual(@as(u32, 32_768 + 20_480), desktop.near_base);
    try expectEqual(@as(u32, 32_768 + 20_480 + 34_816), desktop.instances);
    try expectEqual(@as(u32, 921_600 + 1_048_576 + 921_600), desktop.accum);
    try expectEqual(@as(u32, 921_600 + 1_048_576 + 3_686_400), desktop.display);
    try expectEqual(@as(u32, 1_970_176), desktop.denoise_pong_base);
    try expectEqual(@as(u32, 1_970_176), desktop.gbuf_base);
    try expectEqual(@as(u32, 4_800_000), desktop.tex_atlas_base);

    // 1920 x 1080: one plane is longer than a tile's rays, so the place the two share is as long as the plane.
    const full_hd: GpuArenaLayout = .compute(.{ .pixels = 1920 * 1080 });
    try expectEqual(@as(u32, 3 * 2_073_600), full_hd.accum);
    try expectEqual(@as(u32, 2 * 2_073_600), full_hd.denoise_pong_base);

    // 240 x 480 is less than a tile holds: the tile's planes are as long as the picture needs. With 1,000 triangles and
    // 10 rows of textures.
    const phone: GpuArenaLayout = .compute(.{
        .pixels = 240 * 480,
        .node_words = 12_345,
        .triangles = 1_000,
        .atlas_rows = 10,
    });
    // The nodes are read four words at a time: 12,345 words need 3,087 fours.
    try expectEqual(@as(u32, 12_348), phone.nodes);
    try expectEqual(@as(u32, 9_000), phone.prims);
    try expectEqual(@as(u32, 8_000 + 20_480), phone.prim_meta);
    try expectEqual(@as(u32, 115_200 + 921_600 + 115_200), phone.accum);
    try expectEqual(@as(u32, 115_200 + 921_600 + 460_800), phone.display);
    // Bytes: 4 a word (nodes, prims, prim_meta, display, 16 counters), 16 a Vec (1 instance, 256 materials, accum).
    const phone_words: u64 = 12_348 + 9_000 + 28_480 + 1_497_600 + 16;
    const phone_vecs: u64 = 4 + 1_792 + 1_152_000;
    try expectEqual(phone_words * 4 + phone_vecs * 16, phone.byteCount());

    // An empty scene still binds: no field is empty.
    const empty: GpuArenaLayout = .compute(.{ .pixels = 64 });
    try expect(empty.nodes > 0 and empty.prims > 0 and empty.prim_meta > 0 and empty.instances > 0);
}

test "rt_kernels: RenderBudget.fits judges the picture and each part of a scene by itself" {
    const twin: RenderBudget = .twin;
    try expect(twin.fits(.largest));
    try expect(!RenderBudget.largest.fits(twin));
    const picture_alone: RenderBudget = .{ .pixels = 1280 * 720 };
    try expect(picture_alone.fits(twin));
    inline for (.{ "pixels", "node_words", "triangles", "instances", "lights", "near_places", "atlas_rows" }) |part| {
        var heavier: RenderBudget = twin;
        @field(heavier, part) += 1;
        try expect(!heavier.fits(twin));
    }
}

test "rt_kernels: buffers as short as the picture and the scene draw what the long ones draw" {
    // The Cornell box at 16 x 16, its white walls textured, denoised: every plane of the buffers is in use. Drawn over
    // buffers laid out for the twin's largest picture, then over ones for this picture and this scene alone.
    //
    // Everything is spoiled first, so a kernel that reads past the short buffers finds what no scene holds, and one
    // that writes there leaves its trace.
    const gpa: Allocator = testing_allocator;
    const tris: []bvh.Triangle = try bvh.buildCornellShowcaseMesh(gpa);
    defer gpa.free(tris);
    var tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, tris, .{});
    defer tree.deinit(gpa);

    const side: u32 = 16;
    const pixels: u32 = side * side;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 1.0, 3.55),
        .target = vec(0.0, 1.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(side), _f32(side));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(side - 1));
    const step_down: Vec = -ray_cam.pdv;
    var params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = side,
        .height = side,
        .tile_width = side,
        .tile_height = side,
        .sample_count = 1,
        .samples_per_frame = 2,
        .max_bounces = 4,
        .node_count = _u32(tree.nodes.len),
        .light_kind = light_indoor_point,
        .enable_shadows = 1,
        .integrator_mode = integrator_path_trace,
        .robust_mode = 1,
        .enable_denoise = 1,
        .clear_accum = 1,
    };

    const atlas_rows: u32 = 3;
    const layouts = [2]GpuArenaLayout{
        .compute(.twin),
        .compute(.{
            .pixels = side * side,
            .node_words = _u32(tree.nodes.len * bvh.qbvh8_node_words),
            .triangles = _u32(tree.prims.len),
            .atlas_rows = atlas_rows,
        }),
    };
    const spoiled_word: u32 = 0x7FC0_0000;
    const spoiled_vec: Vec = splat(3.0e33);
    var shown: [2][pixels]u32 = undefined;
    var summed: [2][pixels]Vec = undefined;
    for (layouts, &shown, &summed) |layout, *display, *accum| {
        inline for (.{ "nodes", "prims", "prim_meta", "display" }) |field| {
            @memset(&@field(g.B, field), spoiled_word);
        }
        inline for (.{ "instances", "materials", "accum" }) |field| {
            @memset(&@field(g.B, field), spoiled_vec);
        }
        @memset(&g.B.stats, 0);

        tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
        // Its texture is one colour, in the atlas's last row.
        const texel: Vec = vec4(0.0, _f32(atlas_rows - 1), 1.0, 1.0);
        g.B.prim_meta[layout.tex_atlas_base + (atlas_rows - 1) * tex_atlas_width] = 0xFF40_C0E0;
        for (0..8) |slot| {
            const material: Material = switch (slot) {
                0 => .{ .albedo = vec(0.9, 0.9, 0.9), .base_color_rect = texel },
                3 => .{ .kind = material_emissive, .emission = vec(14.0, 12.6, 10.4) },
                7 => .{ .albedo = vec(0.92, 0.94, 0.96), .kind = material_metal, .roughness = 0.03 },
                else => .{ .albedo = vec(0.6, 0.3, 0.2) },
            };
            const words: [material_vec4s]Vec = material.pack();
            @memcpy(g.B.materials[slot * material_vec4s ..][0..material_vec4s], &words);
        }

        params.setLayout(layout);
        runWavefrontTileCpu(.qbvh8, params, true);
        try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
        @memcpy(display, g.B.display[0..pixels]);
        @memcpy(accum, g.B.accum[0..pixels]);

        try expect(std.mem.allEqual(u32, g.B.nodes[layout.nodes..], spoiled_word));
        try expect(std.mem.allEqual(u32, g.B.prims[layout.prims..], spoiled_word));
        try expect(std.mem.allEqual(u32, g.B.prim_meta[layout.prim_meta..], spoiled_word));
        try expect(std.mem.allEqual(u32, g.B.display[layout.display..], spoiled_word));
        for (g.B.accum[layout.accum..]) |untouched| {
            try expect(untouched[0] == spoiled_vec[0] and untouched[3] == spoiled_vec[3]);
        }
    }
    try expectEqualSlices(u32, &shown[0], &shown[1]);
    for (summed[0], summed[1]) |long, short| {
        try expectEqual(long, short);
    }
    // The texture is seen: its blue is a quarter of its red, where a plain wall's are alike.
    const wall: Vec = summed[1][2 * side + side / 2];
    try expect(wall[2] < wall[0] * 0.8);
}

test "rt_kernels: top row points up (+Y sky) and bottom row points down (-Y ground)" {
    const cam3d: Camera3D = .{
        .position = vec(0.0, 1.5, 4.0),
        .target = vec(0.0, 1.5, 0.0),
        .fovy_deg = 45.0,
    };
    const w: u32 = 16;
    const h: u32 = 16;
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;
    const params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
    };
    const top_dir: Vec = pixelRayDirection(params, w / 2, 0);
    const bot_dir: Vec = pixelRayDirection(params, w / 2, h - 1);
    try expect(top_dir[1] > 0.1);
    try expect(bot_dir[1] < -0.1);
}

test "rt_kernels: traceBvh2Gpu matches brute-force oracle across all 3 robust modes on Cornell Box" {
    const gpa: Allocator = testing_allocator;
    const tris: []bvh.Triangle = try bvh.buildCornellBoxMesh(gpa);
    defer gpa.free(tris);
    var tree: bvh.Bvh2 = try bvh.buildBvh2(gpa, tris, .{});
    defer tree.deinit(gpa);

    tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const default_mat: [material_vec4s]Vec = (Material{}).pack();
    for (0..6) |mat_idx| {
        const base: usize = mat_idx * material_vec4s;
        @memcpy(g.B.materials[base .. base + material_vec4s], &default_mat);
    }

    const w: u32 = 16;
    const h: u32 = 16;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 1.0, 3.6),
        .target = vec(0.0, 1.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;
    const node_count: u32 = _u32(tree.nodes.len);

    inline for ([_]bvh.RobustMode{ .fast_moeller, .robust_pluecker, .robust_woop }) |mode| {
        const params: Params = .{
            .cam_origin_x = ray_cam.origin[0],
            .cam_origin_y = ray_cam.origin[1],
            .cam_origin_z = ray_cam.origin[2],
            .viewport_top_left_x = viewport_top_left[0],
            .viewport_top_left_y = viewport_top_left[1],
            .viewport_top_left_z = viewport_top_left[2],
            .pixel_step_right_x = ray_cam.pdu[0],
            .pixel_step_right_y = ray_cam.pdu[1],
            .pixel_step_right_z = ray_cam.pdu[2],
            .pixel_step_down_x = step_down[0],
            .pixel_step_down_y = step_down[1],
            .pixel_step_down_z = step_down[2],
            .width = w,
            .height = h,
            .tile_width = w,
            .tile_height = h,
            .robust_mode = @backingInt(mode),
            .node_count = node_count,
            .light_kind = light_indoor_point,
            .enable_shadows = 1,
        };

        var py: u32 = 0;
        var hits_found: u32 = 0;
        while (py < h) : (py += 1) {
            var px: u32 = 0;
            while (px < w) : (px += 1) {
                const ray: bvh.TraceRay = .{
                    .origin = ray_cam.origin,
                    .dir = pixelRayDirection(params, px, py),
                    .t_near = 1.0e-4,
                    .t_far = 1.0e5,
                };
                const gpu_hit: GpuHit = traceBvh2Gpu(
                    .closest,
                    mode,
                    .none,
                    0,
                    node_count,
                    false,
                    bvh.default_instance_mask,
                    ray,
                );
                const ref_hit: ?bvh.Hit = bvh.traceBruteForce(.closest, mode, .none, tris, ray);
                try expectEqual(@as(u32, 0), gpu_hit.stack_overflows);
                try expectEqual(ref_hit != null, gpu_hit.hit);
                if (ref_hit) |ref| {
                    hits_found += 1;
                    try expectApproxEqAbs(ref.t, gpu_hit.t, 1.0e-4);
                    const got_prim_id: u32 = g.B.prim_meta[gpu_hit.tri_index * bvh.tri_meta_words];
                    if (got_prim_id != ref.prim_id) {
                        const tie_hit: ?bvh.TriHit = bvh.intersectTriangle(
                            mode,
                            .none,
                            ray,
                            bvh.WoopPrecalc.init(ray.dir),
                            tris[got_prim_id].verts(),
                        );
                        try expect(tie_hit != null);
                        try expectApproxEqAbs(ref.t, tie_hit.?.t, 1.0e-4);
                    }
                }
            }
        }
        try expect(hits_found > 100);
    }

    // Exercise the full Wavefront `BVH2` + `tonemapDisplay` pipeline on the CPU twin.
    @memset(&g.B.stats, 0);
    const run_params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .sample_count = 1,
        .robust_mode = @backingInt(bvh.RobustMode.robust_pluecker),
        .node_count = node_count,
        .light_kind = light_indoor_point,
        .enable_shadows = 1,
        .integrator_mode = integrator_direct,
    };
    const total_pixels: u32 = w * h;
    runWavefrontTileCpu(.bvh2, run_params, true);
    try expectEqual(total_pixels, g.B.stats[stat_rays]);
    try expect(g.B.stats[stat_hits] > 100);
    try expect(g.B.stats[stat_shadow_rays] > 80);
    try expect(g.B.stats[stat_max_node_steps] > 0);
    try expect(g.B.stats[stat_max_tri_tests] > 0);
    try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
    _ = inf;
}

/// Whether a ray comes to its two nearest triangles at the very same distance, as it does on the edge of two walls.
/// Either of them is then the nearest, and which one a walk ends with is the last one it happened to test.
fn meetsTwoAtOnce(tris: []const bvh.Triangle, ray: bvh.TraceRay) bool {
    const nearest: bvh.Hit = bvh.traceBruteForce(.closest, .robust_pluecker, .none, tris, ray) orelse return false;
    var count_there: u32 = 0;
    for (tris) |tri| {
        if (bvh.intersectTrianglePluecker(.none, ray, tri.verts())) |hit| {
            count_there += @intFromBool(hit.t == nearest.t);
        }
    }
    return count_there >= 2;
}

test "rt_kernels: traceQbvh8Gpu and Wavefront QBVH8 match brute-force oracle and BVH2 pixels" {
    const gpa: Allocator = testing_allocator;
    const tris: []bvh.Triangle = try bvh.buildCornellBoxMesh(gpa);
    defer gpa.free(tris);
    var bvh2_tree: bvh.Bvh2 = try bvh.buildBvh2(gpa, tris, .{});
    defer bvh2_tree.deinit(gpa);
    var qbvh_tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, tris, .{});
    defer qbvh_tree.deinit(gpa);

    const default_mat: [material_vec4s]Vec = (Material{}).pack();
    for (0..6) |mat_idx| {
        const base: usize = mat_idx * material_vec4s;
        @memcpy(g.B.materials[base .. base + material_vec4s], &default_mat);
    }

    const w: u32 = 16;
    const h: u32 = 16;
    const total_pixels: u32 = w * h;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 1.0, 3.6),
        .target = vec(0.0, 1.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    // First render baseline `BVH2` image into `bvh2_pixels`.
    bvh2_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const bvh2_params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .sample_count = 1,
        .robust_mode = @backingInt(bvh.RobustMode.robust_pluecker),
        .node_count = _u32(bvh2_tree.nodes.len),
        .light_kind = light_indoor_point,
        .enable_shadows = 1,
        .integrator_mode = integrator_direct,
    };
    var bvh2_pixels: [w * h]u32 = undefined;
    runWavefrontTileCpu(.bvh2, bvh2_params, true);
    @memcpy(&bvh2_pixels, g.B.display[0..total_pixels]);

    // Now upload `QBVH8` and verify brute-force oracle across all 3 modes + pixel parity with `BVH2`.
    qbvh_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const qbvh_node_count: u32 = _u32(qbvh_tree.nodes.len);

    inline for ([_]bvh.RobustMode{ .fast_moeller, .robust_pluecker, .robust_woop }) |mode| {
        var py: u32 = 0;
        var hits_found: u32 = 0;
        while (py < h) : (py += 1) {
            var px: u32 = 0;
            while (px < w) : (px += 1) {
                const ray: bvh.TraceRay = .{
                    .origin = ray_cam.origin,
                    .dir = pixelRayDirection(bvh2_params, px, py),
                    .t_near = 1.0e-4,
                    .t_far = 1.0e5,
                };
                const gpu_hit: GpuHit = traceQbvh8Gpu(
                    .closest,
                    mode,
                    .none,
                    0,
                    qbvh_node_count,
                    false,
                    bvh.default_instance_mask,
                    ray,
                );
                const ref_hit: ?bvh.Hit = bvh.traceBruteForce(.closest, mode, .none, tris, ray);
                try expectEqual(@as(u32, 0), gpu_hit.stack_overflows);
                try expectEqual(ref_hit != null, gpu_hit.hit);
                if (ref_hit) |ref| {
                    hits_found += 1;
                    try expectApproxEqAbs(ref.t, gpu_hit.t, 1.0e-4);
                }
            }
        }
        try expect(hits_found > 100);
    }

    @memset(&g.B.stats, 0);
    var qbvh_params: Params = bvh2_params;
    qbvh_params.node_format = @backingInt(bvh.NodeFormat.qbvh8);
    qbvh_params.node_count = qbvh_node_count;
    runWavefrontTileCpu(.qbvh8, qbvh_params, true);
    var tie_count: u32 = 0;
    for (0..total_pixels) |pid| {
        const pixel_ray: bvh.TraceRay = .{
            .origin = ray_cam.origin,
            .dir = pixelRayDirection(bvh2_params, _u32(pid % w), _u32(pid / w)),
            .t_near = 1.0e-4,
            .t_far = 1.0e5,
        };
        if (meetsTwoAtOnce(tris, pixel_ray)) {
            tie_count += 1;
        } else {
            try expectEqual(bvh2_pixels[pid], g.B.display[pid]);
        }
    }
    // The camera looks straight down the box, whose four long edges lie on the diagonals of the picture.
    try expect(tie_count <= 2 * w);
    try expectEqual(total_pixels, g.B.stats[stat_rays]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
}

test "rt_kernels: traceQbvh8Gpu slips through no shared edge, and opens no more nodes than the processor's walk" {
    const gpa: Allocator = testing_allocator;
    var grid: bvh.DisplacedGrid = try bvh.buildDisplacedGridMesh(gpa, 32, 32, vec(13.73, -7.29, 5.11), 3.5);
    defer grid.deinit(gpa);
    var tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, grid.tris, .{});
    defer tree.deinit(gpa);
    tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const node_count: u32 = _u32(tree.nodes.len);
    const mask: u32 = bvh.default_instance_mask;

    var random_numbers: Random.DefaultPrng = .init(0x2026_1225);
    const rng: Random = random_numbers.random();
    var hit_count: u32 = 0;
    var node_steps: u32 = 0;
    var processor_steps: u32 = 0;
    for (0..20_000) |round| {
        // From all around, at an edge that two triangles share or at a corner where six meet; and one in eight straight
        // along an axis, where a box is met on nothing but its own planes.
        const aimed_at: bvh.Triangle = grid.tris[rng.uintLessThan(usize, grid.tris.len)];
        const along_edge: f32 = if (round % 4 == 0) 0.0 else rng.float(f32);
        const target: Vec = aimed_at.v0 + (aimed_at.v1 - aimed_at.v0) * splat(along_edge);
        var away: [4]f32 = .{ rng.float(f32) - 0.5, rng.float(f32) - 0.5, rng.float(f32) - 0.5, 0.0 };
        if (round % 8 == 1) {
            const kept_axis: usize = rng.uintLessThan(usize, 3);
            for (0..3) |axis| {
                away[axis] = if (axis == kept_axis) away[axis] else 0.0;
            }
        }
        const origin: Vec = target + @as(Vec, away) * splat(24.0);
        const ray: bvh.TraceRay = .{ .origin = origin, .dir = target - origin, .t_near = 0.0, .t_far = 1.0e5 };

        const hit: GpuHit = traceQbvh8Gpu(.closest, .robust_pluecker, .none, 0, node_count, false, mask, ray);
        const shadow: GpuHit = traceQbvh8Gpu(.occluded, .robust_pluecker, .none, 0, node_count, false, mask, ray);
        var stats: bvh.TraceStats = .{};
        const found: ?bvh.Hit = bvh.traceQbvh8(.closest, .robust_pluecker, .none, &tree, ray, &stats);
        try expectEqual(found != null, hit.hit);
        try expectEqual(found != null, shadow.hit);
        if (found) |processor_hit| {
            // The same place, not the same bits: a triangle seen edge-on has its distance wrong in the fifth digit, and
            // whether it is asked, at a corner where others are just as near, depends on the order.
            try expectApproxEqAbs(processor_hit.t, hit.t, 1.0e-3);
        }
        try expectEqual(@as(u32, 0), hit.stack_overflows);
        hit_count += @intFromBool(hit.hit);
        node_steps += hit.node_steps;
        processor_steps += stats.node_steps;
    }
    try expect(hit_count > 19_000);
    // The boxes are met a few ulps larger than the processor's walk meets them: a node in a hundred more, at the most.
    try expect(node_steps <= processor_steps + processor_steps / 100);
}

test "rt_kernels: a walk that would never end is stopped at its limit, and counted" {
    // The inner node of each tree is its own child: a ray that meets its box comes back to it for ever.
    const around: bvh.Bounds3 = .{ .lower = splat(-1.0), .upper = splat(1.0) };
    const far_away: bvh.Bounds3 = .{ .lower = splat(50.0), .upper = splat(51.0) };
    const two_wide_tree = [_]bvh.Bvh2Node{ .packInternal(around, 0), .packLeaf(far_away, 0, 1, false) };
    var eight_wide_node: bvh.Qbvh8Node = zeroes(bvh.Qbvh8Node);
    eight_wide_node.origin_x = -1.0;
    eight_wide_node.origin_y = -1.0;
    eight_wide_node.origin_z = -1.0;
    eight_wide_node.scale_x = 2.0 / 255.0;
    eight_wide_node.scale_y = 2.0 / 255.0;
    eight_wide_node.scale_z = 2.0 / 255.0;
    eight_wide_node.meta_lo = bvh.encodeQbvh8InternalMeta(0);
    eight_wide_node.qhi_x_lo = 0xFF;
    eight_wide_node.qhi_y_lo = 0xFF;
    eight_wide_node.qhi_z_lo = 0xFF;

    const ray: bvh.TraceRay = .{
        .origin = vec(0.1, 0.2, 5.0),
        .dir = vec(0.0, 0.0, -1.0),
        .t_near = 0.0,
        .t_far = 1.0e5,
    };
    const mask: u32 = bvh.default_instance_mask;
    inline for (.{ bvh.QueryKind.closest, bvh.QueryKind.occluded }) |query_kind| {
        for (two_wide_tree, 0..) |node, node_idx| {
            g.B.nodes[node_idx * bvh.bvh2_node_words ..][0..bvh.bvh2_node_words].* = node.toWords();
        }
        const in_two_wide: GpuHit = traceBvh2Gpu(query_kind, .robust_pluecker, .none, 0, 2, false, mask, ray);
        g.B.nodes[0..bvh.qbvh8_node_words].* = eight_wide_node.toWords();
        const in_eight_wide: GpuHit = traceQbvh8Gpu(query_kind, .robust_pluecker, .none, 0, 1, false, mask, ray);
        for ([_]GpuHit{ in_two_wide, in_eight_wide }) |walk| {
            try expect(!walk.hit);
            try expectEqual(rk.max_walk_turns, walk.node_steps);
            try expectEqual(@as(u32, 1), walk.stack_overflows);
        }
    }
}

test "rt_kernels: two-level TLAS/BLAS GPU traversal matches world-space oracle and BVH2/QBVH8 pixel parity" {
    const gpa: Allocator = testing_allocator;

    const torus: []bvh.Triangle = try bvh.buildTorusMesh(gpa, 0.72, 0.24, 12, 8, 1);
    defer gpa.free(torus);
    const crystal: []bvh.Triangle = try bvh.buildCrystalSpireMesh(gpa, 2);
    defer gpa.free(crystal);
    const platform: []bvh.Triangle = try bvh.buildGroundPlatformMesh(gpa, 3.6, 0);
    defer gpa.free(platform);
    const meshes = [_][]const bvh.Triangle{ torus, crystal, platform };

    var blases2: [3]bvh.Bvh2 = undefined;
    var blases8: [3]bvh.Qbvh8 = undefined;
    for (meshes, 0..) |m, i| {
        blases2[i] = try bvh.buildBvh2(gpa, m, .{});
        blases8[i] = try bvh.buildQbvh8(gpa, m, .{});
    }
    defer for (&blases2) |*b| {
        b.deinit(gpa);
    };
    defer for (&blases8) |*b| {
        b.deinit(gpa);
    };

    // Build 12 diverse instances including non-uniform scaling, mirrored `det < 0`,
    // material overrides, and mixed visibility masks (`0x01`, `0x02`).
    var instances: [12]bvh.Instance = undefined;
    instances[0] = bvh.Instance.init(bvh.Affine3.identity, 2, 0, 1, 0xFF);
    instances[1] = bvh.Instance.init(
        bvh.Affine3.fromTrs(vec(0.0, 1.0, 0.0), vec(0.3, 0.7, 0.2), vec(1.1, 0.85, 1.1)),
        0,
        1,
        2,
        0xFF,
    );
    for (2..12) |idx| {
        const angle: f32 = _f32(idx - 2) * 0.6283185;
        const mirror_x: f32 = if (idx % 3 == 0) -0.75 else 0.75;
        const xform: bvh.Affine3 = .fromTrs(
            vec(@cos(angle) * 2.1, 0.55 + _f32(idx % 3) * 0.45, @sin(angle) * 2.1),
            vec(angle * 0.4, angle, angle * 0.25),
            vec(mirror_x, 0.9 + _f32(idx % 2) * 0.4, 0.65),
        );
        const mask: u32 = if (idx % 4 == 0) 0x02 else 0x01;
        instances[idx] = bvh.Instance.init(xform, @intCast(idx % 2), _u32(idx), @intCast((idx % 5) + 1), mask);
    }

    var tlas2: bvh.TlasBvh2 = try bvh.buildTlasBvh2(gpa, &blases2, &instances, .{});
    defer tlas2.deinit(gpa);
    var tlas8: bvh.TlasQbvh8 = try bvh.buildTlasQbvh8(gpa, &blases8, &instances, .{});
    defer tlas8.deinit(gpa);

    const palette = [_]Material{
        .{ .albedo = vec(0.55, 0.58, 0.64) },
        .{ .albedo = vec(0.84, 0.34, 0.22) },
        .{ .albedo = vec(0.18, 0.68, 0.46) },
        .{ .albedo = vec(0.24, 0.50, 0.84) },
        .{ .albedo = vec(0.86, 0.66, 0.22) },
        .{ .albedo = vec(0.66, 0.36, 0.78) },
    };
    for (palette, 0..) |mat, mat_idx| {
        const packed_mat: [material_vec4s]Vec = mat.pack();
        const base: usize = mat_idx * material_vec4s;
        @memcpy(g.B.materials[base .. base + material_vec4s], &packed_mat);
    }

    const w: u32 = 16;
    const h: u32 = 16;
    const total_pixels: u32 = w * h;
    const cam3d: Camera3D = .{
        .position = vec(4.6, 2.7, 4.6),
        .target = vec(0.0, 0.75, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    // 1. Pack two-level BVH2 into GPU storage buffers and test oracle + full render.
    var blas2_roots: [3]u32 = undefined;
    bvh.packTwoLevelBvh2Gpu(
        &tlas2,
        &blases2,
        &g.B.nodes,
        &g.B.prims,
        &g.B.prim_meta,
        &g.B.instances,
        &blas2_roots,
    );
    const layout2: bvh.TwoLevelGpuLayout = bvh.measureTwoLevelBvh2Layout(&tlas2, &blases2);
    const bvh2_params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .sample_count = 1,
        .robust_mode = @backingInt(bvh.RobustMode.robust_pluecker),
        .node_count = _u32(layout2.total_nodes),
        .light_kind = light_directional_sky,
        .enable_shadows = 1,
        .tlas_enabled = 1,
        .integrator_mode = integrator_direct,
    };

    for ([_]u32{ 0xFF, 0x01 }) |ray_mask| {
        inline for ([_]bvh.RobustMode{ .fast_moeller, .robust_pluecker, .robust_woop }) |mode| {
            var py: u32 = 0;
            while (py < h) : (py += 1) {
                var px: u32 = 0;
                while (px < w) : (px += 1) {
                    const ray: bvh.TraceRay = .{
                        .origin = ray_cam.origin,
                        .dir = pixelRayDirection(bvh2_params, px, py),
                        .t_near = 1.0e-4,
                        .t_far = 1.0e5,
                    };
                    const hit2: GpuHit = traceBvh2Gpu(
                        .closest,
                        mode,
                        .none,
                        0,
                        _u32(layout2.total_nodes),
                        true,
                        ray_mask,
                        ray,
                    );
                    const ref_hit: ?bvh.Hit = bvh.traceInstancedBruteForce(
                        .closest,
                        mode,
                        .none,
                        &meshes,
                        &instances,
                        ray,
                        ray_mask,
                    );
                    try expectEqual(@as(u32, 0), hit2.stack_overflows);
                    try expectEqual(ref_hit != null, hit2.hit);
                    if (ref_hit) |ref| {
                        try expectApproxEqAbs(ref.t, hit2.t, 5.0e-4);
                        if (hit2.instance_id == ref.instance_id) {
                            const n_ref: Vec = normalize3(ref.geom_normal);
                            const n_gpu: Vec = normalize3(hit2.geom_normal);
                            try expect(dot3(n_ref, n_gpu) > 0.999);
                        }
                    }
                    const ref_occ: bool = bvh.traceInstancedBruteForce(
                        .occluded,
                        mode,
                        .none,
                        &meshes,
                        &instances,
                        ray,
                        ray_mask,
                    ) != null;
                    const occ2: bool = traceBvh2Gpu(
                        .occluded,
                        mode,
                        .none,
                        0,
                        _u32(layout2.total_nodes),
                        true,
                        ray_mask,
                        ray,
                    ).hit;
                    try expectEqual(ref_occ, occ2);
                }
            }
        }
    }

    var bvh2_pixels: [w * h]u32 = undefined;
    runWavefrontTileCpu(.bvh2, bvh2_params, true);
    @memcpy(&bvh2_pixels, g.B.display[0..total_pixels]);

    // 2. Pack two-level QBVH8 into GPU storage buffers and verify oracle + exact pixel parity with BVH2.
    var blas8_roots: [3]u32 = undefined;
    bvh.packTwoLevelQbvh8Gpu(
        &tlas8,
        &blases8,
        &g.B.nodes,
        &g.B.prims,
        &g.B.prim_meta,
        &g.B.instances,
        &blas8_roots,
    );
    const layout8: bvh.TwoLevelGpuLayout = bvh.measureTwoLevelQbvh8Layout(&tlas8, &blases8);
    var qbvh_params: Params = bvh2_params;
    qbvh_params.node_format = @backingInt(bvh.NodeFormat.qbvh8);
    qbvh_params.node_count = _u32(layout8.total_nodes);

    for ([_]u32{ 0xFF, 0x01 }) |ray_mask| {
        inline for ([_]bvh.RobustMode{ .fast_moeller, .robust_pluecker, .robust_woop }) |mode| {
            var py: u32 = 0;
            while (py < h) : (py += 1) {
                var px: u32 = 0;
                while (px < w) : (px += 1) {
                    const ray: bvh.TraceRay = .{
                        .origin = ray_cam.origin,
                        .dir = pixelRayDirection(qbvh_params, px, py),
                        .t_near = 1.0e-4,
                        .t_far = 1.0e5,
                    };
                    const hit8: GpuHit = traceQbvh8Gpu(
                        .closest,
                        mode,
                        .none,
                        0,
                        _u32(layout8.total_nodes),
                        true,
                        ray_mask,
                        ray,
                    );
                    const ref_hit: ?bvh.Hit = bvh.traceInstancedBruteForce(
                        .closest,
                        mode,
                        .none,
                        &meshes,
                        &instances,
                        ray,
                        ray_mask,
                    );
                    try expectEqual(@as(u32, 0), hit8.stack_overflows);
                    try expectEqual(ref_hit != null, hit8.hit);
                    if (ref_hit) |ref| {
                        try expectApproxEqAbs(ref.t, hit8.t, 5.0e-4);
                        if (hit8.instance_id == ref.instance_id) {
                            const n_ref: Vec = normalize3(ref.geom_normal);
                            const n_gpu: Vec = normalize3(hit8.geom_normal);
                            try expect(dot3(n_ref, n_gpu) > 0.999);
                        }
                    }
                    const ref_occ: bool = bvh.traceInstancedBruteForce(
                        .occluded,
                        mode,
                        .none,
                        &meshes,
                        &instances,
                        ray,
                        ray_mask,
                    ) != null;
                    const occ8: bool = traceQbvh8Gpu(
                        .occluded,
                        mode,
                        .none,
                        0,
                        _u32(layout8.total_nodes),
                        true,
                        ray_mask,
                        ray,
                    ).hit;
                    try expectEqual(ref_occ, occ8);
                }
            }
        }
    }

    @memset(&g.B.stats, 0);
    runWavefrontTileCpu(.qbvh8, qbvh_params, true);
    for (0..total_pixels) |pid| {
        try expectEqual(bvh2_pixels[pid], g.B.display[pid]);
    }
    try expectEqual(total_pixels, g.B.stats[stat_rays]);
    try expect(g.B.stats[stat_hits] > 80);
    try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);

    // 3. Verify incremental dynamic TLAS REFIT (`packTlasUpdateQbvh8Gpu` touches ZERO BLAS nodes).
    for (1..instances.len) |idx| {
        const spin: bvh.Affine3 = .mul(bvh.Affine3.fromRotationY(0.45), instances[idx].obj_to_world);
        instances[idx].setTransform(.mul(bvh.Affine3.fromTranslation(vec(0.2, 0.15, -0.25)), spin));
    }
    const scratch: []bvh.Bounds3 = try gpa.alloc(bvh.Bounds3, tlas8.nodes.len);
    defer gpa.free(scratch);
    bvh.refitTlasQbvh8(&tlas8, &blases8, &instances, scratch);
    bvh.packTlasUpdateQbvh8Gpu(
        &tlas8,
        &blas8_roots,
        g.B.nodes[0 .. tlas8.nodes.len * bvh.qbvh8_node_words],
        &g.B.instances,
    );
    var py: u32 = 0;
    while (py < h) : (py += 1) {
        var px: u32 = 0;
        while (px < w) : (px += 1) {
            const ray: bvh.TraceRay = .{
                .origin = ray_cam.origin,
                .dir = pixelRayDirection(qbvh_params, px, py),
                .t_near = 1.0e-4,
                .t_far = 1.0e5,
            };
            const hit8: GpuHit = traceQbvh8Gpu(
                .closest,
                .robust_pluecker,
                .none,
                0,
                _u32(layout8.total_nodes),
                true,
                0xFF,
                ray,
            );
            const ref_hit: ?bvh.Hit = bvh.traceInstancedBruteForce(
                .closest,
                .robust_pluecker,
                .none,
                &meshes,
                &instances,
                ray,
                0xFF,
            );
            try expectEqual(ref_hit != null, hit8.hit);
            if (ref_hit) |ref| {
                try expectApproxEqAbs(ref.t, hit8.t, 5.0e-4);
            }
        }
    }
}

test "rt_kernels: white furnace energy conservation across diffuse, metal, and dielectric BSDFs" {
    const gpa: Allocator = testing_allocator;
    var sphere_tris: ArrayList(bvh.Triangle) = .empty;
    defer sphere_tris.deinit(gpa);
    try bvh.appendUvSphere(gpa, &sphere_tris, vec(0.0, 0.0, 0.0), 0.75, 24, 14, 0);

    var qbvh: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, sphere_tris.items, .{});
    defer qbvh.deinit(gpa);
    qbvh.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);

    const w: u32 = 12;
    const h: u32 = 12;
    const total_pixels: u32 = w * h;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 0.0, 2.2),
        .target = vec(0.0, 0.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    const furnace_materials = [_]Material{
        .{ .albedo = vec(1.0, 1.0, 1.0), .kind = material_diffuse },
        .{ .albedo = vec(1.0, 1.0, 1.0), .kind = material_metal, .roughness = 0.0 },
        .{ .albedo = vec(1.0, 1.0, 1.0), .kind = material_dielectric, .ior = 1.5, .roughness = 0.0 },
    };

    for (furnace_materials) |mat| {
        const packed_mat: [material_vec4s]Vec = mat.pack();
        @memcpy(g.B.materials[0..material_vec4s], &packed_mat);
        @memset(&g.B.stats, 0);

        const params: Params = .{
            .cam_origin_x = ray_cam.origin[0],
            .cam_origin_y = ray_cam.origin[1],
            .cam_origin_z = ray_cam.origin[2],
            .viewport_top_left_x = viewport_top_left[0],
            .viewport_top_left_y = viewport_top_left[1],
            .viewport_top_left_z = viewport_top_left[2],
            .pixel_step_right_x = ray_cam.pdu[0],
            .pixel_step_right_y = ray_cam.pdu[1],
            .pixel_step_right_z = ray_cam.pdu[2],
            .pixel_step_down_x = step_down[0],
            .pixel_step_down_y = step_down[1],
            .pixel_step_down_z = step_down[2],
            .width = w,
            .height = h,
            .tile_width = w,
            .tile_height = h,
            .sample_count = 1,
            .samples_per_frame = 8,
            .max_bounces = 12,
            .node_count = _u32(qbvh.nodes.len),
            .light_kind = light_furnace,
            .enable_shadows = 0,
            .integrator_mode = integrator_path_trace,
            .firefly_clamp = 0.0,
            .clear_accum = 1,
        };

        runWavefrontTileCpu(.qbvh8, params, false);

        // Center pixel hits the sphere head-on; an energy-conserving BSDF inside a
        // uniform (1, 1, 1) furnace must neither create nor destroy energy (avg == 1.0).
        const center_accum: Vec = g.B.accum[(h / 2) * w + (w / 2)];
        try expectEqual(@as(f32, 8.0), center_accum[3]);
        const avg_r: f32 = center_accum[0] / center_accum[3];
        const avg_g: f32 = center_accum[1] / center_accum[3];
        const avg_b: f32 = center_accum[2] / center_accum[3];
        try expectApproxEqAbs(@as(f32, 1.0), avg_r, 0.02);
        try expectApproxEqAbs(@as(f32, 1.0), avg_g, 0.02);
        try expectApproxEqAbs(@as(f32, 1.0), avg_b, 0.02);
        try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
        try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    }
    _ = total_pixels;
}

/// Makes the picture one of `size` by `size` pixels from `position` towards `target`.
fn aim(
    out_params: *Params,
    position: Vec,
    target: Vec,
    fovy_deg: f32,
    size: u32,
) void {
    const camera: Camera3D = .{ .position = position, .target = target, .fovy_deg = fovy_deg };
    const rays: RayCamera = camera.rayBasis(_f32(size), _f32(size));
    const top_left: Vec = rays.px00 + rays.pdv * splat(_f32(size - 1));
    out_params.cam_origin_x = rays.origin[0];
    out_params.cam_origin_y = rays.origin[1];
    out_params.cam_origin_z = rays.origin[2];
    out_params.viewport_top_left_x = top_left[0];
    out_params.viewport_top_left_y = top_left[1];
    out_params.viewport_top_left_z = top_left[2];
    out_params.pixel_step_right_x = rays.pdu[0];
    out_params.pixel_step_right_y = rays.pdu[1];
    out_params.pixel_step_right_z = rays.pdu[2];
    out_params.pixel_step_down_x = -rays.pdv[0];
    out_params.pixel_step_down_y = -rays.pdv[1];
    out_params.pixel_step_down_z = -rays.pdv[2];
    out_params.width = size;
    out_params.height = size;
    out_params.tile_width = size;
    out_params.tile_height = size;
}

/// A picture of 12 by 12 pixels from `position` towards `target`, with a light of 1 all around: a path that gets out
/// brings that 1 back, less what the surfaces on its way have kept.
fn furnaceView(position: Vec, target: Vec, node_count: usize) Params {
    var view: Params = .{
        .sample_count = 1,
        .samples_per_frame = 16,
        .node_count = _u32(node_count),
        .light_kind = light_furnace,
        .enable_shadows = 0,
        .integrator_mode = integrator_path_trace,
        .firefly_clamp = 0.0,
        .clear_accum = 1,
    };
    aim(&view, position, target, 45.0, 12);
    return view;
}

test "rt_kernels: the glass a path looks through costs it no bounce, and no other path goes on longer for it" {
    const gpa: Allocator = testing_allocator;
    var ball: ArrayList(bvh.Triangle) = .empty;
    defer ball.deinit(gpa);
    try bvh.appendUvSphere(gpa, &ball, vec(0.0, 0.0, 0.0), 0.75, 24, 14, 0);
    var tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, ball.items, .{});
    defer tree.deinit(gpa);
    tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);

    // The ball keeps none of the light: a path brings back 1 once it is out again, and nothing if it ends before.
    const Case = struct { kind: u32, max_bounces: u32, glass_passes: u32, low: f32, high: f32 };
    const cases = [_]Case{
        // One bounce is enough behind glass: in, out, and on to the light are passes of their own.
        .{ .kind = material_dielectric, .max_bounces = 1, .glass_passes = 12, .low = 0.95, .high = 1.05 },
        // Without them only what the glass throws back brings anything.
        .{ .kind = material_dielectric, .max_bounces = 2, .glass_passes = 0, .low = 0.0, .high = 0.35 },
        // The passes are not for a matte ball: its one bounce ends the path.
        .{ .kind = material_diffuse, .max_bounces = 1, .glass_passes = 12, .low = 0.0, .high = 0.0 },
        .{ .kind = material_diffuse, .max_bounces = 2, .glass_passes = 0, .low = 0.95, .high = 1.05 },
    };
    for (cases, 0..) |case, case_index| {
        const paint: Material = .{ .albedo = vec(1.0, 1.0, 1.0), .kind = case.kind, .ior = 1.5 };
        const packed_paint: [material_vec4s]Vec = paint.pack();
        @memcpy(g.B.materials[0..material_vec4s], &packed_paint);
        var view: Params = furnaceView(vec(0.0, 0.0, 2.2), vec(0.0, 0.0, 0.0), tree.nodes.len);
        view.max_bounces = case.max_bounces;
        view.glass_passes = case.glass_passes;
        runWavefrontTileCpu(.qbvh8, view, false);

        // The four pixels in the middle, which the ball fills.
        const w: u32 = view.width;
        var light: f32 = 0.0;
        for ([_]u32{ 5 * w + 5, 5 * w + 6, 6 * w + 5, 6 * w + 6 }) |index| {
            light += 0.25 * g.B.accum[index][1] / g.B.accum[index][3];
        }
        errdefer std.log.err("case {d}: a light of {d}", .{ case_index, light });
        try expect(light >= case.low and light <= case.high);
    }

    // A glass ball within a matte one, seen from within: no path finds a way out. There are passes left for all, but
    // only the paths that begin at the glass go on for more than three hits. One that comes to it by way of the wall
    // does not.
    var balls: ArrayList(bvh.Triangle) = .empty;
    defer balls.deinit(gpa);
    try bvh.appendUvSphere(gpa, &balls, vec(0.0, 0.0, 0.0), 0.75, 24, 14, 0);
    try bvh.appendUvSphere(gpa, &balls, vec(0.0, 0.0, -0.3), 0.25, 24, 14, 1);
    var both: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, balls.items, .{});
    defer both.deinit(gpa);
    both.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    for ([_]u32{ material_diffuse, material_dielectric }, 0..) |kind, index| {
        const paint: Material = .{ .albedo = vec(1.0, 1.0, 1.0), .kind = kind, .ior = 1.5 };
        const packed_paint: [material_vec4s]Vec = paint.pack();
        @memcpy(g.B.materials[index * material_vec4s ..][0..material_vec4s], &packed_paint);
    }
    var inside: Params = furnaceView(vec(0.0, 0.0, 0.6), vec(0.0, 0.0, 0.0), both.nodes.len);
    inside.samples_per_frame = 1;
    inside.max_bounces = 3;
    inside.glass_passes = 5;
    runWavefrontTileCpu(.qbvh8, inside, false);

    const path_count: u32 = inside.width * inside.height;
    var glass_first_count: u32 = 0;
    for (0..path_count) |path| {
        const flags: u32 = g.B.display[inside.wf_u32_base + path * rk.wf_u32_stride + rk.wf_u32_flags];
        const hits: u32 = (flags >> rk.wf_bounce_shift) & rk.wf_bounce_mask;
        const first_kind: u32 = g.B.display[inside.gbuf_base + path * rk.gbuf_u32_stride + 2] >> 24;
        if (first_kind == material_dielectric) {
            glass_first_count += 1;
            try expect(hits > 3);
        } else {
            try expect(hits == 3);
            try expect((flags & rk.wf_flag_alive) == 0);
        }
    }
    // The view shows enough of both.
    try expect(glass_first_count > path_count / 5 and glass_first_count < path_count * 4 / 5);
}

test "rt_kernels: a polished ball that keeps none of the light is as bright as the light around it, to its rim" {
    const gpa: Allocator = testing_allocator;
    var ball: ArrayList(bvh.Triangle) = .empty;
    defer ball.deinit(gpa);
    try bvh.appendUvSphere(gpa, &ball, vec(0.0, 0.0, 0.0), 0.75, 24, 14, 0);
    var tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, ball.items, .{});
    defer tree.deinit(gpa);
    tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);

    // The chrome of the Cornell box, but white: its smooth normals lean up to ten degrees away from its triangles.
    const polished: Material = .{ .albedo = vec(1.0, 1.0, 1.0), .kind = material_metal, .roughness = 0.03 };
    const packed_paint: [material_vec4s]Vec = polished.pack();
    @memcpy(g.B.materials[0..material_vec4s], &packed_paint);
    var view: Params = furnaceView(vec(0.0, 0.0, 2.2), vec(0.0, 0.0, 0.0), tree.nodes.len);
    view.max_bounces = 2;
    runWavefrontTileCpu(.qbvh8, view, false);

    // One sample of a pixel's 16 that brings nothing back would leave it at 0.94.
    var darkest: f32 = 1.0;
    for (g.B.accum[0 .. view.width * view.height]) |samples| {
        darkest = @min(darkest, samples[1] / samples[3]);
    }
    errdefer std.log.err("the darkest pixel has a light of {d}", .{darkest});
    try expect(darkest > 0.98);
}

test "rt_kernels: wavefront path tracer BVH2 == QBVH8 parity on Cornell Showcase (GI, metal, glass)" {
    const gpa: Allocator = testing_allocator;
    const tris: []bvh.Triangle = try bvh.buildCornellShowcaseMesh(gpa);
    defer gpa.free(tris);
    var bvh2_tree: bvh.Bvh2 = try bvh.buildBvh2(gpa, tris, .{});
    defer bvh2_tree.deinit(gpa);
    var qbvh_tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, tris, .{});
    defer qbvh_tree.deinit(gpa);

    const showcase_mats = [_]Material{
        .{ .albedo = vec(0.78, 0.77, 0.74) }, // 0: white matte
        .{ .albedo = vec(0.72, 0.14, 0.12) }, // 1: red wall
        .{ .albedo = vec(0.14, 0.62, 0.18) }, // 2: green wall
        .{ .kind = material_emissive, .emission = vec(14.0, 12.6, 10.4) }, // 3: area light
        .{ .albedo = vec(0.82, 0.80, 0.76) }, // 4: tall matte block
        .{ .albedo = vec(0.76, 0.78, 0.82), .kind = material_metal, .roughness = 0.4 }, // 5: short block
        .{ .albedo = vec(0.98, 0.99, 1.00), .kind = material_dielectric, .ior = 1.5, .roughness = 0.0 },
        .{ .albedo = vec(0.92, 0.94, 0.96), .kind = material_metal, .roughness = 0.03 },
    };
    for (showcase_mats, 0..) |mat, mat_idx| {
        const packed_mat: [material_vec4s]Vec = mat.pack();
        const base: usize = mat_idx * material_vec4s;
        @memcpy(g.B.materials[base .. base + material_vec4s], &packed_mat);
    }

    const w: u32 = 16;
    const h: u32 = 16;
    const total_pixels: u32 = w * h;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 1.0, 3.55),
        .target = vec(0.0, 1.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    const base_params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .max_bounces = 6,
        .samples_per_frame = 2,
        .light_kind = light_indoor_point,
        .enable_shadows = 1,
        .integrator_mode = integrator_path_trace,
        .robust_mode = 1,
    };

    // Pass 1 (`clear_accum = 1`, 2 spp) + Pass 2 (`clear_accum = 0`, 2 spp) = 4 spp on BVH2.
    bvh2_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    @memset(&g.B.stats, 0);
    var p2_pass1: Params = base_params;
    p2_pass1.node_count = _u32(bvh2_tree.nodes.len);
    p2_pass1.sample_count = 1;
    p2_pass1.clear_accum = 1;
    var p2_pass2: Params = p2_pass1;
    p2_pass2.sample_count = 3;
    p2_pass2.clear_accum = 0;

    runWavefrontTileCpu(.bvh2, p2_pass1, false);
    runWavefrontTileCpu(.bvh2, p2_pass2, true);
    const bvh2_peak_nodes: u32 = g.B.stats[stat_max_node_steps];
    var bvh2_pixels: [total_pixels]u32 = undefined;
    @memcpy(&bvh2_pixels, g.B.display[0..total_pixels]);

    // Exact same 2 passes on QBVH8 -> must produce bit-identical pixels and w == 4.0!
    qbvh_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    @memset(&g.B.stats, 0);
    var p8_pass1: Params = base_params;
    p8_pass1.node_count = _u32(qbvh_tree.nodes.len);
    p8_pass1.sample_count = 1;
    p8_pass1.clear_accum = 1;
    var p8_pass2: Params = p8_pass1;
    p8_pass2.sample_count = 3;
    p8_pass2.clear_accum = 0;

    runWavefrontTileCpu(.qbvh8, p8_pass1, false);
    runWavefrontTileCpu(.qbvh8, p8_pass2, true);

    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    try expect(g.B.stats[stat_shadow_rays] > total_pixels);
    // QBVH8 worst-case single-ray node steps (`atomicMax`) must stay well below BVH2's peak.
    try expect(bvh2_peak_nodes > 0);
    try expect(g.B.stats[stat_max_node_steps] > 0);
    try expect(g.B.stats[stat_max_node_steps] < bvh2_peak_nodes);

    for (0..total_pixels) |i| {
        try expectEqual(@as(f32, 4.0), g.B.accum[i][3]);
        try expectEqual(bvh2_pixels[i], g.B.display[i]);
    }

    // The lamp's material may have any number: with the red wall's in its place, the picture is still the same.
    const other_number: u32 = showcase_mats.len;
    const lamp: [material_vec4s]Vec = showcase_mats[3].pack();
    const wall: [material_vec4s]Vec = showcase_mats[1].pack();
    @memcpy(g.B.materials[other_number * material_vec4s ..][0..material_vec4s], &lamp);
    @memcpy(g.B.materials[3 * material_vec4s ..][0..material_vec4s], &wall);
    for (qbvh_tree.prims) |*triangle| {
        if (triangle.material_id == 3) {
            triangle.material_id = other_number;
        }
    }
    qbvh_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    p8_pass1.lamp_material = other_number;
    p8_pass2.lamp_material = other_number;
    runWavefrontTileCpu(.qbvh8, p8_pass1, false);
    runWavefrontTileCpu(.qbvh8, p8_pass2, true);
    try expectEqualSlices(u32, &bvh2_pixels, g.B.display[0..total_pixels]);
}

test "rt_kernels: computeBoundsAtomic matches CPU Bounds3 bit-for-bit via atomicMin/atomicMax" {
    const gpa: Allocator = testing_allocator;
    const tris: []bvh.Triangle = try bvh.buildCornellShowcaseMesh(gpa);
    defer gpa.free(tris);
    var tree: bvh.Bvh2 = try bvh.buildBvh2(gpa, tris, .{});
    defer tree.deinit(gpa);

    tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    @memset(&g.B.stats, 0);
    g.B.stats[stat_bounds_min_x] = 0xFFFF_FFFF;
    g.B.stats[stat_bounds_min_y] = 0xFFFF_FFFF;
    g.B.stats[stat_bounds_min_z] = 0xFFFF_FFFF;
    g.B.stats[stat_bounds_max_x] = 0;
    g.B.stats[stat_bounds_max_y] = 0;
    g.B.stats[stat_bounds_max_z] = 0;

    g.P = .{ .prim_count = _u32(tree.prims.len) };
    var idx: u32 = 0;
    while (idx < tree.prims.len) : (idx += 1) {
        computeBoundsAtomic(idx);
    }

    const gpu_min_x: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_min_x]);
    const gpu_min_y: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_min_y]);
    const gpu_min_z: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_min_z]);
    const gpu_max_x: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_max_x]);
    const gpu_max_y: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_max_y]);
    const gpu_max_z: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_max_z]);

    try expectEqual(tree.root_bounds.lower[0], gpu_min_x);
    try expectEqual(tree.root_bounds.lower[1], gpu_min_y);
    try expectEqual(tree.root_bounds.lower[2], gpu_min_z);
    try expectEqual(tree.root_bounds.upper[0], gpu_max_x);
    try expectEqual(tree.root_bounds.upper[1], gpu_max_y);
    try expectEqual(tree.root_bounds.upper[2], gpu_max_z);
}

test "rt_kernels: refitBvh2Level (mesh) and refitBvh2LevelPushed (146-instance TLAS) match CPU refit" {
    const gpa: Allocator = testing_allocator;

    // 1. Single-level deformed mesh refit via portable `refitBvh2Level`.
    const tris: []bvh.Triangle = try bvh.buildCornellBoxMesh(gpa);
    defer gpa.free(tris);
    var mesh_tree: bvh.Bvh2 = try bvh.buildBvh2(gpa, tris, .{});
    defer mesh_tree.deinit(gpa);
    var mesh_sched: bvh.RefitSchedule = try bvh.buildRefitSchedule(gpa, mesh_tree.nodes);
    defer mesh_sched.deinit(gpa);

    mesh_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const mesh_table_off: u32 = _u32(mesh_tree.nodes.len) * bvh.bvh2_node_words;
    @memcpy(g.B.nodes[mesh_table_off .. mesh_table_off + mesh_sched.order.len], mesh_sched.order);

    const deformed: []bvh.Triangle = try gpa.dupe(bvh.Triangle, tris);
    defer gpa.free(deformed);
    for (deformed) |*tri| {
        tri.v0 = tri.v0 * splat(1.25) + vec(-0.3, 0.2, 0.15);
        tri.v1 = tri.v1 * splat(1.25) + vec(-0.3, 0.2, 0.15);
        tri.v2 = tri.v2 * splat(1.25) + vec(-0.3, 0.2, 0.15);
    }
    // Upload updated vertices into `g.B.prims` (preserving leaf prim ordering), leaving `g.B.nodes` stale!
    for (mesh_tree.prims, 0..) |tri, ti| {
        const src: bvh.Triangle = deformed[tri.prim_id];
        const base: usize = ti * bvh.tri_vertex_words;
        g.B.prims[base + 0] = @bitCast(src.v0[0]);
        g.B.prims[base + 1] = @bitCast(src.v0[1]);
        g.B.prims[base + 2] = @bitCast(src.v0[2]);
        g.B.prims[base + 3] = @bitCast(src.v1[0]);
        g.B.prims[base + 4] = @bitCast(src.v1[1]);
        g.B.prims[base + 5] = @bitCast(src.v1[2]);
        g.B.prims[base + 6] = @bitCast(src.v2[0]);
        g.B.prims[base + 7] = @bitCast(src.v2[1]);
        g.B.prims[base + 8] = @bitCast(src.v2[2]);
    }

    @memset(&g.B.stats, 0);
    var lvl: u32 = 0;
    while (lvl < mesh_sched.level_count) : (lvl += 1) {
        const count: u32 = mesh_sched.level_counts[lvl];
        g.P = .{
            .tlas_enabled = 0,
            .refit_table_offset = mesh_table_off,
            .refit_level_start = mesh_sched.level_starts[lvl],
            .refit_level_count = count,
        };
        var tid: u32 = 0;
        while (tid < count) : (tid += 1) {
            refitBvh2Level(tid);
        }
    }
    try expectEqual(_u32(mesh_tree.nodes.len), g.B.stats[stat_refit_nodes]);

    bvh.refitBvh2(&mesh_tree, deformed);
    for (mesh_tree.nodes, 0..) |ref_node, ni| {
        const gpu_node: bvh.Bvh2Node = loadBvh2Node(_u32(ni));
        try expectEqual(ref_node.lower_x, gpu_node.lower_x);
        try expectEqual(ref_node.lower_y, gpu_node.lower_y);
        try expectEqual(ref_node.lower_z, gpu_node.lower_z);
        try expectEqual(ref_node.upper_x, gpu_node.upper_x);
        try expectEqual(ref_node.upper_y, gpu_node.upper_y);
        try expectEqual(ref_node.upper_z, gpu_node.upper_z);
    }

    // 2. Two-level 146-instance animated garden TLAS refit via native `refitBvh2LevelPushed`.
    const plinth: []bvh.Triangle = try bvh.buildGroundPlatformMesh(gpa, 14.0, 0);
    defer gpa.free(plinth);
    const torus: []bvh.Triangle = try bvh.buildTorusMesh(gpa, 0.72, 0.24, 16, 10, 1);
    defer gpa.free(torus);
    const crystal: []bvh.Triangle = try bvh.buildCrystalSpireMesh(gpa, 2);
    defer gpa.free(crystal);

    var blases: [3]bvh.Bvh2 = .{
        try bvh.buildBvh2(gpa, plinth, .{}),
        try bvh.buildBvh2(gpa, torus, .{}),
        try bvh.buildBvh2(gpa, crystal, .{}),
    };
    defer for (&blases) |*bl| bl.deinit(gpa);

    const instances: []bvh.Instance = try bvh.buildInstancedGardenInstances(gpa, 0.0);
    defer gpa.free(instances);
    var tlas: bvh.TlasBvh2 = try bvh.buildTlasBvh2(gpa, &blases, instances, .{});
    defer tlas.deinit(gpa);
    var tlas_sched: bvh.RefitSchedule = try bvh.buildRefitSchedule(gpa, tlas.nodes);
    defer tlas_sched.deinit(gpa);

    var blas_roots: [3]u32 = undefined;
    bvh.packTwoLevelBvh2Gpu(
        &tlas,
        &blases,
        &g.B.nodes,
        &g.B.prims,
        &g.B.prim_meta,
        &g.B.instances,
        &blas_roots,
    );
    const layout: bvh.TwoLevelGpuLayout = bvh.measureTwoLevelBvh2Layout(&tlas, &blases);
    const tlas_table_off: u32 = _u32(layout.total_nodes) * bvh.bvh2_node_words;
    @memcpy(g.B.nodes[tlas_table_off .. tlas_table_off + tlas_sched.order.len], tlas_sched.order);

    // Advance animation phase -> upload ONLY updated `GpuInstance` transforms, leaving TLAS nodes stale!
    bvh.updateInstancedGardenTransforms(instances, 0.85);
    for (tlas.ordered_instances, 0..) |_, k_idx| {
        const updated: bvh.Instance = instances[tlas.src_indices[k_idx]];
        const gpu_inst: bvh.GpuInstance = .{
            .world_to_obj = updated.world_to_obj,
            .blas_root_node = blas_roots[updated.blas_index],
            .material_override = updated.material_override,
            .instance_id = updated.instance_id,
            .mask = updated.mask,
            .det_sign = updated.det_sign,
        };
        const packed_inst: [bvh.instance_vec4s]Vec = gpu_inst.pack();
        const dst: usize = k_idx * bvh.instance_vec4s;
        @memcpy(g.B.instances[dst .. dst + bvh.instance_vec4s], &packed_inst);
    }

    @memset(&g.B.stats, 0);
    lvl = 0;
    while (lvl < tlas_sched.level_count) : (lvl += 1) {
        const count: u32 = tlas_sched.level_counts[lvl];
        g.pushed_values = .{
            .refit_table_offset = tlas_table_off,
            .refit_level_start = tlas_sched.level_starts[lvl],
            .refit_level_count = count,
            .tlas_enabled = 1,
        };
        var tid: u32 = 0;
        while (tid < count) : (tid += 1) {
            refitBvh2LevelPushed(tid);
        }
    }
    try expectEqual(_u32(tlas.nodes.len), g.B.stats[stat_refit_nodes]);

    // Compare against CPU `refitTlasBvh2`: every TLAS node AABB matches tightly (within float-inverse eps).
    bvh.refitTlasBvh2(&tlas, &blases, instances);
    for (tlas.nodes, 0..) |ref_node, ni| {
        const gpu_node: bvh.Bvh2Node = loadBvh2Node(_u32(ni));
        try expectApproxEqAbs(ref_node.lower_x, gpu_node.lower_x, 1.0e-4);
        try expectApproxEqAbs(ref_node.lower_y, gpu_node.lower_y, 1.0e-4);
        try expectApproxEqAbs(ref_node.lower_z, gpu_node.lower_z, 1.0e-4);
        try expectApproxEqAbs(ref_node.upper_x, gpu_node.upper_x, 1.0e-4);
        try expectApproxEqAbs(ref_node.upper_y, gpu_node.upper_y, 1.0e-4);
        try expectApproxEqAbs(ref_node.upper_z, gpu_node.upper_z, 1.0e-4);
    }
}

test "rt_kernels: refitQbvh8Level (deformed mesh) and refitQbvh8LevelPushed (146-instance TLAS) match oracle" {
    const gpa: Allocator = testing_allocator;

    // 1. Single-level deformed mesh GPU QBVH8 refit (`refitQbvh8Level`, zero node upload).
    const tris: []bvh.Triangle = try bvh.buildCornellBoxMesh(gpa);
    defer gpa.free(tris);
    var mesh_tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, tris, .{});
    defer mesh_tree.deinit(gpa);
    var mesh_sched: bvh.RefitSchedule = try bvh.buildQbvh8RefitSchedule(gpa, mesh_tree.nodes);
    defer mesh_sched.deinit(gpa);

    mesh_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const mesh_table_off: u32 = _u32(mesh_tree.nodes.len) * bvh.qbvh8_node_words;
    @memcpy(g.B.nodes[mesh_table_off .. mesh_table_off + mesh_sched.order.len], mesh_sched.order);

    const deformed: []bvh.Triangle = try gpa.dupe(bvh.Triangle, tris);
    defer gpa.free(deformed);
    for (deformed) |*tri| {
        tri.v0 = tri.v0 * splat(1.22) + vec(-0.28, 0.18, 0.14);
        tri.v1 = tri.v1 * splat(1.22) + vec(-0.28, 0.18, 0.14);
        tri.v2 = tri.v2 * splat(1.22) + vec(-0.28, 0.18, 0.14);
    }
    mesh_tree.packUpdatedPrimVerts(deformed, &g.B.prims);

    @memset(&g.B.stats, 0);
    var lvl: u32 = 0;
    while (lvl < mesh_sched.level_count) : (lvl += 1) {
        const count: u32 = mesh_sched.level_counts[lvl];
        g.P = .{
            .tlas_enabled = 0,
            .refit_table_offset = mesh_table_off,
            .refit_level_start = mesh_sched.level_starts[lvl],
            .refit_level_count = count,
        };
        var tid: u32 = 0;
        while (tid < count) : (tid += 1) {
            refitQbvh8Level(tid);
        }
    }
    try expectEqual(_u32(mesh_tree.nodes.len), g.B.stats[stat_refit_nodes]);

    // Verify strict containment on root and brute-force ray oracle match across a 12x12 camera grid.
    const root_box: bvh.Bounds3 = qbvh8NodeWorldBounds(loadQbvh8Node(0));
    for (deformed) |tri| {
        for ([_]Vec{ tri.v0, tri.v1, tri.v2 }) |v| {
            try expect(root_box.lower[0] <= v[0] + 1.0e-5 and root_box.upper[0] >= v[0] - 1.0e-5);
            try expect(root_box.lower[1] <= v[1] + 1.0e-5 and root_box.upper[1] >= v[1] - 1.0e-5);
            try expect(root_box.lower[2] <= v[2] + 1.0e-5 and root_box.upper[2] >= v[2] - 1.0e-5);
        }
    }

    const cam3d: Camera3D = .{
        .position = vec(0.0, 1.1, 4.0),
        .target = vec(-0.2, 1.1, 0.0),
        .fovy_deg = 45.0,
    };
    const w: u32 = 12;
    const h: u32 = 12;
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;
    const cam_params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = top_left[0],
        .viewport_top_left_y = top_left[1],
        .viewport_top_left_z = top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
    };
    var py: u32 = 0;
    while (py < h) : (py += 1) {
        var px: u32 = 0;
        while (px < w) : (px += 1) {
            const ray: bvh.TraceRay = .{
                .origin = ray_cam.origin,
                .dir = pixelRayDirection(cam_params, px, py),
                .t_near = 1.0e-4,
                .t_far = 1.0e5,
            };
            const hit8: GpuHit = traceQbvh8Gpu(
                .closest,
                .robust_pluecker,
                .none,
                0,
                _u32(mesh_tree.nodes.len),
                false,
                0xFF,
                ray,
            );
            const ref_hit: ?bvh.Hit = bvh.traceBruteForce(.closest, .robust_pluecker, .none, deformed, ray);
            try expectEqual(ref_hit != null, hit8.hit);
            if (ref_hit) |ref| {
                try expectApproxEqAbs(ref.t, hit8.t, 1.0e-4);
            }
        }
    }

    // 2. Two-level 146-instance Garden TLAS GPU QBVH8 refit via native `refitQbvh8LevelPushed`.
    const plinth: []bvh.Triangle = try bvh.buildGroundPlatformMesh(gpa, 14.0, 0);
    defer gpa.free(plinth);
    const torus: []bvh.Triangle = try bvh.buildTorusMesh(gpa, 0.72, 0.24, 16, 10, 1);
    defer gpa.free(torus);
    const crystal: []bvh.Triangle = try bvh.buildCrystalSpireMesh(gpa, 2);
    defer gpa.free(crystal);
    const meshes = [_][]const bvh.Triangle{ plinth, torus, crystal };

    var blases: [3]bvh.Qbvh8 = .{
        try bvh.buildQbvh8(gpa, plinth, .{}),
        try bvh.buildQbvh8(gpa, torus, .{}),
        try bvh.buildQbvh8(gpa, crystal, .{}),
    };
    defer for (&blases) |*bl| bl.deinit(gpa);

    const instances: []bvh.Instance = try bvh.buildInstancedGardenInstances(gpa, 0.0);
    defer gpa.free(instances);
    var tlas: bvh.TlasQbvh8 = try bvh.buildTlasQbvh8(gpa, &blases, instances, .{});
    defer tlas.deinit(gpa);
    var tlas_sched: bvh.RefitSchedule = try bvh.buildQbvh8RefitSchedule(gpa, tlas.nodes);
    defer tlas_sched.deinit(gpa);
    try expect(tlas_sched.level_count <= 4);

    var blas_roots: [3]u32 = undefined;
    bvh.packTwoLevelQbvh8Gpu(
        &tlas,
        &blases,
        &g.B.nodes,
        &g.B.prims,
        &g.B.prim_meta,
        &g.B.instances,
        &blas_roots,
    );
    const layout: bvh.TwoLevelGpuLayout = bvh.measureTwoLevelQbvh8Layout(&tlas, &blases);
    const tlas_table_off: u32 = _u32(layout.total_nodes) * bvh.qbvh8_node_words;
    @memcpy(g.B.nodes[tlas_table_off .. tlas_table_off + tlas_sched.order.len], tlas_sched.order);

    // Advance animation phase -> upload ONLY updated `GpuInstance` transforms (0 B TLAS nodes!).
    bvh.updateInstancedGardenTransforms(instances, 0.92);
    bvh.packTlasInstancesUpdateQbvh8Gpu(&tlas, instances, &blas_roots, &g.B.instances);

    @memset(&g.B.stats, 0);
    lvl = 0;
    while (lvl < tlas_sched.level_count) : (lvl += 1) {
        const count: u32 = tlas_sched.level_counts[lvl];
        g.pushed_values = .{
            .refit_table_offset = tlas_table_off,
            .refit_level_start = tlas_sched.level_starts[lvl],
            .refit_level_count = count,
            .tlas_enabled = 1,
        };
        var tid: u32 = 0;
        while (tid < count) : (tid += 1) {
            refitQbvh8LevelPushed(tid);
        }
    }
    try expectEqual(_u32(tlas.nodes.len), g.B.stats[stat_refit_nodes]);

    // Verify rays against GPU-refit QBVH8 TLAS match world-space brute-force oracle!
    const garden_cam: Camera3D = .{
        .position = vec(8.0, 5.2, 8.0),
        .target = vec(0.0, 1.1, 0.0),
        .fovy_deg = 45.0,
    };
    const gw: u32 = 14;
    const gh: u32 = 14;
    const gray_cam: RayCamera = garden_cam.rayBasis(_f32(gw), _f32(gh));
    const g_top_left: Vec = gray_cam.px00 + gray_cam.pdv * splat(_f32(gh - 1));
    const g_step_down: Vec = -gray_cam.pdv;
    const g_params: Params = .{
        .cam_origin_x = gray_cam.origin[0],
        .cam_origin_y = gray_cam.origin[1],
        .cam_origin_z = gray_cam.origin[2],
        .viewport_top_left_x = g_top_left[0],
        .viewport_top_left_y = g_top_left[1],
        .viewport_top_left_z = g_top_left[2],
        .pixel_step_right_x = gray_cam.pdu[0],
        .pixel_step_right_y = gray_cam.pdu[1],
        .pixel_step_right_z = gray_cam.pdu[2],
        .pixel_step_down_x = g_step_down[0],
        .pixel_step_down_y = g_step_down[1],
        .pixel_step_down_z = g_step_down[2],
        .width = gw,
        .height = gh,
    };
    var garden_hits: u32 = 0;
    py = 0;
    while (py < gh) : (py += 1) {
        var px: u32 = 0;
        while (px < gw) : (px += 1) {
            const ray: bvh.TraceRay = .{
                .origin = gray_cam.origin,
                .dir = pixelRayDirection(g_params, px, py),
                .t_near = 1.0e-4,
                .t_far = 1.0e5,
            };
            const hit8: GpuHit = traceQbvh8Gpu(
                .closest,
                .robust_pluecker,
                .none,
                0,
                _u32(layout.total_nodes),
                true,
                0xFF,
                ray,
            );
            const ref_hit: ?bvh.Hit = bvh.traceInstancedBruteForce(
                .closest,
                .robust_pluecker,
                .none,
                &meshes,
                instances,
                ray,
                0xFF,
            );
            try expectEqual(ref_hit != null, hit8.hit);
            if (ref_hit) |ref| {
                garden_hits += 1;
                try expectApproxEqAbs(ref.t, hit8.t, 1.0e-3);
            }
        }
    }
    try expect(garden_hits > 60);
}

test "rt_kernels: smooth octahedral vertex normals vary continuously across UV sphere" {
    const gpa: Allocator = testing_allocator;
    var sphere_tris: ArrayList(bvh.Triangle) = .empty;
    defer sphere_tris.deinit(gpa);
    const center: Vec = vec(0.0, 0.0, 0.0);
    // Coarse 12x8 sphere makes flat vs smooth normal differences large and unmistakable.
    try bvh.appendUvSphere(gpa, &sphere_tris, center, 1.0, 12, 8, 0);

    var qbvh: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, sphere_tris.items, .{});
    defer qbvh.deinit(gpa);
    qbvh.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);

    // Shoot two closely spaced rays hitting two distinct points on the front face of the sphere.
    const ray_a: bvh.TraceRay = .{
        .origin = vec(-0.08, 0.06, 3.0),
        .dir = vec(0.0, 0.0, -1.0),
        .t_near = 1.0e-4,
        .t_far = 10.0,
    };
    const ray_b: bvh.TraceRay = .{
        .origin = vec(0.08, 0.06, 3.0),
        .dir = vec(0.0, 0.0, -1.0),
        .t_near = 1.0e-4,
        .t_far = 10.0,
    };
    const hit_a: GpuHit = traceQbvh8Gpu(.closest, .robust_pluecker, .none, 0, _u32(qbvh.nodes.len), false, 0xFF, ray_a);
    const hit_b: GpuHit = traceQbvh8Gpu(.closest, .robust_pluecker, .none, 0, _u32(qbvh.nodes.len), false, 0xFF, ray_b);
    try expect(hit_a.hit and hit_b.hit);

    g.P = .{ .use_smooth_normals = 1 };
    const smooth_a: HitNormals = resolveHitNormals(hit_a, ray_a.dir);
    const smooth_b: HitNormals = resolveHitNormals(hit_b, ray_b.dir);
    const pos_a: Vec = ray_a.origin + ray_a.dir * splat(hit_a.t);
    const pos_b: Vec = ray_b.origin + ray_b.dir * splat(hit_b.t);
    const exact_a: Vec = normalize3(pos_a - center);
    const exact_b: Vec = normalize3(pos_b - center);
    try expect(dot3(smooth_a.shade_n, exact_a) > 0.995);
    try expect(dot3(smooth_b.shade_n, exact_b) > 0.995);
    try expect(smooth_a.shade_n[0] < -0.05 and smooth_b.shade_n[0] > 0.05);

    // With smooth normals disabled, shading normal falls back to flat geometric normal.
    g.P = .{ .use_smooth_normals = 0 };
    const flat_a: HitNormals = resolveHitNormals(hit_a, ray_a.dir);
    try expect(dot3(flat_a.shade_n, flat_a.geom_ff) > 0.99999);
}

test "rt_kernels: SVGF A-Trous denoiser reduces noise while preserving sharp shadow and albedo edges" {
    const w: u32 = 16;
    const h: u32 = 16;
    const total: u32 = w * h;

    // Synthesize a sharp vertical lighting step at x = 8 with checkerboard +/- 0.09 noise on a diffuse plane.
    g.P = .{
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .exposure = 1.0,
        .debug_view = debug_shaded,
        .enable_denoise = 0,
    };
    var y: u32 = 0;
    while (y < h) : (y += 1) {
        var x: u32 = 0;
        while (x < w) : (x += 1) {
            const base: f32 = if (x < 8) 0.25 else 0.95;
            const noise: f32 = if (((x + y) & 1) == 0) 0.09 else -0.09;
            const val: f32 = base + noise;
            const px_idx: u32 = y * w + x;
            g.B.accum[px_idx] = vec4(val, val, val, 1.0);
            writePrimaryGbuffer(px_idx, 1, vec(0.0, 0.0, 1.0), 3.0, vec(0.8, 0.8, 0.8), material_diffuse);
        }
    }

    var raw_pixels: [total]u32 = undefined;
    runDenoiseAndTonemapCpu(g.P);
    @memcpy(&raw_pixels, g.B.display[0..total]);

    var den_params: Params = g.P;
    den_params.enable_denoise = 1;
    runDenoiseAndTonemapCpu(den_params);

    // Interior left-half ripple (x in 2..6, y in 2..14): SVGF denoised ripple must drop >4x.
    var raw_diff_sum: f32 = 0.0;
    var den_diff_sum: f32 = 0.0;
    var iy: u32 = 2;
    while (iy < 14) : (iy += 1) {
        var ix: u32 = 2;
        while (ix < 5) : (ix += 1) {
            const r0: f32 = _f32(raw_pixels[iy * w + ix] & 0xFF);
            const r1: f32 = _f32(raw_pixels[iy * w + ix + 1] & 0xFF);
            raw_diff_sum += @abs(r1 - r0);
            const d0: f32 = _f32(g.B.display[iy * w + ix] & 0xFF);
            const d1: f32 = _f32(g.B.display[iy * w + ix + 1] & 0xFF);
            den_diff_sum += @abs(d1 - d0);
        }
    }
    try expect(raw_diff_sum > 100.0);
    try expect(den_diff_sum < raw_diff_sum * 0.25);

    // Contrast right across x = 7 vs x = 8 at y = 8 (noiseless ACES+sRGB step is 81/255):
    // must retain >80% contrast (> 65/255) while slashing flat-region noise >4x.
    const left_edge_r: f32 = _f32(g.B.display[8 * w + 7] & 0xFF);
    const right_edge_r: f32 = _f32(g.B.display[8 * w + 8] & 0xFF);
    try expect((right_edge_r - left_edge_r) > 65.0);
}

/// The largest difference between two pictures in any channel of any pixel, of 255.
fn largestByteDifference(before: []const u32, after: []const u32) u32 {
    var largest: u32 = 0;
    for (before, after) |old, new| {
        for ([_]u5{ 0, 8, 16 }) |shift| {
            const old_byte: i32 = @intCast((old >> shift) & 0xFF);
            const new_byte: i32 = @intCast((new >> shift) & 0xFF);
            largest = @max(largest, @abs(old_byte - new_byte));
        }
    }
    return largest;
}

test "rt_kernels: where lamps are picked, a first picture has no dark dots, and a later one keeps its edges" {
    const w: u32 = 32;
    const h: u32 = 32;
    const total: u32 = w * h;
    var prng: Random.DefaultPrng = .init(0xD0F);
    const random: Random = prng.random();
    g.P = .{
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .exposure = 1.0,
        .debug_view = debug_shaded,
        .enable_denoise = 1,
    };

    // Above, a wall painted in stripes, and below a mirror that shows a gray wall. One sample in three is black, as in
    // the house of torches: it has asked a lamp that stands behind something. The others make up for it. There is a
    // spark on either.
    var right: [total]f32 = undefined;
    for (&right, 0..) |*light, index| {
        const x: u32 = _u32(index) % w;
        const y: u32 = _u32(index) / w;
        const is_wall: bool = y < h / 2;
        const paint: f32 = if (!is_wall) 0.9 else if (x % 8 < 4) 0.8 else 0.2;
        light.* = if (is_wall) 0.7 * paint else 0.4;
        const is_spark: bool = (x == 10 and y == 8) or (x == 20 and y == 24);
        const is_dark: bool = random.uintLessThan(u32, 3) == 0;
        const sample: f32 = if (is_spark) 90.0 else if (is_dark) 0.0 else 1.5 * light.*;
        g.B.accum[index] = vec4(sample, sample, sample, 1.0);
        const kind: u32 = if (is_wall) material_diffuse else material_metal;
        writePrimaryGbuffer(_u32(index), 1, vec(0.0, 0.0, 1.0), 3.0, splat(paint), kind);
    }
    for ([_]u32{ 0, 1 }) |light_count| {
        g.P.light_count = light_count;
        runDenoiseAndTonemapCpu(g.P);
        var dark_dots: u32 = 0;
        var most: f32 = 0.0;
        for (right, g.B.display[0..total]) |light, shown| {
            const right_byte: f32 = _f32(packRgba8(acesFilmic(splat(light))) & 0xFF);
            const share: f32 = _f32(shown & 0xFF) / right_byte;
            most = @max(most, share);
            if (share < 0.5) {
                dark_dots += 1;
            }
        }
        errdefer std.log.err("{d} lamps: {d} dark dots, brightest {d}", .{ light_count, dark_dots, most });
        if (light_count == 0) {
            try expect(dark_dots > 200);
        } else {
            try expect(dark_dots <= 3 and most < 1.25);
        }
    }

    // An even light on both comes out as it went in, at the borders too.
    g.P.light_count = 1;
    for (right, g.B.accum[0..total]) |light, *sample| {
        sample.* = vec4(light, light, light, 1.0);
    }
    runDenoiseAndTonemapCpu(g.P);
    for (right, g.B.display[0..total]) |light, shown| {
        const right_byte: u32 = packRgba8(acesFilmic(splat(light))) & 0xFF;
        try expectApproxEqAbs(_f32(right_byte), _f32(shown & 0xFF), 1.0);
    }

    // A shadow's edge after sixteen samples: it is as sharp as where no lamps are picked.
    for (g.B.accum[0..total], 0..) |*sum, index| {
        const light: f32 = if (index % w < w / 2) 0.25 else 0.95;
        sum.* = vec4(16.0 * light, 16.0 * light, 16.0 * light, 16.0);
    }
    var pictures: [2][total]u32 = undefined;
    for (&pictures, 0..) |*picture, light_count| {
        g.P.light_count = _u32(light_count);
        runDenoiseAndTonemapCpu(g.P);
        @memcpy(picture, g.B.display[0..total]);
    }
    try expect(largestByteDifference(&pictures[0], &pictures[1]) <= 2);
}

/// What a pixel's samples may meet on one side of an edge, in the tests of the edges.
const EdgeSide = struct {
    light: Vec,
    paint: Vec = vec(0.78, 0.77, 0.74),
    normal: Vec = vec(0.0, -1.0, 0.0),
    distance: f32 = 3.0,
    kind: u32 = material_diffuse,
    /// Whether a sample brings anything from nothing to twice the light, as a path does, or the same each time.
    is_noisy: bool = true,
};

test "rt_kernels: where two surfaces meet, the denoised picture keeps the colours in between" {
    const w: u32 = 24;
    const h: u32 = 24;
    const ceiling: EdgeSide = .{ .light = vec(0.234, 0.231, 0.222) };
    const red_wall: EdgeSide = .{
        .light = vec(0.36, 0.07, 0.06),
        .paint = vec(0.72, 0.14, 0.12),
        .normal = vec(1.0, 0.0, 0.0),
    };
    const lamp: EdgeSide = .{
        .light = vec(6.0, 6.0, 6.0),
        .paint = vec(1.0, 1.0, 1.0),
        .kind = material_emissive,
        .is_noisy = false,
    };
    const sky: EdgeSide = .{ .light = vec(0.015, 0.018, 0.024), .kind = rk.gbuf_sky_tag, .is_noisy = false };
    const nearer_shelf: EdgeSide = .{ .light = vec(0.05, 0.05, 0.05), .distance = 2.0 };
    var params: Params = .{ .width = w, .height = h, .tile_width = w, .tile_height = h, .enable_denoise = 1 };

    // Two sides that differ by their normals, by their kinds, or only by how far they are. Their edge crosses one row
    // of pixels in six columns, and in the other cases one column in six rows: flat enough that some pixels have the
    // other side only below them, or only to their right.
    const Pair = struct { near: EdgeSide, far: EdgeSide };
    const pairs = [_]Pair{
        .{ .near = ceiling, .far = red_wall },
        .{ .near = red_wall, .far = ceiling },
        .{ .near = lamp, .far = ceiling },
        .{ .near = sky, .far = ceiling },
        .{ .near = ceiling, .far = sky },
        .{ .near = ceiling, .far = nearer_shelf },
    };
    // How far the picture may be off, of 255. One sample of 42 more or less on the bright side is a lot in the dark.
    const Look = struct { samples: u32, allowed_miss: u32 };
    const looks = [_]Look{ .{ .samples = 42, .allowed_miss = 24 }, .{ .samples = 1000, .allowed_miss = 10 } };
    var random_numbers: Random.DefaultPrng = .init(7);
    const random: Random = random_numbers.random();
    for (0..2 * pairs.len * looks.len) |case| {
        const look: Look = looks[case / (2 * pairs.len)];
        const pair: Pair = pairs[case % pairs.len];
        const is_steep: bool = (case / pairs.len) % 2 == 1;
        errdefer std.log.err("two sides, case {d}, {d} samples", .{ case, look.samples });
        params.history_limit = 0;
        g.P = params;
        var wanted: [w * h]u32 = undefined;
        for (&wanted, 0..) |*wanted_pixel, index| {
            const along: f32 = _f32(if (is_steep) index / w else index % w);
            const across: f32 = _f32(if (is_steep) index % w else index / w);

            // The first sample goes through the middle and tells the G-buffer what is there, the others anywhere.
            var sum: Vec = splat(0.0);
            for (1..look.samples + 1) |sample| {
                const point: Vec = r2Sample(_u32(index), 0, _u32(sample), 11);
                const point_along: f32 = along + (if (sample == 1) 0.5 else point[0]);
                const point_across: f32 = across + (if (sample == 1) 0.5 else point[1]);
                const met: EdgeSide = if (point_across < 8.0 + point_along / 6.0) pair.near else pair.far;
                const brightness: f32 = if (met.is_noisy) 2.0 * random.float(f32) else 1.0;
                sum = sum + met.light * splat(brightness);
                if (sample == 1) {
                    const hit_flag: u32 = if (met.kind == rk.gbuf_sky_tag) 0 else 1;
                    writePrimaryGbuffer(_u32(index), hit_flag, met.normal, met.distance, met.paint, met.kind);
                } else {
                    rk.countFirstHit(_u32(index), met.normal, met.distance, met.kind);
                }
            }
            g.B.accum[index] = vec4(sum[0], sum[1], sum[2], _f32(look.samples));

            // Each side as it is shown, and as much of it as lies in the pixel, taken at 16 x 16 points.
            var share_near: f32 = 0.0;
            for (0..256) |point| {
                const point_along: f32 = along + (_f32(point % 16) + 0.5) / 16.0;
                const point_across: f32 = across + (_f32(point / 16) + 0.5) / 16.0;
                if (point_across < 8.0 + point_along / 6.0) {
                    share_near += 1.0 / 256.0;
                }
            }
            wanted_pixel.* = packRgba8(lerp(acesFilmic(pair.far.light), acesFilmic(pair.near.light), share_near));
        }

        runDenoiseAndTonemapCpu(params);
        const largest_miss: u32 = largestByteDifference(&wanted, g.B.display[0 .. w * h]);
        errdefer std.log.err("the largest miss is {d} of 255", .{largest_miss});
        try expect(largest_miss <= look.allowed_miss);
    }
}

test "rt_kernels: a pixel counts how many of its samples met another surface than its middle" {
    // A card in the light, turned in its plane: its four edges cross the pixels at as many slopes.
    const gpa: Allocator = testing_allocator;
    const corners = [_]Vec{
        vec(-0.55, -0.31, 0.0),
        vec(0.42, -0.58, 0.0),
        vec(0.61, 0.29, 0.0),
        vec(-0.37, 0.52, 0.0),
    };
    const card = [_]bvh.Triangle{
        .{ .v0 = corners[0], .v1 = corners[1], .v2 = corners[2], .prim_id = 0 },
        .{ .v0 = corners[0], .v1 = corners[2], .v2 = corners[3], .prim_id = 1 },
    };
    var tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, &card, .{});
    defer tree.deinit(gpa);
    tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const paint: Material = .{ .albedo = vec(0.5, 0.5, 0.5) };
    const packed_paint: [material_vec4s]Vec = paint.pack();
    @memcpy(g.B.materials[0..material_vec4s], &packed_paint);
    const position: Vec = vec(0.0, 0.0, 2.2);
    var view: Params = furnaceView(position, vec(0.0, 0.0, 0.0), tree.nodes.len);
    view.samples_per_frame = 64;
    view.max_bounces = 1;
    runWavefrontTileCpu(.qbvh8, view, false);

    const top_left: Vec = vec(view.viewport_top_left_x, view.viewport_top_left_y, view.viewport_top_left_z);
    const step_right: Vec = vec(view.pixel_step_right_x, view.pixel_step_right_y, view.pixel_step_right_z);
    const step_down: Vec = vec(view.pixel_step_down_x, view.pixel_step_down_y, view.pixel_step_down_z);
    var edge_pixels: u32 = 0;
    for (0..view.width * view.height) |index| {
        // How much of the pixel the card fills, at 32 x 32 points: where each ray crosses the card's plane, and whether
        // that place is to the left of all four edges.
        var points_on_card: u32 = 0;
        var is_card_at_middle: bool = false;
        for (0..32 * 32 + 1) |point| {
            const is_middle: bool = point == 32 * 32;
            const across: f32 = if (is_middle) 0.0 else (_f32(point % 32) + 0.5) / 32.0 - 0.5;
            const down: f32 = if (is_middle) 0.0 else (_f32(point / 32) + 0.5) / 32.0 - 0.5;
            const x: f32 = _f32(index % view.width) + across;
            const y: f32 = _f32(index / view.width) + down;
            const towards: Vec = top_left + step_right * splat(x) + step_down * splat(y) - position;
            const place: Vec = position + towards * splat(-position[2] / towards[2]);
            var is_on_card: bool = true;
            for (corners, 0..) |corner, number| {
                const edge: Vec = corners[(number + 1) % corners.len] - corner;
                const from_corner: Vec = place - corner;
                is_on_card = is_on_card and edge[0] * from_corner[1] - edge[1] * from_corner[0] > 0.0;
            }
            if (is_middle) {
                is_card_at_middle = is_on_card;
            } else if (is_on_card) {
                points_on_card += 1;
            }
        }
        const card_share: f32 = _f32(points_on_card) / (32.0 * 32.0);
        const other_share: f32 = if (is_card_at_middle) 1.0 - card_share else card_share;

        const counted: u32 = g.B.display[view.gbuf_base + _u32(index) * rk.gbuf_u32_stride + 3];
        errdefer std.log.err("pixel {d}: {d} of {d} counted, {d} wanted", .{
            index,
            counted & 0xFFFF,
            counted >> 16,
            other_share,
        });
        try expectEqual(@as(u32, 63), counted >> 16); // all but the first, which went through the middle
        try expectApproxEqAbs(other_share, _f32(counted & 0xFFFF) / 63.0, 0.06);
        edge_pixels += if (other_share > 0.1) 1 else 0;
    }
    try expect(edge_pixels > 12);

    // A count that is full stays as it is: one more would run over into the other half of its word.
    const first_count: u32 = view.gbuf_base + 3;
    g.B.display[first_count] = 0xFFFF_FFFF;
    rk.countFirstHit(0, vec(0.0, 0.0, 1.0), 2.0, material_metal);
    try expectEqual(@as(u32, 0xFFFF_FFFF), g.B.display[first_count]);

    // While something moves, each picture's rays go through the middles, and what was counted before is of no use.
    view.history_limit = 8;
    view.clear_accum = 0;
    view.sample_count = 65;
    view.samples_per_frame = 1;
    runWavefrontTileCpu(.qbvh8, view, false);
    for (0..view.width * view.height) |index| {
        try expectEqual(@as(u32, 0), g.B.display[view.gbuf_base + index * rk.gbuf_u32_stride + 3]);
    }
}

test "rt_kernels: while something moves, a pixel keeps older samples of the surface it saw, and of no other" {
    const Seen = struct { normal: Vec, distance: f32, kind: u32 };
    const wall: Seen = .{ .normal = vec(0.0, 0.0, 1.0), .distance = 3.0, .kind = material_diffuse };
    const sky: Seen = .{ .normal = vec(0.0, 1.0, 0.0), .distance = 1.0e5, .kind = rk.gbuf_sky_tag };
    const turned: Seen = .{ .normal = vec(0.5, 0.0, 0.8660254), .distance = 3.0, .kind = material_diffuse };
    const Case = struct { before: Seen, now: Seen, samples: f32 = 40.0, kept: f32 };
    const cases = [_]Case{
        .{ .before = wall, .now = wall, .kept = 12.0 }, // stands still: as many as are allowed
        .{ .before = wall, .now = wall, .samples = 5.0, .kept = 5.0 }, // or as many as there are
        .{ .before = sky, .now = sky, .kept = 12.0 },
        // The same thing 2 cm nearer, then turned by 30 degrees: a few.
        .{ .before = wall, .now = .{ .normal = wall.normal, .distance = 2.98, .kind = wall.kind }, .kept = 3.0 },
        .{ .before = wall, .now = turned, .kept = 3.0 },
        // Something else, farther or nearer by a lot, turned away, or of another kind: none.
        .{ .before = wall, .now = .{ .normal = wall.normal, .distance = 2.0, .kind = wall.kind }, .kept = 0.0 },
        .{ .before = wall, .now = .{ .normal = vec(1.0, 0.0, 0.0), .distance = 3.0, .kind = wall.kind }, .kept = 0.0 },
        .{ .before = wall, .now = .{ .normal = wall.normal, .distance = 3.0, .kind = material_metal }, .kept = 0.0 },
        .{ .before = wall, .now = sky, .kept = 0.0 },
        .{ .before = sky, .now = wall, .kept = 0.0 },
    };
    g.P = .{ .width = 16, .height = 16, .tile_width = 16, .tile_height = 16, .history_limit = 12 };
    for (cases, 0..) |case, pixel| {
        const index: u32 = _u32(pixel);
        const is_sky: bool = case.before.kind == rk.gbuf_sky_tag;
        writePrimaryGbuffer(
            index,
            if (is_sky) 0 else 1,
            case.before.normal,
            case.before.distance,
            vec(0.7, 0.7, 0.7),
            case.before.kind,
        );
        // The light of one sample is (0.5, 0.25, 0.125): what is kept must be so many of them.
        const one_sample: Vec = vec4(0.5, 0.25, 0.125, 1.0);
        g.B.accum[index] = one_sample * splat(case.samples);
        rk.keepHistory(index, case.now.normal, case.now.distance, case.now.kind);
        const left: [4]f32 = g.B.accum[index];
        const wanted: [4]f32 = one_sample * splat(case.kept);
        for (left, wanted) |channel, wanted_channel| {
            try expectApproxEqAbs(wanted_channel, channel, 1.0e-4);
        }
    }
}

test "rt_kernels: SVGF prefilter rejects isolated and paired fireflies while preserving emitter and mirror" {
    const w: u32 = 16;
    const h: u32 = 16;
    g.P = .{
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .exposure = 1.0,
        .debug_view = debug_shaded,
        .enable_denoise = 1,
    };

    // Uniform 0.35 avg HDR diffuse wall across the frame (sum = 5.6 over 16 spp).
    var y: u32 = 0;
    while (y < h) : (y += 1) {
        var x: u32 = 0;
        while (x < w) : (x += 1) {
            const idx: u32 = y * w + x;
            g.B.accum[idx] = vec4(5.6, 5.6, 5.6, 16.0);
            writePrimaryGbuffer(idx, 1, vec(0.0, 0.0, 1.0), 3.0, vec(0.78, 0.77, 0.74), material_diffuse);
        }
    }

    // 1. Inject an isolated white firefly at (4, 4) (16x brighter than surrounding diffuse wall).
    g.B.accum[4 * w + 4] = vec4(120.0, 120.0, 120.0, 16.0);
    // 2. Inject an adjacent 2-pixel firefly pair at (10, 4) and (11, 4).
    g.B.accum[4 * w + 10] = vec4(120.0, 120.0, 120.0, 16.0);
    g.B.accum[4 * w + 11] = vec4(120.0, 120.0, 120.0, 16.0);
    // 3. Place an actual emissive lamp patch at (4..6, 11..13): must NOT be clamped!
    var ly: u32 = 11;
    while (ly < 13) : (ly += 1) {
        var lx: u32 = 4;
        while (lx < 6) : (lx += 1) {
            const idx: u32 = ly * w + lx;
            g.B.accum[idx] = vec4(224.0, 200.0, 166.0, 16.0);
            writePrimaryGbuffer(idx, 1, vec(0.0, -1.0, 0.0), 2.5, vec(1.0, 1.0, 1.0), material_emissive);
        }
    }
    // 4. Place a 3x3 metallic patch at (10..13, 10..13) with a 2x2 specular reflection highlight.
    var my: u32 = 10;
    while (my < 13) : (my += 1) {
        var mx: u32 = 10;
        while (mx < 13) : (mx += 1) {
            const idx: u32 = my * w + mx;
            const is_hi: bool = mx >= 11 and my >= 11;
            const v: f32 = if (is_hi) 32.0 else 4.0;
            g.B.accum[idx] = vec4(v, v, v, 16.0);
            writePrimaryGbuffer(idx, 1, vec(0.0, 0.0, 1.0), 2.0, vec(0.92, 0.94, 0.96), material_metal);
        }
    }

    runDenoiseAndTonemapCpu(g.P);

    const clean_r: i32 = @intCast(g.B.display[4 * w + 2] & 0xFF);
    const iso_r: i32 = @intCast(g.B.display[4 * w + 4] & 0xFF);
    const pair_a_r: i32 = @intCast(g.B.display[4 * w + 10] & 0xFF);
    const pair_b_r: i32 = @intCast(g.B.display[4 * w + 11] & 0xFF);
    const lamp_r: u32 = g.B.display[11 * w + 4] & 0xFF;
    const metal_hi_r: u32 = g.B.display[11 * w + 11] & 0xFF;
    const metal_lo_r: u32 = g.B.display[10 * w + 10] & 0xFF;

    // Both the isolated firefly and the adjacent pair must vanish into the diffuse wall (< 18/255 diff).
    try expect(@abs(iso_r - clean_r) < 18);
    try expect(@abs(pair_a_r - clean_r) < 18);
    try expect(@abs(pair_b_r - clean_r) < 18);
    // Emissive lamp stays bright (>= 250/255) and metal highlight retains crisp contrast over its base.
    try expect(lamp_r >= 250);
    try expect(metal_hi_r > metal_lo_r + 60);
}

test "rt_kernels: Veach MIS, R2 QMC, and Heitz GGX VNDF rough metal conserve energy" {
    // 1. Veach power-heuristic partition of unity: w(a, b) + w(b, a) == 1.0 across PDF ratios.
    const pdf_pairs = [_][2]f32{
        .{ 0.1, 0.9 },
        .{ 1.0, 1.0 },
        .{ 0.02, 5.4 },
        .{ 12.0, 0.3 },
    };
    for (pdf_pairs) |pair| {
        const sum_w: f32 = misPowerWeight(pair[0], pair[1]) + misPowerWeight(pair[1], pair[0]);
        try expectApproxEqAbs(@as(f32, 1.0), sum_w, 1.0e-6);
    }

    // 2. Cranley-Patterson R2 QMC samples stay strictly in [0, 1)^2 with good 2D spread.
    var sum_u: f32 = 0.0;
    var sum_v: f32 = 0.0;
    var si: u32 = 1;
    while (si <= 64) : (si += 1) {
        const uv: Vec = r2Sample(13, 29, si, 0x243F_6A88);
        try expect(uv[0] >= 0.0 and uv[0] < 1.0);
        try expect(uv[1] >= 0.0 and uv[1] < 1.0);
        sum_u += uv[0];
        sum_v += uv[1];
    }
    try expectApproxEqAbs(@as(f32, 0.5), sum_u / 64.0, 0.08);
    try expectApproxEqAbs(@as(f32, 0.5), sum_v / 64.0, 0.08);

    // 3. Heitz GGX VNDF rough metal inside a unit white furnace never creates energy (<= 1.02)
    //    and stays physically bright (>= 0.72) with zero NaN guards across roughness 0.15 and 0.45.
    const gpa: Allocator = testing_allocator;
    var sphere_tris: ArrayList(bvh.Triangle) = .empty;
    defer sphere_tris.deinit(gpa);
    try bvh.appendUvSphere(gpa, &sphere_tris, vec(0.0, 0.0, 0.0), 0.75, 24, 14, 0);

    var qbvh: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, sphere_tris.items, .{});
    defer qbvh.deinit(gpa);
    qbvh.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);

    const w: u32 = 8;
    const h: u32 = 8;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 0.0, 2.2),
        .target = vec(0.0, 0.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    const rough_levels = [_]f32{ 0.15, 0.45 };
    for (rough_levels) |r_val| {
        const mat: Material = .{
            .albedo = vec(1.0, 1.0, 1.0),
            .kind = material_metal,
            .roughness = r_val,
        };
        const packed_mat: [material_vec4s]Vec = mat.pack();
        @memcpy(g.B.materials[0..material_vec4s], &packed_mat);
        @memset(&g.B.stats, 0);

        const params: Params = .{
            .cam_origin_x = ray_cam.origin[0],
            .cam_origin_y = ray_cam.origin[1],
            .cam_origin_z = ray_cam.origin[2],
            .viewport_top_left_x = viewport_top_left[0],
            .viewport_top_left_y = viewport_top_left[1],
            .viewport_top_left_z = viewport_top_left[2],
            .pixel_step_right_x = ray_cam.pdu[0],
            .pixel_step_right_y = ray_cam.pdu[1],
            .pixel_step_right_z = ray_cam.pdu[2],
            .pixel_step_down_x = step_down[0],
            .pixel_step_down_y = step_down[1],
            .pixel_step_down_z = step_down[2],
            .width = w,
            .height = h,
            .tile_width = w,
            .tile_height = h,
            .sample_count = 1,
            .samples_per_frame = 16,
            .max_bounces = 8,
            .node_count = _u32(qbvh.nodes.len),
            .light_kind = light_furnace,
            .enable_shadows = 0,
            .integrator_mode = integrator_path_trace,
            .firefly_clamp = 0.0,
            .clear_accum = 1,
        };
        runWavefrontTileCpu(.qbvh8, params, false);

        const center: Vec = g.B.accum[(h / 2) * w + (w / 2)];
        const avg_r: f32 = center[0] / center[3];
        try expect(avg_r >= 0.72 and avg_r <= 1.02);
        try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
        try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    }
}

test "rt_kernels: bilinear 2D texture atlas, Principled PBR white-furnace, and Beer-Lambert glass" {
    const gpa: Allocator = testing_allocator;

    // 1. Write a 2x2 red/green/blue/white tile at (10, 12) surrounded by sentinel cyan (zero bleed check).
    g.P = .{
        .tex_atlas_base = tex_atlas_base,
        .tex_atlas_width = tex_atlas_width,
    };
    const x0: u32 = 10;
    const y0: u32 = 12;
    const rect: Vec = vec4(_f32(x0), _f32(y0), 2.0, 2.0);
    g.B.prim_meta[tex_atlas_base + (y0 + 0) * tex_atlas_width + (x0 + 0)] = 0xFF00_00FF; // red
    g.B.prim_meta[tex_atlas_base + (y0 + 0) * tex_atlas_width + (x0 + 1)] = 0xFF00_FF00; // green
    g.B.prim_meta[tex_atlas_base + (y0 + 1) * tex_atlas_width + (x0 + 0)] = 0xFFFF_0000; // blue
    g.B.prim_meta[tex_atlas_base + (y0 + 1) * tex_atlas_width + (x0 + 1)] = 0xFFFF_FFFF; // white
    g.B.prim_meta[tex_atlas_base + (y0 + 0) * tex_atlas_width + (x0 + 2)] = 0xFFFF_FF00; // neighbor guard

    const mid: Vec = sampleAtlasBilinear(rect, vec(0.5, 0.5, 0.0), false);
    try expectApproxEqAbs(@as(f32, 0.5), mid[0], 1.0e-2);
    try expectApproxEqAbs(@as(f32, 0.5), mid[1], 1.0e-2);
    try expectApproxEqAbs(@as(f32, 0.5), mid[2], 1.0e-2);
    // Corner at u = 0.01 clamps strictly inside pixel (0, 0) = pure red (zero neighbor bleed).
    const corner: Vec = sampleAtlasBilinear(rect, vec(0.01, 0.01, 0.0), false);
    try expectApproxEqAbs(@as(f32, 1.0), corner[0], 1.0e-2);
    try expectApproxEqAbs(@as(f32, 0.0), corner[1], 1.0e-2);
    try expectApproxEqAbs(@as(f32, 0.0), corner[2], 1.0e-2);

    // 2. Material.volumetricGlass Beer-Lambert absorption: thicker optical path absorbs more blue/green.
    var sphere_tris: ArrayList(bvh.Triangle) = .empty;
    defer sphere_tris.deinit(gpa);
    try bvh.appendUvSphere(gpa, &sphere_tris, vec(0.0, 0.0, 0.0), 0.75, 16, 12, 0);
    var qbvh: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, sphere_tris.items, .{ .quality = .medium });
    defer qbvh.deinit(gpa);
    qbvh.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);

    const w: u32 = 8;
    const h: u32 = 8;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 0.0, 2.2),
        .target = vec(0.0, 0.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    // 2a. Principled coated dielectric white-furnace conservation (`albedo = 1, metallic = 0.25, roughness = 0.35`).
    const principled_mat: Material = .{
        .albedo = vec(1.0, 1.0, 1.0),
        .kind = material_principled,
        .roughness = 0.35,
        .metallic = 0.25,
    };
    const packed_p: [material_vec4s]Vec = principled_mat.pack();
    @memcpy(g.B.materials[0..material_vec4s], &packed_p);
    @memset(&g.B.stats, 0);

    const params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .sample_count = 1,
        .samples_per_frame = 24,
        .max_bounces = 8,
        .node_count = _u32(qbvh.nodes.len),
        .light_kind = light_furnace,
        .enable_shadows = 0,
        .integrator_mode = integrator_path_trace,
        .firefly_clamp = 0.0,
        .clear_accum = 1,
    };
    runWavefrontTileCpu(.qbvh8, params, false);
    const p_center: Vec = g.B.accum[(h / 2) * w + (w / 2)];
    const p_avg: f32 = p_center[0] / p_center[3];
    try expect(p_avg >= 0.72 and p_avg <= 1.04);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);

    // 2b. Amber Beer-Lambert glass sphere in unit furnace: red transmits far stronger than blue.
    const amber_glass: Material = .volumetricGlass(vec(0.92, 0.64, 0.06), 0.5, 1.5, 0.0);
    const packed_g: [material_vec4s]Vec = amber_glass.pack();
    @memcpy(g.B.materials[0..material_vec4s], &packed_g);
    @memset(&g.B.stats, 0);
    runWavefrontTileCpu(.qbvh8, params, false);
    const g_center: Vec = g.B.accum[(h / 2) * w + (w / 2)];
    const g_r: f32 = g_center[0] / g_center[3];
    const g_b: f32 = g_center[2] / g_center[3];
    try expect(g_r > 0.55);
    try expect(g_r > g_b * 3.0);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
}

/// A SMALL SCENE WITH LAMPS, and what a look at one place of it brings to the eye.
const LampScene = struct {
    /// A triangle's `material_id` is a place in this list.
    materials: []const Material,
    triangles: ArrayList(bvh.Triangle) = .empty,
    balls: []const lights.ShiningBall = &.{},
    light_kind: u32 = light_lamps_only,
    /// Whether each place has a list of the lamps near it. With few of them there are none all the same.
    has_lists: bool = true,
    near: lights.NearLamps = .{},

    /// `lightFrom` takes the mean over a picture of so many pixels each way.
    const picture_size: u32 = 12;

    fn deinit(self: *LampScene) void {
        self.triangles.deinit(testing_allocator);
        self.near.deinit(testing_allocator);
    }

    /// Two triangles from `corner` along two edges. Their front is the side `cross(edge_1, edge_2)` points to.
    fn addPanel(
        self: *LampScene,
        corner: Vec,
        edge_1: Vec,
        edge_2: Vec,
        material_id: u32,
    ) !void {
        const far_corner: Vec = corner + edge_1 + edge_2;
        const halves = [_][2]Vec{ .{ corner + edge_1, far_corner }, .{ far_corner, corner + edge_2 } };
        for (halves) |ends| {
            const prim_id: u32 = _u32(self.triangles.items.len);
            try self.triangles.append(testing_allocator, .{
                .v0 = corner,
                .v1 = ends[0],
                .v2 = ends[1],
                .prim_id = prim_id,
                .material_id = material_id,
            });
        }
    }

    /// A floor of 10 by 10 m around the middle, at the height 0.
    fn addFloor(self: *LampScene, material_id: u32) !void {
        try self.addPanel(vec(-5.0, 0.0, -5.0), vec(0.0, 0.0, 10.0), vec(10.0, 0.0, 0.0), material_id);
    }

    /// The light that reaches `eye` from `place`: the mean over a picture so narrow that every pixel shows that place.
    /// `settings` says how it is looked for.
    fn lightFrom(self: *LampScene, place: Vec, eye: Vec, settings: Params) !Vec {
        const gpa: Allocator = testing_allocator;
        var tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, self.triangles.items, .{});
        defer tree.deinit(gpa);
        tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
        var view: Params = settings;
        view.node_count = _u32(tree.nodes.len);
        return self.lightThrough(.qbvh8, place, eye, view);
    }

    /// The same, through trees that lie in their buffers already.
    fn lightThrough(
        self: *LampScene,
        comptime node_format: bvh.NodeFormat,
        place: Vec,
        eye: Vec,
        settings: Params,
    ) !Vec {
        const gpa: Allocator = testing_allocator;
        for (self.materials, 0..) |material, index| {
            const rows: [material_vec4s]Vec = material.pack();
            @memcpy(g.B.materials[index * material_vec4s ..][0..material_vec4s], &rows);
        }

        var lamps: ArrayList(lights.Light) = .empty;
        defer lamps.deinit(gpa);
        for (self.triangles.items) |triangle| {
            const material: Material = self.materials[triangle.material_id];
            if (material.glow == rk.glow_in_table) {
                try lamps.append(gpa, lights.lampOf(triangle, material.emission, .identity));
            }
        }
        for (self.balls) |ball| {
            try lamps.append(gpa, .{ .ball = ball });
        }
        const table: []rk.GpuLight = try gpa.alloc(rk.GpuLight, lamps.items.len);
        defer gpa.free(table);

        var view: Params = settings;
        view.sample_count = 1;
        view.clear_accum = 1;
        view.light_kind = self.light_kind;
        view.light_count = _u32(table.len);
        view.light_power = try lights.makeTable(gpa, lamps.items, table);
        if (self.has_lists) {
            try self.near.update(gpa, lamps.items, table);
            const rows: []const Vec = self.near.rows.items;
            @memcpy(g.B.instances[view.near_base..][0..rows.len], rows);
            self.near.fillParams(&view);
        }
        for (table, 0..) |light, index| {
            @memcpy(g.B.instances[view.light_base + index * rk.light_vec4s ..][0..rk.light_vec4s], &light.rows);
        }
        aim(&view, eye, place, 0.2, picture_size);
        @memset(&g.B.stats, 0);
        runWavefrontTileCpu(node_format, view, false);

        try expectEqual(0, g.B.stats[stat_nan_guards]);
        var sum: Vec = splat(0.0);
        for (g.B.accum[0 .. picture_size * picture_size]) |samples| {
            sum += samples / splat(samples[3]);
        }
        return sum / splat(_f32(picture_size * picture_size));
    }
};

/// How much of a light of 1 a white matte surface sends back that sees a glowing polygon, all of it above the surface
/// (Lambert, 1760).
fn lambertPolygon(place: Vec, normal: Vec, corners: []const Vec) f32 {
    var sum: f32 = 0.0;
    for (corners, 0..) |corner, index| {
        const from: Vec = corner - place;
        const to: Vec = corners[(index + 1) % corners.len] - place;
        sum += angle3(from, to) * dot3(normalize3(cross(from, to)), normal);
    }
    return @abs(sum) / (2.0 * pi);
}

test "rt_kernels: glowing panels light a matte floor as Lambert's formula says, however their light is found" {
    var scene: LampScene = .{ .materials = &.{
        .{ .albedo = vec(1.0, 1.0, 1.0) },
        .{ .kind = material_emissive, .emission = vec(3.0, 2.0, 1.0), .glow = rk.glow_in_table },
        .{ .kind = material_emissive, .emission = vec(0.2, 0.3, 0.9), .glow = rk.glow_in_table },
    } };
    defer scene.deinit();
    try scene.addFloor(0);
    // One of 2.4 by 2 m, so near above the floor that many of the rays that go on land on it, and a weak one that
    // stands beside.
    try scene.addPanel(vec(-1.2, 1.2, -1.0), vec(2.4, 0.0, 0.0), vec(0.0, 0.0, 2.0), 1);
    try scene.addPanel(vec(1.4, 0.5, -0.4), vec(0.0, 0.0, 0.5), vec(0.0, 0.4, 0.0), 2);
    const above = [_]Vec{ vec(-1.2, 1.2, -1.0), vec(1.2, 1.2, -1.0), vec(1.2, 1.2, 1.0), vec(-1.2, 1.2, 1.0) };
    const beside = [_]Vec{ vec(1.4, 0.5, -0.4), vec(1.4, 0.5, 0.1), vec(1.4, 0.9, 0.1), vec(1.4, 0.9, -0.4) };

    const place: Vec = vec(0.3, 0.0, 0.2);
    const up: Vec = vec(0.0, 1.0, 0.0);
    const from_above: f32 = lambertPolygon(place, up, &above);
    const from_beside: f32 = lambertPolygon(place, up, &beside);
    const light_above: Vec = scene.materials[1].emission * splat(from_above);
    const light_beside: Vec = scene.materials[2].emission * splat(from_beside);
    const right: Vec = light_above + light_beside;

    // With one bounce the pick brings all of the light. With two it shares it with the rays that go on from the floor.
    const Case = struct { bounces: u32, looks: u32, samples: u32 };
    const cases = [_]Case{
        .{ .bounces = 1, .looks = 1, .samples = 64 },
        .{ .bounces = 1, .looks = 16, .samples = 16 },
        .{ .bounces = 2, .looks = 1, .samples = 64 },
        .{ .bounces = 2, .looks = 16, .samples = 16 },
    };
    for (cases) |case| {
        const light: Vec = try scene.lightFrom(place, vec(1.5, 1.0, 1.5), .{
            .samples_per_frame = case.samples,
            .max_bounces = case.bounces,
            .light_looks = case.looks,
            .firefly_clamp = 0.0,
        });
        errdefer std.log.err("{any}: a light of {any}, not of {any}", .{ case, light, right });
        inline for (0..3) |colour| {
            try expectApproxEqRel(right[colour], light[colour], 0.02);
        }
    }
}

test "rt_kernels: a point, a ball and a spotlight light a floor as their formulas say, in the direct view too" {
    var scene: LampScene = .{ .materials = &.{.{ .albedo = vec(0.8, 0.5, 1.0) }} };
    defer scene.deinit();
    try scene.addFloor(0);

    const place: Vec = vec(0.3, 0.0, 0.2);
    const centre: Vec = vec(-0.4, 1.1, 0.5);
    const intensity: Vec = vec(2.0, 1.0, 3.0);
    const axis: Vec = vec(0.1, -1.0, -0.1);
    const spotlight: lights.Cone = .{ .axis = axis, .inner_turns = 0.02, .outer_turns = 0.10 };
    const to_centre: Vec = centre - place;
    const distance: f32 = length3(to_centre);

    // Seen from outside, a ball lights a surface as a point in its middle does (Newton's theorem of shells). The
    // spotlight's light falls between its two angles with the square of the cosine's way from the one to the other.
    const from_point: f32 = to_centre[1] / (distance * distance * distance * pi);
    const cos_place: f32 = -dot3(normalize3(axis), to_centre) / distance;
    const cos_inner: f32 = cosTurns(0.02);
    const cos_outer: f32 = cosTurns(0.10);
    const into_cone: f32 = (cos_place - cos_outer) / (cos_inner - cos_outer);
    // The place lies between the two angles.
    try expect(into_cone > 0.2 and into_cone < 0.8);

    const Case = struct { ball: lights.ShiningBall, right: f32 };
    const cases = [_]Case{
        .{ .ball = .{ .centre = centre, .intensity = intensity }, .right = from_point },
        .{ .ball = .{ .centre = centre, .intensity = intensity, .radius = 0.25 }, .right = from_point },
        .{
            .ball = .{ .centre = centre, .intensity = intensity, .radius = 0.25, .cone = spotlight },
            .right = from_point * into_cone * into_cone,
        },
    };
    // A second light, far away and weak.
    const far_ball: lights.ShiningBall = .{ .centre = vec(2.0, 2.0, 2.0), .intensity = intensity * splat(0.25) };
    const to_far: Vec = far_ball.centre - place;
    const far_distance: f32 = length3(to_far);
    const from_far: f32 = 0.25 * to_far[1] / (far_distance * far_distance * far_distance * pi);

    for (cases, 0..) |case, index| {
        const balls = [_]lights.ShiningBall{ case.ball, far_ball };
        scene.balls = &balls;
        const right: Vec = scene.materials[0].albedo * intensity * splat(case.right + from_far);
        for ([_]u32{ integrator_path_trace, integrator_direct }) |integrator| {
            // The direct view takes one path a pixel, and adds a dim light of its own from everywhere.
            const is_direct: bool = integrator == integrator_direct;
            const light: Vec = try scene.lightFrom(place, vec(1.5, 1.0, 1.5), .{
                .samples_per_frame = if (is_direct) 1 else 16,
                .light_looks = if (is_direct) 256 else 16,
                .max_bounces = 1,
                .integrator_mode = integrator,
                .firefly_clamp = 0.0,
            });
            const from_everywhere: Vec = if (is_direct) scene.materials[0].albedo * splat(0.03) else splat(0.0);
            const from_lights: Vec = light - from_everywhere;
            errdefer std.log.err("case {d}, direct {}: {any}, not {any}", .{ index, is_direct, from_lights, right });
            inline for (0..3) |colour| {
                try expectApproxEqRel(right[colour], from_lights[colour], 0.02);
            }
        }
    }
}

test "rt_kernels: fifty lamps light a floor as their formulas say, with lists of the near ones and without" {
    var prng: Random.DefaultPrng = .init(0x50);
    const random: Random = prng.random();
    var scene: LampScene = .{ .materials = &.{
        .{ .albedo = vec(1.0, 1.0, 1.0) },
        .{ .kind = material_emissive, .emission = vec(9.0, 6.0, 3.0), .glow = rk.glow_in_table },
        .{ .kind = material_emissive, .emission = vec(0.3, 0.6, 1.5), .glow = rk.glow_in_table },
    } };
    defer scene.deinit();
    try scene.addFloor(0);

    // Nine glowing panels in a plane above everything else, so that none stands in the light of another, and 40 balls
    // and points below them, some of them just above the floor. A ball stands in nobody's light.
    const up: Vec = vec(0.0, 1.0, 0.0);
    var panels: [9][4]Vec = undefined;
    for (&panels, 0..) |*panel, index| {
        const corner: Vec = vec(_f32(index % 3) * 3.3 - 4.5, 2.4, _f32(index / 3) * 3.3 - 4.5);
        const wide: Vec = vec(0.2 + random.float(f32), 0.0, 0.0);
        const deep: Vec = vec(0.0, 0.0, 0.2 + random.float(f32));
        panel.* = .{ corner, corner + wide, corner + wide + deep, corner + deep };
        try scene.addPanel(corner, wide, deep, _u32(1 + index % 2));
    }
    var balls: [40]lights.ShiningBall = undefined;
    for (&balls) |*ball| {
        const height: f32 = 0.15 + 1.8 * random.float(f32) * random.float(f32);
        ball.* = .{
            .centre = vec(9.0 * random.float(f32) - 4.5, height, 9.0 * random.float(f32) - 4.5),
            .radius = if (random.boolean()) 0.0 else 0.1,
            .intensity = vec(random.float(f32), random.float(f32), random.float(f32)) * splat(2.0 * random.float(f32)),
        };
    }
    scene.balls = &balls;

    // The middle, beside a lamp, a border between two cubes, and a corner of the floor: with lamps near and far.
    const beside: Vec = vec(balls[7].centre[0] + 0.1, 0.0, balls[7].centre[2]);
    for ([_]Vec{ vec(0.1, 0.0, 0.2), beside, vec(-3.0, 0.0, 1.0), vec(4.9, 0.0, -4.9) }) |place| {
        var right: Vec = splat(0.0);
        for (panels, 0..) |panel, index| {
            right += scene.materials[1 + index % 2].emission * splat(lambertPolygon(place, up, &panel));
        }
        for (balls) |ball| {
            const to_centre: Vec = ball.centre - place;
            const distance: f32 = length3(to_centre);
            right += ball.intensity * splat(to_centre[1] / (distance * distance * distance * pi));
        }
        for ([_]bool{ true, false }) |has_lists| {
            scene.has_lists = has_lists;
            for ([_]u32{ 1, 2 }) |bounces| {
                const light: Vec = try scene.lightFrom(place, place + vec(0.6, 1.0, 0.5), .{
                    .samples_per_frame = 512,
                    .max_bounces = bounces,
                    .firefly_clamp = 0.0,
                });
                errdefer std.log.err("lists {}, {d} bounces, at {any}: {any}, not {any}", .{
                    has_lists,
                    bounces,
                    place,
                    light,
                    right,
                });
                inline for (0..3) |colour| {
                    try expectApproxEqRel(right[colour], light[colour], 0.02);
                }
            }
        }
    }
}

/// A spotlight that shines straight up. No floor below it gets any of its light.
fn uplight(centre: Vec, strength: f32) lights.ShiningBall {
    const cone: lights.Cone = .{ .axis = vec(0.0, 1.0, 0.0), .inner_turns = 0.05, .outer_turns = 0.2 };
    return .{ .centre = centre, .intensity = splat(strength), .cone = cone };
}

test "rt_kernels: a lamp at the end of a place's list, and one that just missed it, give all of their light" {
    var prng: Random.DefaultPrng = .init(0x1A5);
    const random: Random = prng.random();
    var scene: LampScene = .{ .materials = &.{.{ .albedo = vec(1.0, 1.0, 1.0) }} };
    defer scene.deinit();
    try scene.addFloor(0);

    // The strongest ones near the place light nothing there. What light there is comes from twelve lamps that are
    // weaker, each a little more so than the one before: the list ends in the middle of them. The last two are far
    // away, so that the cubes are large and the rest is in one.
    const uplight_count: usize = 28;
    const place: Vec = vec(0.6, 0.0, 0.6);
    var balls: [uplight_count + 14]lights.ShiningBall = undefined;
    for (&balls, 0..) |*ball, index| {
        const height: f32 = 0.3 + 0.6 * random.float(f32);
        const centre: Vec = vec(0.2 + 0.8 * random.float(f32), height, 0.2 + 0.8 * random.float(f32));
        if (index < uplight_count) {
            ball.* = uplight(centre, 40.0);
        } else {
            const strength: f32 = pow(0.96, _f32(index - uplight_count));
            ball.* = .{ .centre = centre, .intensity = splat(strength) };
        }
    }
    balls[uplight_count + 12] = .{ .centre = vec(-4.5, 0.6, -4.5), .intensity = splat(0.01) };
    balls[uplight_count + 13] = .{ .centre = vec(4.5, 0.6, 4.5), .intensity = splat(0.01) };
    scene.balls = &balls;

    var right: f32 = 0.0;
    for (balls[uplight_count..]) |ball| {
        const to_centre: Vec = ball.centre - place;
        const distance: f32 = length3(to_centre);
        right += ball.intensity[0] * to_centre[1] / (distance * distance * distance * pi);
    }
    const light: Vec = try scene.lightFrom(place, place + vec(0.6, 1.0, 0.5), .{
        .samples_per_frame = 128,
        .max_bounces = 1,
        .firefly_clamp = 0.0,
    });
    errdefer std.log.err("a light of {d}, not of {d}", .{ light[0], right });

    // Some of the twelve are in the list of this place, and some are not.
    const at: Vec = @floor((place - scene.near.low) / splat(scene.near.size));
    const counts: [3]u32 = scene.near.counts;
    const number: u32 = @trunc(at[0] + _f32(counts[0]) * (at[1] + _f32(counts[1]) * at[2]));
    const rows: []const Vec = scene.near.rows.items[number * rk.near_vec4s ..][0..rk.near_vec4s];
    const listed: []const f32 = @ptrCast(rows[1 + rk.near_fours ..]);
    var listed_count: u32 = 0;
    for (listed) |light_number| {
        listed_count += @intFromBool(light_number >= uplight_count);
    }
    try expect(listed_count >= 3 and listed_count <= 9);
    try expectApproxEqRel(right, light[0], 0.02);
}

test "rt_kernels: no sample misses the lamp it stands under, though a hundred others are near" {
    var prng: Random.DefaultPrng = .init(0xD07);
    const random: Random = prng.random();
    var scene: LampScene = .{ .materials = &.{.{ .albedo = vec(1.0, 1.0, 1.0) }} };
    defer scene.deinit();
    try scene.addFloor(0);
    // Low over the floor, a metre from one another: under each of them the others give next to nothing.
    var balls: [100]lights.ShiningBall = undefined;
    for (&balls, 0..) |*ball, index| {
        const height: f32 = 0.1 + 0.1 * random.float(f32);
        ball.* = .{
            .centre = vec(_f32(index % 10) - 4.5, height, _f32(index / 10) - 4.5),
            .intensity = splat(0.2 + random.float(f32)),
        };
    }
    scene.balls = &balls;

    var tried_count: u32 = 0;
    for (0..40) |_| {
        const own: usize = random.uintLessThan(usize, balls.len);
        const place: Vec = vec(balls[own].centre[0] + 0.03, 0.0, balls[own].centre[2]);
        _ = try scene.lightFrom(place, place + vec(0.6, 1.0, 0.5), .{
            .samples_per_frame = 1,
            .max_bounces = 1,
            .firefly_clamp = 0.0,
        });

        const at: Vec = @floor((place - scene.near.low) / splat(scene.near.size));
        const counts: [3]u32 = scene.near.counts;
        const number: u32 = @trunc(at[0] + _f32(counts[0]) * (at[1] + _f32(counts[1]) * at[2]));
        const rows: []const Vec = scene.near.rows.items[number * rk.near_vec4s ..][0..rk.near_vec4s];
        const ends: []const f32 = @ptrCast(rows[1..][0..rk.near_fours]);
        const listed: []const f32 = @ptrCast(rows[1 + rk.near_fours ..]);
        var part: f32 = 0.0;
        for (listed, ends, 0..) |light, end, nth| {
            if (light == _f32(own)) {
                part = end - (if (nth > 0) ends[nth - 1] else 0.0);
            }
        }
        // Twelve of the sixteen looks go to the list, in even steps. A lamp whose part of it is longer than a step is
        // looked at in every sample, and brings half of its light there, or more.
        if (part < 1.0 / 12.0) {
            continue;
        }
        tried_count += 1;
        const to_centre: Vec = balls[own].centre - place;
        const distance: f32 = length3(to_centre);
        const right: f32 = balls[own].intensity[0] * to_centre[1] / (distance * distance * distance * pi);
        for (g.B.accum[0 .. LampScene.picture_size * LampScene.picture_size]) |sample| {
            errdefer std.log.err("a part of {d}: {d}, where the lamp gives {d}", .{ part, sample[0], right });
            try expect(sample[3] == 1.0 and sample[0] > 0.48 * right);
        }
    }
    try expect(tried_count > 10);
}

test "rt_kernels: a large lamp is as bright whether a place's list makes it likely or not" {
    var prng: Random.DefaultPrng = .init(0xB16);
    const random: Random = prng.random();
    var scene: LampScene = .{ .materials = &.{
        .{ .albedo = vec(1.0, 1.0, 1.0) },
        .{ .kind = material_emissive, .emission = vec(3.0, 2.0, 1.0), .glow = rk.glow_in_table },
    } };
    defer scene.deinit();
    try scene.addFloor(0);
    const corner: Vec = vec(1.2, 1.1, -0.8);
    const wide: Vec = vec(1.6, 0.0, 0.0);
    const deep: Vec = vec(0.0, 0.0, 1.6);
    try scene.addPanel(corner, wide, deep, 1);
    const panel = [_]Vec{ corner, corner + wide, corner + wide + deep, corner + deep };

    // Forty strong lamps in a heap, four metres from the panel, that light nothing.
    var balls: [40]lights.ShiningBall = undefined;
    for (&balls) |*ball| {
        const height: f32 = 0.1 + 0.4 * random.float(f32);
        ball.* = uplight(vec(random.float(f32) - 2.5, height, random.float(f32) - 0.5), 10.0);
    }
    scene.balls = &balls;

    // Under the panel its list holds little else, and among the heap it is one of the least. The pick finds a part of
    // its light and the rays that go on find the rest, and both must reckon alike how likely the pick was: when they do
    // not, one place or another is wrong by 14 to 70 %.
    const up: Vec = vec(0.0, 1.0, 0.0);
    for ([_]Vec{ vec(1.9, 0.0, 0.1), vec(0.3, 0.0, 0.0), vec(-1.0, 0.0, 0.2), vec(-2.0, 0.0, 0.0) }) |place| {
        const right: Vec = scene.materials[1].emission * splat(lambertPolygon(place, up, &panel));
        const light: Vec = try scene.lightFrom(place, place + vec(-0.6, 0.7, 0.5), .{
            .samples_per_frame = 256,
            .max_bounces = 2,
            .firefly_clamp = 0.0,
        });
        errdefer std.log.err("at {any}: {any}, not {any}", .{ place, light, right });
        inline for (0..3) |colour| {
            try expectApproxEqRel(right[colour], light[colour], 0.05);
        }
    }
}

fn smithLambda(cos: f64, alpha: f64) f64 {
    return 0.5 * (@sqrt(1.0 + alpha * alpha * (1.0 - cos * cos) / (cos * cos)) - 1.0);
}

fn fifthPower(x: f64) f64 {
    return x * x * x * x * x;
}

/// How much of a lamp's light a floor sends to the eye, of a lamp that lights a surface facing it with 1. As the books
/// reckon it: Lambert's matte part under a coat of 4 %, and the gloss of Trowbridge and Reitz with Smith's shadows.
fn sentToTheEye(
    material: Material,
    to_eye: Vec,
    to_lamp: Vec,
    comptime colour: usize,
) f64 {
    const paint: f64 = material.albedo[colour];
    const cos_eye: f64 = to_eye[1];
    const cos_lamp: f64 = to_lamp[1];
    const is_coated: bool = material.kind == material_principled;
    const metallic: f64 = if (material.kind == material_metal) 1.0 else material.metallic;
    const through_the_coat: f64 = if (is_coated) 0.96 - 0.96 * fifthPower(1.0 - cos_eye) else 1.0;
    const matte: f64 = paint * (1.0 - metallic) * through_the_coat * cos_lamp / pi;
    const is_rough: bool = material.roughness >= 0.05;
    if (material.kind == material_diffuse or !is_rough) {
        return matte;
    }
    const half: Vec = normalize3(to_eye + to_lamp);
    const alpha: f64 = @as(f64, material.roughness) * material.roughness;
    const cos_half_sq: f64 = @as(f64, half[1]) * half[1];
    const spread: f64 = cos_half_sq * (alpha * alpha - 1.0) + 1.0;
    const facets: f64 = alpha * alpha / (pi * spread * spread);
    const unshadowed: f64 = 1.0 / (1.0 + smithLambda(cos_eye, alpha) + smithLambda(cos_lamp, alpha));
    const head_on: f64 = 0.04 + (paint - 0.04) * metallic;
    const mirrored: f64 = head_on + (1.0 - head_on) * fifthPower(1.0 - dot3(to_eye, half));
    return matte + mirrored * facets * unshadowed / (4.0 * cos_eye);
}

test "rt_kernels: wax, metal and chalk have a small lamp's light in every sample, by their colour and their gloss" {
    const kinds = [_]Material{
        .{ .kind = material_principled, .albedo = vec(0.13, 0.14, 0.16), .roughness = 0.32 },
        .{ .kind = material_principled, .albedo = vec(0.7, 0.3, 0.2), .roughness = 0.5, .metallic = 0.4 },
        // So polished that a lamp without a size is not seen in it.
        .{ .kind = material_principled, .albedo = vec(0.3, 0.1, 0.2), .roughness = 0.03 },
        .{ .kind = material_metal, .albedo = vec(0.9, 0.7, 0.4), .roughness = 0.4 },
        // Chalk has no gloss, however rough it says it is.
        .{ .albedo = vec(0.8, 0.5, 0.2), .roughness = 0.6 },
    };
    const lamp: lights.ShiningBall = .{ .centre = vec(-1.0, 1.2, 0.3), .intensity = vec(2.0, 1.0, 3.0) };
    const place: Vec = vec(0.0, 0.0, 0.0);
    const to_lamp: Vec = normalize3(lamp.centre);
    const at_place: Vec = lamp.intensity * splat(1.0 / dot3(lamp.centre, lamp.centre));
    // One eye sees the lamp's reflection, one is beside it, and one looks from low above the floor.
    const eyes = [_]Vec{ vec(1.0, 1.0, -0.15), vec(0.3, 1.0, 1.2), vec(1.6, 0.35, 0.6) };
    for (kinds, 0..) |kind, kind_index| {
        var scene: LampScene = .{ .materials = &.{kind}, .balls = &.{lamp} };
        defer scene.deinit();
        try scene.addFloor(0);
        for (eyes, 0..) |eye, eye_index| {
            const mean: Vec = try scene.lightFrom(place, eye, .{ .max_bounces = 1, .firefly_clamp = 0.0 });
            const to_eye: Vec = normalize3(eye);
            errdefer std.log.err("kind {d}, eye {d}: {any}", .{ kind_index, eye_index, mean });
            inline for (0..3) |colour| {
                const right: f32 = @floatCast(at_place[colour] * sentToTheEye(kind, to_eye, to_lamp, colour));
                try expectApproxEqRel(right, mean[colour], 0.003);
                for (g.B.accum[0 .. LampScene.picture_size * LampScene.picture_size]) |sample| {
                    try expectApproxEqRel(right, sample[colour], 0.05);
                }
            }
        }
    }
}

test "rt_kernels: a waxed floor under a small lamp has the mirror's tint where a mirror shows it" {
    const lamp: lights.ShiningBall = .{ .centre = vec(-1.0, 1.2, 0.3), .intensity = vec(2.0, 1.0, 3.0) };
    var scene: LampScene = .{ .materials = &.{
        .{ .kind = material_principled, .albedo = vec(0.13, 0.14, 0.16), .roughness = 0.5 },
        .{ .kind = material_metal, .albedo = vec(0.9, 0.4, 0.6) },
    }, .balls = &.{lamp} };
    defer scene.deinit();
    try scene.addFloor(0);
    // The mirror stands at x = 2. The eye looks at it half a metre up, and from there down to the middle of the floor.
    try scene.addPanel(vec(2.0, 0.0, -2.0), vec(0.0, 0.0, 4.0), vec(0.0, 2.0, 0.0), 1);
    const in_mirror: Vec = vec(2.0, 0.5, 0.0);
    const mean: Vec = try scene.lightFrom(in_mirror, vec(0.0, 1.0, 0.0), .{ .max_bounces = 2, .firefly_clamp = 0.0 });

    const at_floor: Vec = lamp.intensity * splat(1.0 / dot3(lamp.centre, lamp.centre));
    inline for (0..3) |colour| {
        const sent: f64 = sentToTheEye(scene.materials[0], normalize3(in_mirror), normalize3(lamp.centre), colour);
        const right: f32 = @floatCast(scene.materials[1].albedo[colour] * at_floor[colour] * sent);
        try expectApproxEqRel(right, mean[colour], 0.003);
    }
}

test "rt_kernels: gloss under large lamps is as bright whether rays are sent to them or land on them" {
    // A brushed metal and a coat under a panel, and before another. Rays that find the lamps by themselves are the
    // measure: nothing of the table is in them.
    const Case = struct { material: Material, eye: Vec };
    const cases = [_]Case{
        .{
            .material = .{ .kind = material_metal, .albedo = vec(0.9, 0.7, 0.4), .roughness = 0.12 },
            .eye = vec(0.0, 1.0, 1.4),
        },
        .{
            .material = .{ .kind = material_metal, .albedo = vec(0.9, 0.7, 0.4), .roughness = 0.3 },
            .eye = vec(0.0, 1.0, 1.4),
        },
        // Looked at from low above the floor.
        .{
            .material = .{ .kind = material_metal, .albedo = vec(0.9, 0.7, 0.4), .roughness = 0.9 },
            .eye = vec(0.0, 0.3, 1.7),
        },
        .{
            .material = .{ .kind = material_principled, .albedo = vec(0.7, 0.3, 0.2), .roughness = 0.4 },
            .eye = vec(0.0, 1.0, 1.4),
        },
        // From so low that a dark waxed floor sends back more by its gloss than by its colour.
        .{
            .material = .{ .kind = material_principled, .albedo = vec(0.08, 0.05, 0.10), .roughness = 0.3 },
            .eye = vec(0.0, 0.3, 1.7),
        },
        .{
            .material = .{
                .kind = material_principled,
                .albedo = vec(0.8, 0.5, 0.3),
                .roughness = 0.35,
                .metallic = 0.5,
            },
            .eye = vec(0.0, 1.0, 1.4),
        },
    };
    for (cases, 0..) |case, index| {
        var scene: LampScene = .{ .materials = &.{
            case.material,
            .{ .kind = material_emissive, .emission = vec(3.0, 2.0, 1.0), .glow = rk.glow_in_table },
            .{ .kind = material_emissive, .emission = vec(0.2, 0.3, 0.9), .glow = rk.glow_in_table },
        } };
        defer scene.deinit();
        try scene.addFloor(0);
        // Large and near, or too few rays would land on them.
        try scene.addPanel(vec(-2.0, 1.1, -2.5), vec(4.0, 0.0, 0.0), vec(0.0, 0.0, 2.8), 1);
        try scene.addPanel(vec(-3.0, 0.0, -1.5), vec(6.0, 0.0, 0.0), vec(0.0, 1.0, 0.0), 2);
        const place: Vec = vec(0.0, 0.0, 0.0);
        const found: Vec = try scene.lightFrom(place, case.eye, .{
            .samples_per_frame = 256,
            .max_bounces = 2,
            .enable_shadows = 0,
            .firefly_clamp = 0.0,
        });
        for ([_]u32{ 1, 16 }) |looks| {
            const picked: Vec = try scene.lightFrom(place, case.eye, .{
                .samples_per_frame = 64,
                .max_bounces = 2,
                .light_looks = looks,
                .firefly_clamp = 0.0,
            });
            errdefer std.log.err("case {d}, {d} looks: {any}, not {any}", .{ index, looks, picked, found });
            inline for (0..3) |colour| {
                try expectApproxEqRel(found[colour], picked[colour], 0.02);
            }
        }

        // Where a path ends the next ray's share is lost, but no pick is brighter than the lamp: none stands out as a
        // dot.
        _ = try scene.lightFrom(place, case.eye, .{ .max_bounces = 1, .firefly_clamp = 0.0 });
        for (g.B.accum[0 .. LampScene.picture_size * LampScene.picture_size]) |sample| {
            try expect(sample[3] == 1.0 and sample[0] < scene.materials[1].emission[0]);
        }
    }
}

test "rt_kernels: a lamp of the table is dark from behind, and a flame that is only seen gives no light" {
    var scene: LampScene = .{ .materials = &.{
        .{ .albedo = vec(1.0, 1.0, 1.0) },
        .{ .kind = material_emissive, .emission = vec(3.0, 2.0, 1.0), .glow = rk.glow_in_table },
        .{ .kind = material_emissive, .emission = vec(5.0, 4.0, 2.0), .glow = rk.glow_only_seen },
        .{ .kind = material_metal, .albedo = vec(1.0, 1.0, 1.0), .roughness = 0.0 },
    } };
    defer scene.deinit();
    try scene.addFloor(0);
    // A lamp and a flame one metre above the floor, both facing down, and a mirror on the floor between them.
    try scene.addPanel(vec(-0.5, 1.0, -0.5), vec(1.0, 0.0, 0.0), vec(0.0, 0.0, 1.0), 1);
    try scene.addPanel(vec(2.0, 1.0, -0.5), vec(1.0, 0.0, 0.0), vec(0.0, 0.0, 1.0), 2);
    try scene.addPanel(vec(1.0, 0.001, -0.5), vec(0.0, 0.0, 1.0), vec(1.0, 0.0, 0.0), 3);
    const lamp_corners = [_]Vec{ vec(-0.5, 1.0, -0.5), vec(0.5, 1.0, -0.5), vec(0.5, 1.0, 0.5), vec(-0.5, 1.0, 0.5) };
    const lamp_light: Vec = scene.materials[1].emission;
    const flame_light: Vec = scene.materials[2].emission;
    const below_flame: Vec = vec(2.4, 0.0, 0.1);
    const lamp_on_floor: f32 = lambertPolygon(below_flame, vec(0.0, 1.0, 0.0), &lamp_corners);

    const Case = struct { place: Vec, eye: Vec, right: Vec };
    const cases = [_]Case{
        // The lamp from below and from above.
        .{ .place = vec(0.1, 1.0, 0.1), .eye = vec(0.3, 0.2, 0.2), .right = lamp_light },
        .{ .place = vec(0.1, 1.0, 0.1), .eye = vec(0.3, 1.8, 0.2), .right = splat(0.0) },
        // The flame itself, and in the mirror.
        .{ .place = vec(2.4, 1.0, 0.1), .eye = vec(2.2, 0.2, 0.2), .right = flame_light },
        .{ .place = vec(1.9, 0.0, 0.1), .eye = vec(1.4, 1.0, 0.1), .right = flame_light },
        // The floor below the flame has the lamp's light alone, though paths that go on from there land on the flame.
        .{ .place = below_flame, .eye = vec(2.4, 0.8, 1.2), .right = lamp_light * splat(lamp_on_floor) },
    };
    for (cases, 0..) |case, index| {
        const settings: Params = .{ .samples_per_frame = 16, .max_bounces = 3, .firefly_clamp = 0.0 };
        const light: Vec = try scene.lightFrom(case.place, case.eye, settings);
        errdefer std.log.err("case {d}: {any}, not {any}", .{ index, light, case.right });
        inline for (0..3) |colour| {
            try expectApproxEqAbs(case.right[colour], light[colour], 0.02 * case.right[colour]);
        }
    }
}

test "rt_kernels: what is only seen throws no shadow, whichever trees the rays go through" {
    // A bright plate one metre above a floor, a lamp one metre above the plate.
    const gpa: Allocator = testing_allocator;
    var scene: LampScene = .{ .materials = &.{
        .{ .albedo = vec(1.0, 1.0, 1.0) },
        .{ .kind = material_emissive, .emission = vec(5.0, 4.0, 2.0), .glow = rk.glow_only_seen },
    } };
    defer scene.deinit();
    scene.balls = &.{.{ .centre = vec(0.0, 2.0, 0.0), .intensity = splat(4.0) }};
    try scene.addFloor(0);
    try scene.addPanel(vec(-0.5, 1.0, -0.5), vec(1.0, 0.0, 0.0), vec(0.0, 0.0, 1.0), 1);
    const below_plate: Vec = splat(0.0);
    const lamp_on_floor: f32 = 4.0 / (2.0 * 2.0 * pi);

    // Each of the two is a mesh of its own.
    const meshes = [2][]const bvh.Triangle{ scene.triangles.items[0..2], scene.triangles.items[2..4] };
    var trees2: [2]bvh.Bvh2 = undefined;
    var trees8: [2]bvh.Qbvh8 = undefined;
    for (meshes, &trees2, &trees8) |mesh, *tree2, *tree8| {
        tree2.* = try bvh.buildBvh2(gpa, mesh, .{});
        tree8.* = try bvh.buildQbvh8(gpa, mesh, .{});
    }
    defer for (&trees2, &trees8) |*tree2, *tree8| {
        tree2.deinit(gpa);
        tree8.deinit(gpa);
    };

    const Case = struct { mask: u32, has_shadow: bool };
    const cases = [_]Case{
        .{ .mask = bvh.default_instance_mask, .has_shadow = true },
        .{ .mask = rk.mask_seen_only, .has_shadow = false },
        .{ .mask = bvh.default_instance_mask & ~rk.mask_seen_only, .has_shadow = true },
    };
    for (cases) |case| {
        const instances = [2]bvh.Instance{
            bvh.Instance.init(.identity, 0, 0, 0, bvh.default_instance_mask),
            bvh.Instance.init(.identity, 1, 1, 0, case.mask),
        };
        inline for ([_]bvh.NodeFormat{ .bvh2, .qbvh8 }) |node_format| {
            var roots: [2]u32 = undefined;
            var settings: Params = .{ .max_bounces = 1, .firefly_clamp = 0.0, .tlas_enabled = 1 };
            if (node_format == .bvh2) {
                var top: bvh.TlasBvh2 = try bvh.buildTlasBvh2(gpa, &trees2, &instances, .{});
                defer top.deinit(gpa);
                const b: *rk.Buffers = &g.B;
                bvh.packTwoLevelBvh2Gpu(&top, &trees2, &b.nodes, &b.prims, &b.prim_meta, &b.instances, &roots);
                settings.node_count = _u32(bvh.measureTwoLevelBvh2Layout(&top, &trees2).total_nodes);
            } else {
                var top: bvh.TlasQbvh8 = try bvh.buildTlasQbvh8(gpa, &trees8, &instances, .{});
                defer top.deinit(gpa);
                const b: *rk.Buffers = &g.B;
                bvh.packTwoLevelQbvh8Gpu(&top, &trees8, &b.nodes, &b.prims, &b.prim_meta, &b.instances, &roots);
                settings.node_count = _u32(bvh.measureTwoLevelQbvh8Layout(&top, &trees8).total_nodes);
            }
            const plate: Vec = try scene.lightThrough(node_format, vec(0.1, 1.0, 0.1), vec(0.3, 0.2, 0.2), settings);
            const below: Vec = try scene.lightThrough(node_format, below_plate, vec(1.5, 0.3, 0.2), settings);
            errdefer std.log.err("{any}, {any}: the plate {any}, below it {any}", .{ node_format, case, plate, below });
            try expectApproxEqRel(scene.materials[1].emission[0], plate[0], 1.0e-4);
            try expectApproxEqAbs(if (case.has_shadow) 0.0 else lamp_on_floor, below[0], 0.01);
        }
    }
}

test "rt_kernels: the sun and a lamp of the table together bring what each of them brings alone" {
    // The shading asks for a ray to the sun, and the pick chooses between it and the lamp.
    const kinds = [_]Material{
        .{ .albedo = vec(0.8, 0.8, 0.8) },
        .{ .kind = material_metal, .albedo = vec(0.9, 0.9, 0.9), .roughness = 0.5 },
    };
    for (kinds) |kind| {
        var scene: LampScene = .{ .materials = &.{kind} };
        defer scene.deinit();
        try scene.addFloor(0);
        const place: Vec = vec(0.0, 0.0, 0.0);
        const eye: Vec = vec(-1.5, 1.0, -1.0);
        const settings: Params = .{ .samples_per_frame = 64, .max_bounces = 1, .firefly_clamp = 0.0 };
        const ball: lights.ShiningBall = .{ .centre = vec(0.6, 1.2, 0.3), .intensity = splat(4.0) };

        scene.light_kind = light_directional_sky;
        const from_sun: Vec = try scene.lightFrom(place, eye, settings);
        scene.balls = &.{ball};
        const from_both: Vec = try scene.lightFrom(place, eye, settings);
        scene.light_kind = light_lamps_only;
        const from_lamp: Vec = try scene.lightFrom(place, eye, settings);
        errdefer std.log.err("both {any}, the sun {any}, the lamp {any}", .{ from_both, from_sun, from_lamp });
        inline for (0..3) |colour| {
            try expect(from_sun[colour] > 0.3 and from_lamp[colour] > 0.3);
            try expectApproxEqRel(from_sun[colour] + from_lamp[colour], from_both[colour], 0.01);
        }
    }
}

test "rt_kernels: close to a torch no light is clamped away" {
    // Two torches of one power, one of them close. A path that looks at one light alone brings twice the light of the
    // place, far above `firefly_clamp`, or next to nothing.
    var scene: LampScene = .{ .materials = &.{.{ .albedo = vec(1.0, 1.0, 1.0) }} };
    defer scene.deinit();
    try scene.addFloor(0);
    const height: f32 = 0.1;
    scene.balls = &.{
        .{ .centre = vec(0.0, height, 0.0), .intensity = splat(0.6) },
        .{ .centre = vec(4.0, height, 4.0), .intensity = splat(0.6) },
    };
    const settings: Params = .{ .samples_per_frame = 64, .max_bounces = 1, .light_looks = 1 };
    const light: Vec = try scene.lightFrom(vec(0.0, 0.0, 0.0), vec(0.5, 0.3, 0.5), settings);
    const right: f32 = 0.6 / (height * height * pi);
    try expect(2.0 * right > 1.5 * settings.firefly_clamp);
    try expectApproxEqRel(right, light[0], 0.04);
}
