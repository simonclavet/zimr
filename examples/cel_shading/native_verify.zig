//! native_verify - render the cel_shading example's ACTUAL look on the
//! CPU, no GPU required.
//!
//! Both passes run the same `shaderMain`s the wasm app compiles to WGSL:
//! the inverted hull (`outline_hull_vs` + `depth_fs`, back faces only)
//! and the toon pass (`gbuffer_vs` + `cel_fs`, front faces only) - two
//! `rasterizeToTarget` draws into one buffer, exactly the GPU pass
//! shape.  Dumps `cel_verify.png` for eyeballing and asserts the three
//! tonal populations exist: paper-bright background, full-brightness top
//! band, and ink.  `zig build cel-shading-verify`.

const std = @import("std");
const z = @import("zimr");
const zm = @import("zm");
const proxy = @import("assets").cel_bunny_proxy;
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Mat = zm.Mat;
const Vec = zm.Vec;
const _f32 = zm._f32;
const lookAtRh = zm.lookAtRh;
const mulMat = zm.mulMat;
const perspectiveFovRh = zm.perspectiveFovRh;
const scaling = zm.scaling;
const translation = zm.translation;
const vec = zm.vec;

const toon_vs = z.deferred_shaders.gbuffer_vs;
const toon_fs = z.toon_shaders.cel_fs;
const hull_vs = z.toon_shaders.outline_hull_vs;
const ink_fs = z.shadow_shaders.depth_fs;

const img_w: usize = 480;
const img_h: usize = 360;

const bunny_albedo: [4]f32 = .{ 0.95, 0.62, 0.35, 1 };
const ink_color: [4]f32 = .{ 0.05, 0.05, 0.06, 1 };
const bands: f32 = 4.0;
const ink_world: f32 = 0.015;

pub fn main(init: std.process.Init) !void {
    const gpa: Allocator = std.heap.page_allocator;
    const io: Io = init.io;
    // The picture goes where the build says (`ZIMR_CAPTURE_DIR`, zig-out/verify) - by hand, the working directory.
    const capture_path: []const u8 = init.environ_map.get("ZIMR_CAPTURE_DIR") orelse ".";
    const capture_dir: Io.Dir = try Io.Dir.cwd().createDirPathOpen(io, capture_path, .{});
    defer capture_dir.close(io);

    // ---- proxy bunny, measured + framed like the app ----
    var mn: [3]f32 = .{ 1.0e30, 1.0e30, 1.0e30 };
    var mx: [3]f32 = .{ -1.0e30, -1.0e30, -1.0e30 };
    for (proxy.positions) |p| {
        var a: usize = 0;
        while (a < 3) : (a += 1) {
            mn[a] = @min(mn[a], p[a]);
            mx[a] = @max(mx[a], p[a]);
        }
    }
    const scale: f32 = 2.2 / @max(mx[1] - mn[1], 1.0e-4);
    const center_it: Mat = translation(-(mn[0] + mx[0]) * 0.5, -mn[1], -(mn[2] + mx[2]) * 0.5);
    const model: Mat = mulMat(scaling(scale, scale, scale), center_it);

    const cam_eye: Vec = vec(3.2, 2.6, 4.2);
    const view: Mat = lookAtRh(cam_eye, vec(0, 1.0, 0), vec(0, 1, 0));
    const projection: Mat = perspectiveFovRh(0.8, _f32(img_w) / _f32(img_h), 0.1, 100.0);
    const mvp: Mat = mulMat(mulMat(projection, view), model);

    // Sun roughly camera-side (the photogenic frame - most bands visible).
    const sun: [3]f32 = .{ 0.55, 1.0, 0.75 };

    // ---- vertex loops through the real shaders ----
    var toon_outs: [proxy.vertex_count]toon_vs.Out = undefined;
    var hull_outs: [proxy.vertex_count]hull_vs.Out = undefined;
    {
        var vio: toon_vs.Io = undefined;
        vio.u = .{ .mvp = mvp, .model = model, .normal_matrix = zm.identity() };
        for (proxy.positions, proxy.normals, &toon_outs) |p, n, *out| {
            vio.vertex_position = .{ p[0], p[1], p[2] };
            vio.vertex_normal = .{ n[0], n[1], n[2] };
            out.* = toon_vs.shaderMain(vio);
        }
    }
    {
        var hio: hull_vs.Io = undefined;
        hio.u = .{ .mvp = mvp, .ink_color = ink_color, .params = .{ ink_world / scale, 0, 0, 0 } };
        for (proxy.positions, proxy.normals, &hull_outs) |p, n, *out| {
            hio.vertex_position = .{ p[0], p[1], p[2] };
            hio.vertex_normal = .{ n[0], n[1], n[2] };
            out.* = hull_vs.shaderMain(hio);
        }
    }
    var indices: [proxy.indices.len]u32 = undefined;
    for (proxy.indices, &indices) |i16v, *i32v| {
        i32v.* = i16v;
    }

    // ---- the pass: clear paper, ink hull (back faces), toon (front) ----
    var img: [img_w * img_h][4]u8 = @splat(.{ 245, 245, 246, 255 });
    var depth: [img_w * img_h]f32 = @splat(1.0);

    const connect_ink: fn (hull_vs.Out, *ink_fs.Io) void = z.shader.autoConnect(hull_vs.Out, ink_fs.Io);
    const ink_io: ink_fs.Io = undefined;
    z.raster_shader.rasterizeToTarget(
        hull_vs,
        ink_fs,
        img_w,
        img_h,
        &hull_outs,
        &indices,
        ink_io,
        connect_ink,
        .{ .front_face = .cw, .depth_test = true }, // BACK faces only - the hull trick
        &img,
        &depth,
    );

    const connect_toon: fn (toon_vs.Out, *toon_fs.Io) void = z.shader.autoConnect(toon_vs.Out, toon_fs.Io);
    var toon_io: toon_fs.Io = undefined;
    toon_io.u = .{
        .base_color = bunny_albedo,
        .light_dir = .{ sun[0], sun[1], sun[2], 0 },
        .params = .{ bands, 0, 0, 0 },
    };
    z.raster_shader.rasterizeToTarget(
        toon_vs,
        toon_fs,
        img_w,
        img_h,
        &toon_outs,
        &indices,
        toon_io,
        connect_toon,
        .{ .front_face = .ccw, .depth_test = true },
        &img,
        &depth,
    );

    // ---- tonal census: paper / top band / ink must all exist ----
    var paper: u32 = 0;
    var bright_band: u32 = 0;
    var ink_px: u32 = 0;
    for (img) |px| {
        const lum: f32 = 0.299 * _f32(px[0]) + 0.587 * _f32(px[1]) + 0.114 * _f32(px[2]);
        if (lum > 240) {
            paper += 1;
        } else if (lum > 130 and lum < 200) {
            bright_band += 1; // full-brightness orange ~ lum 170
        } else if (lum < 25) {
            ink_px += 1;
        }
    }
    const png: []u8 = try z.codecs.png.encode(gpa, @ptrCast(&img), img_w, img_h);
    defer gpa.free(png);
    try capture_dir.writeFile(io, .{ .sub_path = "cel_verify.png", .data = png });

    // Silent when the look is right (a passing check prints nothing); its counts, and the picture's place, when not.
    const look_is_right: bool = paper > 0 and bright_band > 0 and ink_px > 0;
    if (!look_is_right) {
        std.debug.print(
            "cel_verify: paper {d} px, top-band {d} px, ink {d} px (all must be >0) - see {s}/cel_verify.png\n",
            .{ paper, bright_band, ink_px, capture_path },
        );
        return error.CelLookWrong;
    }
}
