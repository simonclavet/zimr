//! asset_costs - what each kind of asset costs to load, measured where the code runs (asset_pipeline_plan.md, S0).
//!
//! Every row is a loader a page or the trainer runs today, on the very bytes they embed: a PNG decoded, the UI's font
//! baked into an atlas, the PBR helmet's glTF parsed, its mesh given tangents and each of its five maps decoded - then
//! the base colour decoded again, one map uploaded, the helmet pages' renderer made and their whole glTF load, so the
//! helmet's start is measured whole and in its parts (helmet_maps_plan.md, M0) - BVH captures parsed and one read as a
//! take, Geno's FBX made a skinned model, two robots' MJCF built into models, the sample's Vorbis decoded whole, the
//! get-up capture copied onto Geno, and the same capture retargeted onto humanoid_flex2 by inverse kinematics. One row
//! a frame, so the page keeps drawing between them; a row's clock covers
//! its loader alone - what the loader needs first (a parsed document, a built robot) is made before the clock starts.
//!
//! Below the table, the helmet's base colour re-encoded by the engine's own encoder at several qualities and chromas,
//! then decoded again - the pixels fixed, the bytes varied - so the decoder's time splits into its pixel work and its
//! entropy decoding with no clock inside it (helmet_maps_plan.md, M1).
//!
//! Built for the phone (`zig build asset-costs -Dplatform=web -Dmode=release`) the table says what a page pays; built
//! for Windows (`-Dplatform=windows -Dmode=release`) what a native program pays - the trainer's own ReleaseSafe - and
//! the whole table is also written to the log once its last row is in. The plan reads the two tables to decide which
//! kinds are worth baking.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const z = @import("zimr");
const zm = @import("zm");
const Color = zm.Color;
const _f64 = zm._f64;
const vec = zm.vec;

const codecs = z.codecs;
const rbt = z.robot;
const pbr3d = z.pbr3d;
const robot_dance = z.robot_dance;
const robot_geno = z.robot_geno;

// The bytes the pages and the trainer embed today, each from the row of the asset table they take it from.
const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");
const sample_ogg = @embedFile("sample_ogg");
const minute_dance_bvh: []const u8 = @import("assets").dance1_bvh.bytes();
const getup_bvh: []const u8 = @import("assets").fall_and_get_up_bvh.bytes();
const geno_stance_bvh: []const u8 = @import("assets").lafan1_geno_stance.bytes();
const geno_fbx: []const u8 = @import("assets").geno_fbx.bytes();
/// The helmet as Khronos publishes it, its five maps at 2048, and as the helmet pages load it: baked by the asset
/// table, the same maps but the progressive metal/rough, made baseline (helmet_maps_plan.md, H6).
const helmet_glb: []const u8 = @import("assets").damaged_helmet_source.bytes();
const baked_helmet_glb: []const u8 = @import("assets").damaged_helmet.bytes();
const tiles_png: []const u8 = @import("assets").tiles_diffuse.bytes();
const flex2_xml: []const u8 = @import("assets").humanoid_flex2_xml.bytes();
const geno_xml: []const u8 = @import("assets").geno_xml.bytes();
/// The PBR shaders the helmet pages' renderer is made with (the engine's WGSL, `wireEngineShaders` in build.zig).
const pbr_vs_wgsl = @embedFile("pbr_vs.wgsl");
const pbr_fs_wgsl = @embedFile("pbr_fs.wgsl");
/// The 20 s dance the pages embed since S2, baked by the asset pipeline (assets/assets.zon), and the get-up baked: the
/// one beside its text (`getup_bvh`), so a text's parse and a take's load are measured on one capture.
const dance_20s_take = @import("assets").dance1_from_20s.bytes();
const getup_take = @import("assets").fall_and_get_up.bytes();

/// One row of the table: what is loaded, how many bytes the asset is, and the loader, which returns the milliseconds
/// its own work took.
const Measurement = struct {
    label: []const u8,
    asset_bytes: usize,
    run: *const fn (gpa: Allocator, f: *z.Frame) anyerror!f64,
};

// ---- The loaders, each timed around its own work ----

fn decodeTilesPng(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    const started: f64 = z.monotonicMilliseconds();
    const image: codecs.png.Image = try codecs.png.decode(gpa, tiles_png);
    const finished: f64 = z.monotonicMilliseconds();
    image.deinit(gpa);
    return finished - started;
}

fn bakeUiFont(gpa: Allocator, f: *z.Frame) !f64 {
    const started: f64 = z.monotonicMilliseconds();
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 32);
    const finished: f64 = z.monotonicMilliseconds();
    z.unloadFont(gpa, font);
    return finished - started;
}

fn parseHelmet(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    const started: f64 = z.monotonicMilliseconds();
    var document: codecs.gltf.Data = try codecs.gltf.parse(gpa, helmet_glb);
    const finished: f64 = z.monotonicMilliseconds();
    document.deinit();
    return finished - started;
}

fn buildHelmetMesh(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    var document: codecs.gltf.Data = try codecs.gltf.parse(gpa, helmet_glb);
    defer document.deinit();
    const started: f64 = z.monotonicMilliseconds();
    const mesh: pbr3d.CpuMesh = try pbr3d.buildCpuMesh(gpa, document);
    const finished: f64 = z.monotonicMilliseconds();
    mesh.deinit(gpa);
    return finished - started;
}

/// One of `glb`'s maps decoded to RGBA8, as `pbr3d.Renderer.loadGltf` decodes it before uploading.
fn decodeMapOf(gpa: Allocator, glb: []const u8, slot: pbr3d.MaterialSlot) !f64 {
    var document: codecs.gltf.Data = try codecs.gltf.parse(gpa, glb);
    defer document.deinit();
    const material: ?codecs.gltf.Material = pbr3d.firstPrimitiveMaterial(document);
    const started: f64 = z.monotonicMilliseconds();
    const decoded: pbr3d.DecodedMap = pbr3d.decodeMaterialMap(gpa, document, material, slot) orelse
        return error.MapNotDecoded;
    const finished: f64 = z.monotonicMilliseconds();
    decoded.deinit(gpa);
    return finished - started;
}

fn decodeHelmetBaseColor(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return decodeMapOf(gpa, helmet_glb, .base_color);
}

fn decodeHelmetMetallic(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return decodeMapOf(gpa, helmet_glb, .metallic_roughness);
}

/// The metal/rough as the pages decode it: baseline, where Khronos's is progressive (helmet_maps_plan.md, H6).
fn decodeBakedHelmetMetallic(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return decodeMapOf(gpa, baked_helmet_glb, .metallic_roughness);
}

fn decodeHelmetNormal(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return decodeMapOf(gpa, helmet_glb, .normal);
}

fn decodeHelmetOcclusion(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return decodeMapOf(gpa, helmet_glb, .occlusion);
}

fn decodeHelmetEmissive(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return decodeMapOf(gpa, helmet_glb, .emissive);
}

/// The base colour decoded a second time, right after the five: the table's first JPEG decode pays the decoder's first
/// touch of its code and its memory, and this one does not - the difference is that touch (helmet_maps_plan.md, M0).
fn decodeHelmetBaseColorAgain(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return decodeMapOf(gpa, helmet_glb, .base_color);
}

/// `glb`'s base colour uploaded as `pbr3d.Renderer.loadGltf` uploads a map - a texture made and written, one level,
/// 16 MB at 2048 x 2048 - its decode made before the clock starts.
fn uploadBaseColorOf(gpa: Allocator, f: *z.Frame, glb: []const u8) !f64 {
    var document: codecs.gltf.Data = try codecs.gltf.parse(gpa, glb);
    defer document.deinit();
    const material: ?codecs.gltf.Material = pbr3d.firstPrimitiveMaterial(document);
    const decoded: pbr3d.DecodedMap = pbr3d.decodeMaterialMap(gpa, document, material, .base_color) orelse
        return error.MapNotDecoded;
    defer decoded.deinit(gpa);
    const started: f64 = z.monotonicMilliseconds();
    var texture: z.WgpuTexture = .createFromPixels(f.gpu.device, f.gpu.queue, .{
        .pixels = decoded.pixels,
        .width = decoded.width,
        .height = decoded.height,
        .format = .rgba8_unorm_srgb,
        .mag_filter_linear = true,
        .min_filter_linear = true,
        .address_mode = .repeat,
        .label = "asset_costs_map",
    });
    const finished: f64 = z.monotonicMilliseconds();
    texture.deinit();
    return finished - started;
}

fn uploadHelmetMap(gpa: Allocator, f: *z.Frame) !f64 {
    return uploadBaseColorOf(gpa, f, helmet_glb);
}

/// `glb`'s base colour uploaded as `pbr3d.Renderer.loadGltf` uploads a map since the helmet plan's M3: its mip chain
/// built on the CPU (`codecs.rgba8.halve`, in linear light for this sRGB map) and every level written - its decode
/// made before the clock starts.
fn uploadMipmappedBaseColorOf(gpa: Allocator, f: *z.Frame, glb: []const u8) !f64 {
    var document: codecs.gltf.Data = try codecs.gltf.parse(gpa, glb);
    defer document.deinit();
    const material: ?codecs.gltf.Material = pbr3d.firstPrimitiveMaterial(document);
    const decoded: pbr3d.DecodedMap = pbr3d.decodeMaterialMap(gpa, document, material, .base_color) orelse
        return error.MapNotDecoded;
    defer decoded.deinit(gpa);
    const started: f64 = z.monotonicMilliseconds();
    var texture: z.WgpuTexture = try .createMipmappedFromPixels(gpa, f.gpu.device, f.gpu.queue, .{
        .pixels = decoded.pixels,
        .width = decoded.width,
        .height = decoded.height,
        .format = .rgba8_unorm_srgb,
        .mag_filter_linear = true,
        .min_filter_linear = true,
        .mipmap_filter_linear = true,
        .address_mode = .repeat,
        .label = "asset_costs_map_mipmapped",
    });
    const finished: f64 = z.monotonicMilliseconds();
    texture.deinit();
    return finished - started;
}

fn uploadBakedHelmetMapWithMips(gpa: Allocator, f: *z.Frame) !f64 {
    return uploadMipmappedBaseColorOf(gpa, f, baked_helmet_glb);
}

/// The PBR renderer the helmet pages make at their start (damaged_helmet's and pbr_demo's `initState`).
fn helmetRenderer(gpa: Allocator, f: *z.Frame) !pbr3d.Renderer {
    const gpu: *z.GpuFrame = f.gpu;
    return pbr3d.Renderer.init(.{
        .device = gpu.device,
        .queue = gpu.queue,
        .gpa = gpa,
        .surface_format = gpu.backbuffer_format,
        .depth_format = .depth24_plus,
        .vs_wgsl = pbr_vs_wgsl,
        .fs_wgsl = pbr_fs_wgsl,
        .cull_mode = .back,
    });
}

/// The renderer's own start: its pipelines, uniform buffers and fallback textures - the first half of a helmet page's
/// start.
fn makeHelmetRenderer(gpa: Allocator, f: *z.Frame) !f64 {
    const started: f64 = z.monotonicMilliseconds();
    var renderer: pbr3d.Renderer = try helmetRenderer(gpa, f);
    const finished: f64 = z.monotonicMilliseconds();
    renderer.deinit();
    return finished - started;
}

/// Everything `loadGltf` does at a helmet page's start with `glb` - the glTF parsed, its mesh built, its five maps
/// decoded and uploaded - the second half of that start; the renderer made before the clock starts.
fn loadWholeHelmetOf(gpa: Allocator, f: *z.Frame, glb: []const u8) !f64 {
    var renderer: pbr3d.Renderer = try helmetRenderer(gpa, f);
    defer renderer.deinit();
    const started: f64 = z.monotonicMilliseconds();
    var model: pbr3d.Model = try renderer.loadGltf(glb);
    const finished: f64 = z.monotonicMilliseconds();
    model.deinit();
    return finished - started;
}

fn loadHelmetWhole(gpa: Allocator, f: *z.Frame) !f64 {
    return loadWholeHelmetOf(gpa, f, helmet_glb);
}

fn loadBakedHelmetWhole(gpa: Allocator, f: *z.Frame) !f64 {
    return loadWholeHelmetOf(gpa, f, baked_helmet_glb);
}

/// A capture's text parsed, as every page and the trainer parse theirs at start.
fn parseBvh(gpa: Allocator, bvh_text: []const u8) !f64 {
    const started: f64 = z.monotonicMilliseconds();
    var capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, bvh_text, null);
    const finished: f64 = z.monotonicMilliseconds();
    capture.deinit();
    return finished - started;
}

/// A baked take loaded as the `Data` its text's parse returns - the pages' load since S2.
fn loadBakedTake(gpa: Allocator, baked_take: []const u8) !f64 {
    const started: f64 = z.monotonicMilliseconds();
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, baked_take);
    const finished: f64 = z.monotonicMilliseconds();
    capture.deinit();
    return finished - started;
}

fn loadDance20sBaked(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return loadBakedTake(gpa, dance_20s_take);
}

fn loadGetupBaked(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return loadBakedTake(gpa, getup_take);
}

fn readGetupTake(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    const started: f64 = z.monotonicMilliseconds();
    var take: z.character_flow.Take = try z.character_flow.readTake(gpa, getup_bvh, .{});
    const finished: f64 = z.monotonicMilliseconds();
    take.deinit(gpa);
    return finished - started;
}

fn parseGetup(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return parseBvh(gpa, getup_bvh);
}

fn parseMinuteDance(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return parseBvh(gpa, minute_dance_bvh);
}

fn loadGenoFbx(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    const started: f64 = z.monotonicMilliseconds();
    const model: z.draw3d.FbxModel = try z.draw3d.loadFbxModel(gpa, geno_fbx, .{});
    const finished: f64 = z.monotonicMilliseconds();
    z.draw3d.unloadFbxModel(gpa, model);
    return finished - started;
}

/// The physics the tracking stack builds both robots with: 60 Hz, z up, Newton's solver.
fn trackingPhysics() rbt.Options {
    var options: rbt.Options = .{ .timestep = 1.0 / 60.0, .gravity = vec(0, 0, -9.81), .max_contacts = 256 };
    options.solver.algorithm = .newton;
    return options;
}

/// An MJCF file's text made a model: the XML parsed, the robot read from it, the model built - the three steps every
/// robot page and the trainer take at start.
fn buildModel(gpa: Allocator, mjcf_text: []const u8) !f64 {
    const started: f64 = z.monotonicMilliseconds();
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, mjcf_text, null);
    defer document.deinit();
    var robot: z.mjcf.Robot = try z.mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var imported: z.robot_mjcf.Imported = try z.robot_mjcf.build(gpa, &robot, trackingPhysics());
    const finished: f64 = z.monotonicMilliseconds();
    imported.deinit();
    return finished - started;
}

fn buildFlex2Model(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return buildModel(gpa, flex2_xml);
}

fn buildGenoModel(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    return buildModel(gpa, geno_xml);
}

fn decodeSampleOgg(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    const started: f64 = z.monotonicMilliseconds();
    var decoder: codecs.audio.vorbis.Decoder = try .init(gpa, sample_ogg);
    defer decoder.deinit();
    const frames_per_read: usize = 4096;
    const samples: []f32 = try gpa.alloc(f32, frames_per_read * decoder.channelCount());
    defer gpa.free(samples);
    while (true) {
        const frames_read: usize = try decoder.readFrames(samples);
        const stream_has_ended: bool = frames_read == 0;
        if (stream_has_ended) {
            break;
        }
    }
    return z.monotonicMilliseconds() - started;
}

/// The get-up copied onto Geno, cut and rested on the floor - as robot_geno's baking test makes Geno's get-up clip.
fn copyGetupOntoGeno(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, geno_xml, null);
    defer document.deinit();
    var robot: z.mjcf.Robot = try z.mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var imported: z.robot_mjcf.Imported = try z.robot_mjcf.build(gpa, &robot, trackingPhysics());
    defer imported.deinit();
    const model: *const rbt.Model = &imported.model;
    var bind: robot_geno.Posed = try robot_geno.readPose(gpa, robot_geno.bind_bvh);
    defer bind.deinit(gpa);
    var probe: rbt.Data = try .init(gpa, model);
    defer probe.deinit();
    var capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, getup_bvh, null);
    defer capture.deinit();

    const started: f64 = z.monotonicMilliseconds();
    var whole: robot_dance.Clip = try robot_geno.copyClip(gpa, &imported, bind, capture);
    defer whole.deinit();
    const getup_frames: usize = @min(1080, whole.frame_count);
    var cut: robot_dance.Clip = try whole.window(0, getup_frames);
    defer cut.deinit();
    _ = robot_geno.restClipOnFloor(model, &probe, &cut, 0.001);
    return z.monotonicMilliseconds() - started;
}

/// The get-up retargeted onto humanoid_flex2 by inverse kinematics, smoothed, cut and lifted - the `flex2_getup` row's
/// bake, the work a page did at start before that clip was baked.
fn retargetGetupOntoFlex2(gpa: Allocator, f: *z.Frame) !f64 {
    _ = f;
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, flex2_xml, null);
    defer document.deinit();
    var robot: z.mjcf.Robot = try z.mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var imported: z.robot_mjcf.Imported = try z.robot_mjcf.build(gpa, &robot, trackingPhysics());
    defer imported.deinit();
    const model: *const rbt.Model = &imported.model;
    var scratch: rbt.Data = try .init(gpa, model);
    defer scratch.deinit();
    var rest: codecs.bvh.Data = try codecs.bvh.parse(gpa, geno_stance_bvh, null);
    defer rest.deinit();
    var capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, getup_bvh, null);
    defer capture.deinit();

    const started: f64 = z.monotonicMilliseconds();
    var raw: robot_dance.Clip =
        try robot_dance.retargetClip(gpa, model, imported.names, &capture, &rest, .{ .seconds = 14.5 });
    defer raw.deinit();
    var smooth: robot_dance.Clip = try raw.smoothed(model, 5.0);
    defer smooth.deinit();
    var clip: robot_dance.Clip = try smooth.window(540, 300);
    defer clip.deinit();
    _ = try z.robot_track.liftPerFrame(gpa, model, &clip, &scratch, 3.0);
    return z.monotonicMilliseconds() - started;
}

/// Every row a page pays for at start.
const page_measurements = [_]Measurement{
    .{ .label = "PNG decode - tiles (512 x 512)", .asset_bytes = tiles_png.len, .run = decodeTilesPng },
    .{ .label = "TTF -> atlas + upload - UI font, 32 px", .asset_bytes = atkinson_mono_ttf.len, .run = bakeUiFont },
    .{ .label = "glTF parse - helmet", .asset_bytes = helmet_glb.len, .run = parseHelmet },
    .{ .label = "glTF -> mesh + tangents - helmet", .asset_bytes = helmet_glb.len, .run = buildHelmetMesh },
    .{ .label = "JPEG decode - helmet base colour", .asset_bytes = helmet_glb.len, .run = decodeHelmetBaseColor },
    .{ .label = "JPEG decode - helmet metal/rough", .asset_bytes = helmet_glb.len, .run = decodeHelmetMetallic },
    .{
        .label = "JPEG decode - metal/rough, baked",
        .asset_bytes = baked_helmet_glb.len,
        .run = decodeBakedHelmetMetallic,
    },
    .{ .label = "JPEG decode - helmet normal", .asset_bytes = helmet_glb.len, .run = decodeHelmetNormal },
    .{ .label = "JPEG decode - helmet occlusion", .asset_bytes = helmet_glb.len, .run = decodeHelmetOcclusion },
    .{ .label = "JPEG decode - helmet emissive", .asset_bytes = helmet_glb.len, .run = decodeHelmetEmissive },
    .{ .label = "JPEG decode - base colour, again", .asset_bytes = helmet_glb.len, .run = decodeHelmetBaseColorAgain },
    .{ .label = "map upload - 2048 x 2048, one level", .asset_bytes = helmet_glb.len, .run = uploadHelmetMap },
    .{
        .label = "map upload - 2048 + mip chain",
        .asset_bytes = baked_helmet_glb.len,
        .run = uploadBakedHelmetMapWithMips,
    },
    .{ .label = "PBR renderer - the helmet pages'", .asset_bytes = 0, .run = makeHelmetRenderer },
    .{ .label = "glTF load, whole - Khronos's file", .asset_bytes = helmet_glb.len, .run = loadHelmetWhole },
    .{
        .label = "glTF load, whole - baked (pages)",
        .asset_bytes = baked_helmet_glb.len,
        .run = loadBakedHelmetWhole,
    },
    .{ .label = "baked take load - 20 s dance (pages)", .asset_bytes = dance_20s_take.len, .run = loadDance20sBaked },
    .{ .label = "BVH parse - get-up", .asset_bytes = getup_bvh.len, .run = parseGetup },
    .{ .label = "baked take load - get-up", .asset_bytes = getup_take.len, .run = loadGetupBaked },
    .{ .label = "BVH -> take - get-up", .asset_bytes = getup_bvh.len, .run = readGetupTake },
    .{ .label = "FBX -> skinned model - Geno", .asset_bytes = geno_fbx.len, .run = loadGenoFbx },
    .{ .label = "MJCF -> model - humanoid_flex2", .asset_bytes = flex2_xml.len, .run = buildFlex2Model },
    .{ .label = "MJCF -> model - Geno", .asset_bytes = geno_xml.len, .run = buildGenoModel },
    .{ .label = "Vorbis decode - sample.ogg, whole", .asset_bytes = sample_ogg.len, .run = decodeSampleOgg },
    .{ .label = "copy onto Geno - the get-up, 18 s", .asset_bytes = getup_bvh.len, .run = copyGetupOntoGeno },
    .{ .label = "IK retarget onto flex2 - get-up", .asset_bytes = getup_bvh.len, .run = retargetGetupOntoFlex2 },
};

/// The rows only the trainer pays for: measured where the trainer runs, natively - a page has no use for 10 MB of
/// capture, and leaving the row out leaves the bytes out of the page.
const trainer_measurements = [_]Measurement{
    .{ .label = "BVH parse - minute's dance (trainer)", .asset_bytes = minute_dance_bvh.len, .run = parseMinuteDance },
};

const runs_natively: bool = !builtin.target.cpu.arch.isWasm();
const measurements = if (runs_natively) page_measurements ++ trainer_measurements else page_measurements;

const RowOutcome = enum { waiting, measured, failed };

const Row = struct {
    outcome: RowOutcome = .waiting,
    milliseconds: f64 = 0,
    failure: []const u8 = "",
};

/// One re-encoding of the helmet's base colour: the encoder's quality and chroma.
const Reencoding = struct {
    quality: u8,
    chroma: codecs.jpeg.Chroma,
};

/// The base colour's pixels encoded and decoded again at each of these. Down one chroma's rows the decode's time rises
/// with its bytes, and carried back to no bytes it is the decoder's pixel work (the inverse DCT, the colour, the
/// upsampling, the writes); the rise is the entropy decoding. Not quite a line: a high quality's codes carry more bits
/// each, so its KB cost less (helmet_maps_plan.md's journal, Dec 20). The two chromas differ by the chroma's own
/// work.
const reencodings = [_]Reencoding{
    .{ .quality = 25, .chroma = .halved },
    .{ .quality = 50, .chroma = .halved },
    .{ .quality = 75, .chroma = .halved },
    .{ .quality = 90, .chroma = .halved },
    .{ .quality = 98, .chroma = .halved },
    .{ .quality = 25, .chroma = .full },
    .{ .quality = 75, .chroma = .full },
    .{ .quality = 98, .chroma = .full },
};

const ReencodedRow = struct {
    outcome: RowOutcome = .waiting,
    encoded_bytes: usize = 0,
    encode_milliseconds: f64 = 0,
    decode_milliseconds: f64 = 0,
    /// How far the decoded pixels lie from the source's, over R, G and B: the mean of the differences, 0 to 255.
    mean_difference: f64 = 0,
    failure: []const u8 = "",
};

/// The name a JPEG's chroma goes by: its subsampling.
fn chromaName(chroma: codecs.jpeg.Chroma) []const u8 {
    return switch (chroma) {
        .halved => "4:2:0",
        .full => "4:4:4",
    };
}

/// The base colour decoded as the pages decode it: the re-encodings' one input.
fn decodeReencodingSource(gpa: Allocator) !pbr3d.DecodedMap {
    var document: codecs.gltf.Data = try codecs.gltf.parse(gpa, helmet_glb);
    defer document.deinit();
    const material: ?codecs.gltf.Material = pbr3d.firstPrimitiveMaterial(document);
    return pbr3d.decodeMaterialMap(gpa, document, material, .base_color) orelse error.MapNotDecoded;
}

/// The mean difference of `decoded` from `source` over the colour channels, alpha left out: 0 to 255.
fn meanColourDifference(source: []const u8, decoded: []const u8) f64 {
    var total: u64 = 0;
    var pixel: usize = 0;
    while (pixel < source.len) : (pixel += 4) {
        for (0..3) |channel| {
            const source_value: i32 = source[pixel + channel];
            const decoded_value: i32 = decoded[pixel + channel];
            total += @abs(source_value - decoded_value);
        }
    }
    const samples: usize = source.len / 4 * 3;
    return _f64(total) / _f64(samples);
}

/// `source` encoded as `reencoding` says, then decoded: each timed on its own.
fn measureReencoding(
    gpa: Allocator,
    source: pbr3d.DecodedMap,
    reencoding: Reencoding,
) !ReencodedRow {
    const encode_started: f64 = z.monotonicMilliseconds();
    const encoded: []u8 = try codecs.jpeg.encode(gpa, source.pixels, source.width, source.height, .{
        .quality = reencoding.quality,
        .chroma = reencoding.chroma,
    });
    const encode_finished: f64 = z.monotonicMilliseconds();
    defer gpa.free(encoded);
    const decode_started: f64 = z.monotonicMilliseconds();
    const decoded: codecs.jpeg.Image = try codecs.jpeg.decode(gpa, encoded);
    const decode_finished: f64 = z.monotonicMilliseconds();
    defer decoded.deinit(gpa);
    return .{
        .outcome = .measured,
        .encoded_bytes = encoded.len,
        .encode_milliseconds = encode_finished - encode_started,
        .decode_milliseconds = decode_finished - decode_started,
        .mean_difference = meanColourDifference(source.pixels, decoded.pixels),
    };
}

const State = struct {
    gpa: Allocator,
    font: z.Font,
    rows: [measurements.len]Row,
    /// The row measured next; `measurements.len` once all of them are in.
    next_row: usize,
    reencoded_rows: [reencodings.len]ReencodedRow,
    /// The re-encoding measured next, once the table's rows are in; `reencodings.len` once all of them are.
    next_reencoding: usize,
    /// The base colour's pixels while the re-encodings are measured: decoded at the first, freed after the last.
    reencoding_source: ?pbr3d.DecodedMap,
    /// Frames drawn since the last row was measured: the next waits for two, so the table on screen is current and
    /// the page answers between rows.
    frames_since_last_row: u32,
    table_logged: bool,
};

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 16);
    s.* = .{
        .gpa = gpa,
        .font = font,
        .rows = @splat(.{}),
        .next_row = 0,
        .reencoded_rows = @splat(.{}),
        .next_reencoding = 0,
        .reencoding_source = null,
        .frames_since_last_row = 0,
        .table_logged = false,
    };
}

fn deinit(gpa: Allocator, s: *State) void {
    z.unloadFont(gpa, s.font);
    if (s.reencoding_source) |source| {
        source.deinit(gpa);
    }
}

fn measureTableRow(f: *z.Frame, s: *State) void {
    const measurement: Measurement = measurements[s.next_row];
    const row: *Row = &s.rows[s.next_row];
    if (measurement.run(s.gpa, f)) |milliseconds| {
        row.* = .{ .outcome = .measured, .milliseconds = milliseconds };
    } else |err| {
        row.* = .{ .outcome = .failed, .failure = @errorName(err) };
    }
    s.next_row += 1;
}

/// The next re-encoding's row: the base colour decoded before the first (outside every clock), freed after the last.
fn measureReencodedRow(s: *State) void {
    const row: *ReencodedRow = &s.reencoded_rows[s.next_reencoding];
    const reencoding: Reencoding = reencodings[s.next_reencoding];
    s.next_reencoding += 1;
    if (s.reencoding_source == null) {
        s.reencoding_source = decodeReencodingSource(s.gpa) catch |err| {
            row.* = .{ .outcome = .failed, .failure = @errorName(err) };
            return;
        };
    }
    const source: pbr3d.DecodedMap = s.reencoding_source.?;
    if (measureReencoding(s.gpa, source, reencoding)) |measured| {
        row.* = measured;
    } else |err| {
        row.* = .{ .outcome = .failed, .failure = @errorName(err) };
    }
    const reencodings_are_measured: bool = s.next_reencoding >= reencodings.len;
    if (reencodings_are_measured) {
        source.deinit(s.gpa);
        s.reencoding_source = null;
    }
}

/// Whether every row is in: the table's, then the re-encodings' below it - the heading says "done" and the log is
/// written only then.
fn everyRowIsMeasured(s: *const State) bool {
    const table_is_measured: bool = s.next_row >= measurements.len;
    const reencodings_are_measured: bool = s.next_reencoding >= reencodings.len;
    return table_is_measured and reencodings_are_measured;
}

/// One row a frame at most, two frames apart: the table's rows, then the re-encodings'.
fn measureNextRowWhenDue(f: *z.Frame, s: *State) void {
    s.frames_since_last_row += 1;
    const table_has_been_drawn: bool = s.frames_since_last_row >= 2;
    if (!table_has_been_drawn) {
        return;
    }
    const table_is_measured: bool = s.next_row >= measurements.len;
    const reencodings_are_measured: bool = s.next_reencoding >= reencodings.len;
    if (!table_is_measured) {
        measureTableRow(f, s);
    } else if (!reencodings_are_measured) {
        measureReencodedRow(s);
    } else {
        return;
    }
    s.frames_since_last_row = 0;
}

/// The table, and returns where below it the next line goes.
fn drawTable(f: *z.Frame, s: *State) f32 {
    const screen_width: f32 = f.window.widthf();
    const is_narrow: bool = screen_width < 600;
    const text_size: f32 = if (is_narrow) 11 else 14;
    const line_height: f32 = text_size * 1.5;
    const margin: f32 = 10;
    const bytes_column_x: f32 = if (is_narrow) screen_width * 0.62 else 420;
    const milliseconds_column_x: f32 = if (is_narrow) screen_width * 0.8 else 520;
    const bright: Color = .{ .r = 235, .g = 235, .b = 240, .a = 255 };
    const dim: Color = .{ .r = 140, .g = 140, .b = 150, .a = 255 };
    const bad: Color = .{ .r = 250, .g = 120, .b = 110, .a = 255 };

    var y: f32 = margin;
    const heading: []const u8 = if (everyRowIsMeasured(s)) "asset costs - done" else "asset costs - measuring...";
    f.gl.text(.{ margin, y }, heading, .{ .size = text_size * 1.2, .color = bright, .font = &s.font });
    y += line_height * 1.5;
    f.gl.text(.{ margin, y }, "what", .{ .size = text_size, .color = dim, .font = &s.font });
    f.gl.text(.{ bytes_column_x, y }, "KB", .{ .size = text_size, .color = dim, .font = &s.font });
    f.gl.text(.{ milliseconds_column_x, y }, "ms", .{ .size = text_size, .color = dim, .font = &s.font });
    y += line_height;

    for (measurements, s.rows) |measurement, row| {
        f.gl.text(.{ margin, y }, measurement.label, .{ .size = text_size, .color = bright, .font = &s.font });
        const kilobytes: f64 = _f64(measurement.asset_bytes) / 1000.0;
        f.gl.textf(.{ bytes_column_x, y }, "{d:.0}", .{kilobytes}, .{
            .size = text_size,
            .color = dim,
            .font = &s.font,
        });
        switch (row.outcome) {
            .waiting => f.gl.text(.{ milliseconds_column_x, y }, "...", .{
                .size = text_size,
                .color = dim,
                .font = &s.font,
            }),
            .measured => f.gl.textf(.{ milliseconds_column_x, y }, "{d:.1}", .{row.milliseconds}, .{
                .size = text_size,
                .color = bright,
                .font = &s.font,
            }),
            .failed => f.gl.text(.{ milliseconds_column_x, y }, row.failure, .{
                .size = text_size,
                .color = bad,
                .font = &s.font,
            }),
        }
        y += line_height;
    }
    return y;
}

/// The re-encodings' rows, from `top` down: each one's bytes, its encode's and decode's milliseconds, and how far its
/// decoded pixels lie from the source's.
fn drawReencodings(f: *z.Frame, s: *State, top: f32) void {
    const screen_width: f32 = f.window.widthf();
    const is_narrow: bool = screen_width < 600;
    const text_size: f32 = if (is_narrow) 11 else 14;
    const line_height: f32 = text_size * 1.5;
    const margin: f32 = 10;
    const bytes_column_x: f32 = if (is_narrow) screen_width * 0.34 else 150;
    const encode_column_x: f32 = if (is_narrow) screen_width * 0.5 else 240;
    const decode_column_x: f32 = if (is_narrow) screen_width * 0.68 else 340;
    const difference_column_x: f32 = if (is_narrow) screen_width * 0.86 else 440;
    const bright: Color = .{ .r = 235, .g = 235, .b = 240, .a = 255 };
    const dim: Color = .{ .r = 140, .g = 140, .b = 150, .a = 255 };
    const bad: Color = .{ .r = 250, .g = 120, .b = 110, .a = 255 };

    var y: f32 = top + line_height * 0.5;
    const heading: []const u8 = "the base colour re-encoded, decoded again";
    f.gl.text(.{ margin, y }, heading, .{ .size = text_size * 1.2, .color = bright, .font = &s.font });
    y += line_height * 1.5;
    f.gl.text(.{ margin, y }, "quality", .{ .size = text_size, .color = dim, .font = &s.font });
    f.gl.text(.{ bytes_column_x, y }, "KB", .{ .size = text_size, .color = dim, .font = &s.font });
    f.gl.text(.{ encode_column_x, y }, "enc ms", .{ .size = text_size, .color = dim, .font = &s.font });
    f.gl.text(.{ decode_column_x, y }, "dec ms", .{ .size = text_size, .color = dim, .font = &s.font });
    f.gl.text(.{ difference_column_x, y }, "diff", .{ .size = text_size, .color = dim, .font = &s.font });
    y += line_height;

    for (reencodings, s.reencoded_rows) |reencoding, row| {
        f.gl.textf(.{ margin, y }, "q{d} {s}", .{ reencoding.quality, chromaName(reencoding.chroma) }, .{
            .size = text_size,
            .color = bright,
            .font = &s.font,
        });
        switch (row.outcome) {
            .waiting => f.gl.text(.{ bytes_column_x, y }, "...", .{ .size = text_size, .color = dim, .font = &s.font }),
            .measured => {
                const kilobytes: f64 = _f64(row.encoded_bytes) / 1000.0;
                f.gl.textf(.{ bytes_column_x, y }, "{d:.0}", .{kilobytes}, .{
                    .size = text_size,
                    .color = bright,
                    .font = &s.font,
                });
                f.gl.textf(.{ encode_column_x, y }, "{d:.1}", .{row.encode_milliseconds}, .{
                    .size = text_size,
                    .color = bright,
                    .font = &s.font,
                });
                f.gl.textf(.{ decode_column_x, y }, "{d:.1}", .{row.decode_milliseconds}, .{
                    .size = text_size,
                    .color = bright,
                    .font = &s.font,
                });
                f.gl.textf(.{ difference_column_x, y }, "{d:.2}", .{row.mean_difference}, .{
                    .size = text_size,
                    .color = bright,
                    .font = &s.font,
                });
            },
            .failed => f.gl.text(.{ bytes_column_x, y }, row.failure, .{
                .size = text_size,
                .color = bad,
                .font = &s.font,
            }),
        }
        y += line_height;
    }
}

/// The table and the re-encodings, row by row, to the log - the native program's console - once every row is in.
fn logTableOnceComplete(s: *State) void {
    if (!everyRowIsMeasured(s) or s.table_logged) {
        return;
    }
    s.table_logged = true;
    for (measurements, s.rows) |measurement, row| {
        switch (row.outcome) {
            .measured => std.log.info("asset_costs: {s} | {d} bytes | {d:.2} ms", .{
                measurement.label,
                measurement.asset_bytes,
                row.milliseconds,
            }),
            .failed => std.log.info("asset_costs: {s} | {d} bytes | failed: {s}", .{
                measurement.label,
                measurement.asset_bytes,
                row.failure,
            }),
            .waiting => {},
        }
    }
    for (reencodings, s.reencoded_rows) |reencoding, row| {
        const name: []const u8 = chromaName(reencoding.chroma);
        switch (row.outcome) {
            .measured => std.log.info(
                "asset_costs: base colour re-encoded q{d} {s} | {d} bytes | encode {d:.2} ms | decode {d:.2} ms | " ++
                    "mean difference {d:.3}",
                .{
                    reencoding.quality,
                    name,
                    row.encoded_bytes,
                    row.encode_milliseconds,
                    row.decode_milliseconds,
                    row.mean_difference,
                },
            ),
            .failed => std.log.info("asset_costs: base colour re-encoded q{d} {s} | failed: {s}", .{
                reencoding.quality,
                name,
                row.failure,
            }),
            .waiting => {},
        }
    }
}

fn update(f: *z.Frame, s: *State) void {
    z.clearViewport(f, .{ .r = 24, .g = 24, .b = 30, .a = 255 });
    measureNextRowWhenDue(f, s);
    const below_table: f32 = drawTable(f, s);
    drawReencodings(f, s, below_table);
    logTableOnceComplete(s);
}

/// Descriptor-only: the runner (standalone) or a launcher drives this.
pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - asset costs",
            .width = 640,
            .height = 780,
            .scale_mode = .responsive,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
