//! bake_model - a glTF binary (.glb) baked with its images made smaller, for the asset pipeline
//! (src/asset_pipeline.zig; helmet_maps_plan.md, M2).
//!
//!     bake_model <model.glb> <out.glb> <options>
//!
//! The options are the row's, as the asset table gives them - `map_edge=<texels> quality=<1 to 100>` - and the same
//! text the asset corpus hashes. Every image longer than the edge is halved until it fits and written again
//! (`codecs.gltf.bakeImages`): a base colour's JPEG with its chroma halved, every other JPEG with it full - an
//! emissive map's thin lights keep their colour - and a PNG as PNG. A progressive JPEG is made baseline whatever its
//! size. The rest of the file is as it was.
//!
//! Before writing, the bake is read back (`codecs.gltf.parse`) and held to the model: the same views, accessors and
//! images, every view no image is in the same bytes, every image within the edge and every JPEG baseline - a model this
//! writes is its source with smaller maps, or it is not written.

const std = @import("std");
const cli = @import("cli");
const codecs = @import("codecs");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const eql = std.mem.eql;
const metaEql = std.meta.eql;
const startsWith = std.mem.startsWith;
const tokenizeScalar = std.mem.tokenizeScalar;
const TokenIterator = std.mem.TokenIterator;
const parseInt = std.fmt.parseInt;
const gltf = codecs.gltf;
const jpeg = codecs.jpeg;
const png = codecs.png;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;

/// The row's options, `map_edge=<texels> quality=<1 to 100>`, in either order - an option given twice keeps its
/// last value - and the edge must be given.
fn parseBake(options: []const u8) !gltf.ImageBake {
    var bake: gltf.ImageBake = .{ .map_edge = 0 };
    var tokens: TokenIterator(u8, .scalar) = tokenizeScalar(u8, options, ' ');
    while (tokens.next()) |token| {
        if (startsWith(u8, token, "map_edge=")) {
            bake.map_edge = try parseInt(u32, token["map_edge=".len..], 10);
        } else if (startsWith(u8, token, "quality=")) {
            bake.quality = try parseInt(u8, token["quality=".len..], 10);
        } else {
            return error.UnknownModelOption;
        }
    }
    const has_map_edge: bool = bake.map_edge > 0;
    if (!has_map_edge) {
        return error.MapEdgeMissing;
    }
    return bake;
}

/// A view's bytes in `bin`.
fn viewBytes(bin: []const u8, view: gltf.BufferView) []const u8 {
    return bin[view.byte_offset..][0..view.byte_length];
}

/// Whether `bytes`, a JPEG or (`is_png`) a PNG, decodes within `map_edge` - and, a JPEG, is baseline.
fn imageFits(
    gpa: Allocator,
    bytes: []const u8,
    is_png: bool,
    map_edge: u32,
) !bool {
    if (is_png) {
        const decoded: png.Image = try png.decode(gpa, bytes);
        defer decoded.deinit(gpa);
        return @max(decoded.width, decoded.height) <= map_edge;
    }
    if (jpeg.isProgressive(bytes)) {
        return false;
    }
    const decoded: jpeg.Image = try jpeg.decode(gpa, bytes);
    defer decoded.deinit(gpa);
    return @max(decoded.width, decoded.height) <= map_edge;
}

/// Whether `baked` is `source` with smaller maps: the same views, accessors and images, every view of the BIN that no
/// image is in the same bytes, and every JPEG or PNG image within `bake.map_edge`, a JPEG baseline.
fn isSourceWithSmallerMaps(
    gpa: Allocator,
    source: gltf.Data,
    baked: gltf.Data,
    bake: gltf.ImageBake,
) !bool {
    const same_shape: bool = source.buffer_views.len == baked.buffer_views.len and
        source.accessors.len == baked.accessors.len and source.images.len == baked.images.len and
        source.buffers.len > 0 and baked.buffers.len > 0;
    if (!same_shape) {
        return false;
    }
    const source_bin: []const u8 = source.buffers[0].data orelse return false;
    const baked_bin: []const u8 = baked.buffers[0].data orelse return false;
    const holds_image: []bool = try gpa.alloc(bool, baked.buffer_views.len);
    defer gpa.free(holds_image);
    @memset(holds_image, false);
    for (baked.images) |image| {
        const view_index: u32 = image.buffer_view orelse continue;
        if (view_index >= holds_image.len) {
            return false;
        }
        holds_image[view_index] = true;
    }
    for (source.buffer_views, baked.buffer_views, holds_image) |source_view, baked_view, view_holds_image| {
        const is_bin_view_without_image: bool = source_view.buffer == 0 and !view_holds_image;
        if (!is_bin_view_without_image) {
            continue;
        }
        const same_view: bool = metaEql(source_view.byte_stride, baked_view.byte_stride) and
            metaEql(source_view.target, baked_view.target) and
            eql(u8, viewBytes(source_bin, source_view), viewBytes(baked_bin, baked_view));
        if (!same_view) {
            return false;
        }
    }
    for (baked.images) |image| {
        const view_index: u32 = image.buffer_view orelse continue;
        const mime_type: []const u8 = image.mime_type orelse "";
        const is_png: bool = eql(u8, mime_type, "image/png");
        const bytes: []const u8 = viewBytes(baked_bin, baked.buffer_views[view_index]);
        const is_jpeg: bool = jpeg.isJpeg(bytes);
        if (!is_png and !is_jpeg) {
            continue;
        }
        if (!try imageFits(gpa, bytes, is_png, bake.map_edge)) {
            return false;
        }
    }
    return true;
}

/// The command line (`src/command_line.zig`).
const BakeArgs = struct {
    input: []const u8,
    output: []const u8,
    options: []const u8,
};

const bake_cli: cli.Config(BakeArgs) = .{
    .prog = "bake_model",
    .description = "Bakes a glTF binary with its images made smaller for the asset pipeline.",
    .args = .{
        .input = .{ .description = "the .glb model" },
        .output = .{ .description = "the .glb to write" },
        .options = .{ .description = "the row's options: map_edge=<texels> quality=<1 to 100>" },
    },
};

pub fn main(init: std.process.Init) !void {
    const gpa: Allocator = init.gpa;
    const io: Io = init.io;
    const args: BakeArgs = cli.args(&init, BakeArgs, bake_cli);
    const cwd: Io.Dir = .cwd();

    const bake: gltf.ImageBake = try parseBake(args.options);
    const source_bytes: []const u8 = try cwd.readFileAlloc(io, args.input, gpa, .unlimited);
    defer gpa.free(source_bytes);
    const baked_bytes: []u8 = try gltf.bakeImages(gpa, source_bytes, bake);
    defer gpa.free(baked_bytes);
    var source: gltf.Data = try gltf.parse(gpa, source_bytes);
    defer source.deinit();
    var baked: gltf.Data = try gltf.parse(gpa, baked_bytes);
    defer baked.deinit();
    if (!try isSourceWithSmallerMaps(gpa, source, baked, bake)) {
        return error.BakeIsNotTheModelWithSmallerMaps;
    }
    try cwd.writeFile(io, .{ .sub_path = args.output, .data = baked_bytes });
}

test "parseBake: the edge and the quality in either order, the edge required, nothing else" {
    const both: gltf.ImageBake = try parseBake("map_edge=1024 quality=85");
    try expectEqual(@as(u32, 1024), both.map_edge);
    try expectEqual(@as(u8, 85), both.quality);
    const reversed: gltf.ImageBake = try parseBake("quality=70 map_edge=512");
    try expectEqual(@as(u32, 512), reversed.map_edge);
    const edge_only: gltf.ImageBake = try parseBake("map_edge=256");
    try expectEqual(@as(u8, 90), edge_only.quality);
    try expectError(error.MapEdgeMissing, parseBake("quality=90"));
    try expectError(error.UnknownModelOption, parseBake("map_edge=1024 mips=true"));
}
