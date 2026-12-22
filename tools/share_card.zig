//! share_card - the picture a link to zimr shows in a chat (`og:image`): twelve of the gallery's thumbnails over the
//! name, drawn by zimr itself - its PNG decoder, its image drawing, its `Canvas` - with no GPU.
//!
//! Usage: `zig build share-card`, from the repository's root, after `zig build gallery-shots` has made the thumbnails
//! (zig-out/gallery_shots). It writes src/notes/share_card.png.

const std = @import("std");
const Io = std.Io;
const ArenaAllocator = std.heap.ArenaAllocator;
const Allocator = std.mem.Allocator;
const allocPrint = std.fmt.allocPrint;
const cli = @import("cli");
const z = @import("zimr");
const zm = @import("zm");

const Canvas = z.Canvas;
const Color = zm.Color;
const Vec2 = zm.Vec2;
const _f32 = zm._f32;
const splat2 = zm.splat2;

/// The size every site's preview takes: 1.91 to 1.
const card_width: i32 = 1200;
const card_height: i32 = 630;
const columns: usize = 4;
/// A thumbnail is 16 by 9, and four fill the card's width.
const cell: Vec2 = .{ 300.0, 169.0 };
const gap: f32 = 4.0;
const out_path: []const u8 = "src/notes/share_card.png";

/// What the card shows, row by row.
const demos = [_][]const u8{
    "zimr_raytracer_v2",
    "helmet_sw",
    "fluid_sort",
    "mandel_sidebyside",
    "geno_mirror",
    "audio_scale_star_hands",
    "julia_gallery",
    "ui_full_showcase",
    "zimrphysics_demo",
    "quadruped",
    "plot3d_demo",
    "cel_shading",
};

const paper: Color = .{ .r = 10, .g = 10, .b = 10, .a = 255 };
const ink: Color = .{ .r = 255, .g = 255, .b = 255, .a = 255 };
const quiet_ink: Color = .{ .r = 154, .g = 160, .b = 168, .a = 255 };

/// The command line (std's cli, `src/command_line.zig`): none - but the parser still gives it `--help` and refuses
/// an argument it would otherwise ignore.
const NoArgs = struct {};

const share_card_cli: cli.Config(NoArgs) = .{
    .prog = "zig build share-card",
    .description = "Draws the picture a link to zimr shows in a chat: src/notes/share_card.png.",
};

/// Draws the thumbnail of `demo` into the cell at `corner`: its middle, cut to the cell's shape.
fn drawThumbnail(
    gpa: Allocator,
    io: Io,
    canvas: *Canvas,
    demo: []const u8,
    corner: Vec2,
) !void {
    const path: []const u8 = try allocPrint(gpa, "zig-out/gallery_shots/{s}.png", .{demo});
    const bytes: []u8 = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
    const decoded: z.codecs.png.Image = try z.codecs.png.decode(gpa, bytes);
    const thumbnail: z.Sprite = try .fromImage(gpa, .{
        .data = decoded.pixels.ptr,
        .width = @intCast(decoded.width),
        .height = @intCast(decoded.height),
        .mipmaps = 1,
        .format = @backingInt(z.PixelFormat.uncompressed_r8g8b8a8),
    });
    const full: Vec2 = .{ _f32(decoded.width), _f32(decoded.height) };
    const size: Vec2 = cell - splat2(gap);
    const shown: Vec2 = size / splat2(@max(size[0] / full[0], size[1] / full[1]));
    const cut: Vec2 = (full - shown) / splat2(2.0);
    canvas.image(
        .{ .x = corner[0], .y = corner[1], .width = size[0], .height = size[1] },
        thumbnail,
        .{ .source = .{ .x = cut[0], .y = cut[1], .width = shown[0], .height = shown[1] } },
    );
}

pub fn main(init: std.process.Init) !void {
    _ = cli.args(&init, NoArgs, share_card_cli);
    var arena: ArenaAllocator = .init(init.gpa);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();
    const io: Io = init.io;

    const options: Canvas.Options = .{ .ss = 2, .background = paper, .font_atlas_size = 128 };
    var canvas: Canvas = try .init(gpa, card_width, card_height, options);
    try canvas.useFont(@embedFile("atkinson_mono_ttf"));
    for (demos, 0..) |demo, index| {
        const place: Vec2 = .{ _f32(index % columns), _f32(index / columns) };
        try drawThumbnail(gpa, io, &canvas, demo, place * cell + splat2(gap / 2.0));
    }
    const top: f32 = _f32(demos.len / columns) * cell[1] + 10.0;
    canvas.text(.{ 28.0, top }, "zimr", .{ .size = 84, .color = ink });
    const first_line: []const u8 = "graphics, UI, physics, robots and neural networks";
    canvas.text(.{ 270.0, top + 12.0 }, first_line, .{ .size = 27, .color = ink });
    const second_line: []const u8 = "all in Zig, shaders included - live in your browser";
    canvas.text(.{ 270.0, top + 50.0 }, second_line, .{ .size = 27, .color = quiet_ink });
    try canvas.savePng(io, out_path);
}
