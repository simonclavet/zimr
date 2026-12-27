//! External-check fixture: typed Zig shaders from the project's src/shaders/.
//! The pipeline compiled them to WGSL; the app embeds that and imports their IO
//! declarations, which is all a real renderer needs from the build. What
//! `configureShaded` gives it beside its row is named here once each.

const std = @import("std");
const Allocator = std.mem.Allocator;
const z = @import("zimr");
const forest_light = @import("forest_light_host");
const lit_fs_io = @import("lit_fs_io");
const shaded_options = @import("shaded_options");
const shared = @import("shared");
const trivial_vs_io = @import("trivial_vs_io.zig");
const trivial_fs_io = @import("trivial_fs_io.zig");

const lit_fs_wgsl = @embedFile("lit_fs.wgsl");
const list_points_wgsl = @embedFile("listPoints_wgsl");
const trivial_vs_wgsl = @embedFile("trivial_vs.wgsl");
const trivial_fs_wgsl = @embedFile("trivial_fs.wgsl");

comptime {
    _ = lit_fs_io;
    _ = trivial_vs_io;
    _ = trivial_fs_io;
}

const State = struct {
    logged: bool = false,
};

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    _ = gpa;
    _ = f;
    s.* = .{};
}

fn deinit(gpa: Allocator, s: *State) void {
    _ = gpa;
    _ = s;
}

fn update(f: *z.Frame, s: *State) void {
    z.clearViewport(f, shared.background);
    if (!s.logged) {
        s.logged = true;
        std.log.info("shaded: vs {d} B, fs {d} B, lit {d} B, zimr's kernel {d} B; {d} words a point; darkest {d}", .{
            trivial_vs_wgsl.len,
            trivial_fs_wgsl.len,
            lit_fs_wgsl.len,
            list_points_wgsl.len,
            forest_light.kernels.light_points.point_words,
            shaded_options.darkest,
        });
    }
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "external check - shaded",
            .width = 640,
            .height = 480,
            .scale_mode = .responsive,
        },
    },
    .init = initState,
    .deinit = deinit,
    .update = update,
};
