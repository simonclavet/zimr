// build.zig - a project that depends on zimr, built by zimr's `zig build external-check`.
//
// It exists so the package boundary is compiled by SOMETHING: zimr_template drifted
// for months as a separate repo nothing here built against (it is template/ now, built
// by `template-check`). This fixture is the exhaustive one: every way a project wires
// things into an app appears here once; the apps only have to build.
//
//   basic       zn, a shared module, a project asset, a zimr asset, engine WGSL,
//               a mesh baked at build time
//   shaded      typed Zig shaders from src/shaders/, one of which shares a file with
//               others; and by `configure` what a row cannot say: a build option, a
//               shader that reads a file of zimr's, a kernel of zimr's with its host file
//   four_ways   zimr's own example, taken from the dependency: GPU compute kernels
//               and worker job kernels beside a root that is not in this project
//   server      a program without a window, of a host module: zimr's physics and
//               network core, and a build option
//   test        a file's own tests, those of the server's module, and a job's
//   lint        zimr's linter over src/, gating `check` and every app's step
//
// `zig build shaded-headless` runs one of them without a window; that needs a Vulkan
// driver, so external-check leaves it to whoever changes it.

const std = @import("std");
const zimr = @import("zimr");

/// What the row of `shaded` cannot say. A module that imports zimr is made with `ctx`, whose engine it then shares.
fn configureShaded(
    project: *zimr.Project,
    ctx: zimr.AppContext,
    app: *std.Build.Module,
) void {
    app.addImport("shared", ctx.userModule(project.b.path("src/shared.zig")));
    const options: *std.Build.Step.Options = project.b.addOptions();
    options.addOption(f32, "darkest", 0.25);
    app.addOptions("shaded_options", options);
    ctx.addShaderDepWith(app, "lit_fs", project.shader_dir, &.{
        .{ .name = "light_points", .path = "src/gpu/forest_light_points.zig" },
    });
    ctx.wireComputeKernels(app, ctx.b, ctx.b.path("src/gpu"), &.{.{
        .basename = "forest_light_kernels",
        .host = .{ .import_name = "forest_light_host", .source = "src/forest_light.zig" },
        .entries = &.{ "listPoints", "updatePoints" },
    }});
}

pub fn build(b: *std.Build) void {
    // `.lint = .{}`: every .zig under src/, held to no rule (each is opt-in) - that the linter builds and runs
    // from the package is what is checked.
    const project: *zimr.Project = .init(b, .{ .lint = .{} });

    const shared: *std.Build.Module = project.addModule(b.path("src/shared.zig"));

    const basic: zimr.Project.AppBuild = project.addApp(.{
        .name = "basic",
        .title = "external check - basic",
        .engine_wgsl = true,
    });
    basic.module.addImport("shared", shared);
    basic.module.addAnonymousImport("hello.txt", .{ .root_source_file = b.path("assets/hello.txt") });
    basic.module.addAnonymousImport("bunny.obj", .{
        .root_source_file = project.zimrPath("assets/models/bunny/bunny.obj"),
    });
    project.bakeMesh(basic.module, project.zimrPath("assets/models/bunny/bunny.obj"), "bunny_proxy", 10, 2);

    _ = project.addApp(.{
        .name = "shaded",
        .title = "external check - shaded",
        .shaders = &.{ "trivial_vs", "trivial_fs" },
        .configure = configureShaded,
    });

    _ = project.addApp(.{
        .name = "four_ways",
        .title = "external check - four ways",
        .root_source_file = project.zimrPath("examples/four_ways/four_ways.zig"),
        .compute_kernels = &.{.{ .basename = "escape_kernel", .entries = &.{"mandel"} }},
        .job_kernels = true,
    });

    const server: *std.Build.Module = project.addHostModule(b.path("src/server.zig"), .Debug);
    const server_options: *std.Build.Step.Options = b.addOptions();
    server_options.addOption(f32, "drop_metres", 5.0);
    server.addOptions("server_options", server_options);
    project.addHostProgram("server", server);

    project.addTest(b.path("src/util.zig"));
    project.addModuleTest(server);
    _ = project.addJobKernelTest(project.zimrPath("examples/four_ways/kernels.zig"));
}
