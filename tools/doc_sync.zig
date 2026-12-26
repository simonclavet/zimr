//! doc_sync - check that the code shown in a tutorial is the code that actually ships.
//!
//! A tutorial that quotes drifted source is worse than no tutorial: it teaches a version
//! of the code that does not exist, and it is confidently wrong. This already happened
//! once - `robots.html` quoted `Inertia.translate`'s doc comment, the comment was
//! corrected in the source, and the page kept teaching the old (backwards) description
//! until a one-off script caught it. This tool is that script, made permanent.
//!
//!     zig build doc-sync
//!
//! It extracts every `<pre><code>...</code></pre>` block from an HTML file, un-escapes the
//! entities, and requires each line to appear verbatim (ignoring indentation) somewhere in
//! the paired source file.
//!
//! ESCAPE HATCHES, because not every block is a quote:
//!   * `<pre class="bad">`    - deliberately WRONG code, shown to explain a bug.
//!   * `<pre class="sketch">` - illustrative usage that is not literally in the source.
//!   * a line ending in `...` - an elision.
//!   * a comment opening with `// raylib: ` or `// ImGui: ` - the other library's line, set over ours.
//! Anything else must match, which is the point: the default is "this is real code".
//!
//! Zig rather than Python because the house rule is that tooling is Zig (the analysis and
//! codegen purge is complete). `scripts/robot_oracle.py` stays Python only because it
//! needs the MuJoCo package.

const std = @import("std");
const Io = std.Io;
const ArenaAllocator = std.heap.ArenaAllocator;
const splitScalar = std.mem.splitScalar;
const cli = @import("cli");
const Allocator = std.mem.Allocator;
const indexOf = std.mem.indexOf;
const indexOfPos = std.mem.indexOfPos;
const startsWith = std.mem.startsWith;
const endsWith = std.mem.endsWith;
const trim = std.mem.trim;
const allocPrint = std.fmt.allocPrint;
const ArrayList = std.ArrayList;
const StringHashMapUnmanaged = std.StringHashMapUnmanaged;

const File = Io.File;

/// The doc/source pairs this checks. Add a row when a tutorial starts quoting code.
/// * SEVERAL SOURCES PER DOC, because a tutorial that covers a subsystem quotes the whole
/// subsystem. A line passes if it appears in ANY of them - the alternative, one pair per
/// source, would check every block against every file and report the other file's blocks as
/// drifted.
const Pair = struct { doc: []const u8, srcs: []const []const u8 };
const pairs = [_]Pair{
    .{
        .doc = "src/notes/tutorials/robots.html",
        .srcs = &.{
            "src/robot.zig",
            "src/robot_mpc.zig",
            // The quaternion and pose helpers robot.zig and robotgpu share, and the gap a device check measures.
            "src/zimrmath.zig",
            // Part VIII, many worlds on the GPU.
            "src/robotgpu.zig",
            "src/robotgpu_host.zig",
            // The programs: which kernels each part of a decision runs, in order.
            "src/robotgpu_program.zig",
            // Its checking of the device: the probes' kernels, and the device test's energy.
            "src/gpu/robotgpu_probe.zig",
            "tools/vk_host_test.zig",
            // One device for the physics and the learner: the copy between two pipelines.
            "src/compute_host.zig",
            // The learner's side of a decision on the device: its ring and the copy into it, the books kept from
            // the device's flags, and the trainer driven on the device.
            "src/robot_latent_kit.zig",
            "src/robot_track.zig",
            "src/robot_track_resident.zig",
        },
    },
    .{
        // A character you steer: the input, the two leaders, the policy that follows, the judge and the lab, and the
        // page's own programs.
        .doc = "src/notes/tutorials/steered-character-tutorial.html",
        .srcs = &.{
            "src/steered_character_tutorial.zig",
            "src/character_input.zig",
            "src/motion_matching.zig",
            "src/motion_code.zig",
            "src/matched_character.zig",
            "src/robot_imaginer.zig",
            "src/robot_dynaflow.zig",
            "src/robot_dynaflow_learner.zig",
            "src/robot_stream.zig",
            "src/robot_course.zig",
            "src/robot_lab.zig",
            "examples/geno_lab/geno_lab.zig",
        },
    },
    .{
        // Robot motion capture: every module it explains, and (from its second chapter) the
        // compiled examples file it quotes its usage code from.
        .doc = "src/notes/tutorials/robot-mocap-tutorial.html",
        .srcs = &.{
            "src/robot_dance.zig",
            "src/robot_gym.zig",
            "src/robot_supertrack.zig",
            "src/robot_latent.zig",
            "src/robot_track.zig",
            "src/kit_mlp.zig",
            "src/robot_world.zig",
            "src/robot_supertrack.zig",
            "src/robot_geno.zig",
            "src/robot_latent_kit.zig",
            "src/robot_latent_kit_tests.zig",
            "src/robot_track_resident.zig",
            "src/robot_track_resident_tests.zig",
            "src/robot_policy.zig",
            "src/robot_ppo_track.zig",
            "examples/getup_train/getup_train.zig",
            "src/robot_maximal.zig",
            "src/gpu/zn_mlp.zig",
            "src/compute_host.zig",
            "src/robot.zig",
            "src/codecs.zig",
            "src/robot_mocap_tutorial.zig",
            "src/zimrphysics.zig",
            "examples/cartpole_duel/cartpole_duel.zig",
            "tools/lafan_db.zig",
            // Sources the page's folds name, which the list had not yet followed.
            "src/robot_lab.zig",
            "src/robot_bmpc_dance.zig",
            "src/robot_bmpc_kit.zig",
            "examples/geno_ppo/geno_ppo.zig",
            // The quaternion helpers robot.zig re-exports (`rotateQuatByAngularVel`, `twoAxis`, `fromTwoAxis`).
            "src/zimrmath.zig",
            "tools/geno_trainer.zig",
            // The simulator's gradient as a teacher on the CPU's fleet (11.18): its window, clip and targets.
            "src/robot_track_gradient.zig",
            // What a run left alone for hours asks of the computer (`optOutOfPowerThrottling`, the console's mode).
            "src/native_os.zig",
            // The kinematic flow: the pose and its statistics, the flow on the kit.
            "src/character_flow.zig",
            "src/character_flow_kit.zig",
            // The device's ways (`beginWorldWay`), which the ways' section folds.
            "src/robotgpu.zig",
            // The ways in a replan on the device (`PlannerWays`, `WayStand`, the replan's steps).
            "src/robotgpu_host.zig",
            // The flow's judge, whose reading of an asked state the states' section folds (`judgeStretch`, KL4).
            "tools/flow_judge.zig",
        },
    },
    .{
        // The landing page (src/notes/readmev2_plan.md, D5): each section's snippet is real code, from the example
        // running beside it or the engine function it shows. One file per demo quoted.
        .doc = "src/web/readme.html",
        .srcs = &.{
            "examples/helmet_sw/helmet_sw.zig",
            // One Mandelbrot shader on the CPU, on the GPU and at comptime: its loop, and its three callers.
            "examples/mandelbrot_fs.zig",
            "examples/mandel_sidebyside/mandel_sidebyside.zig",
            "examples/hello_world/hello_world.zig",
            "examples/fractal_tree/fractal_tree.zig",
            "examples/bone_socket/bone_socket.zig",
            // The parametric shapes shapes_gallery shows: the Klein bottle's function.
            "src/draw3d.zig",
            "examples/mandel_julia_fs.zig",
            // The path tracer rt_sidebyside runs on the CPU, on the GPU and at comptime: its shader's bounce loop.
            "examples/rt_fs.zig",
            // The Embree port, zimr_raytracer_v2: its kernels' `dispatchTrace`, which picks a specialized trace.
            "src/gpu/rt_kernels.zig",
            "examples/ui_full_showcase/ui_full_showcase.zig",
            "examples/physics_sidebyside/physics_sidebyside.zig",
            // The first-person demo's hand: the speed it gives a held cube (`Hand.carry`).
            "examples/fps_playground/fps_playground.zig",
            "examples/fluid_sort/sort_kernels.zig",
            "examples/particle_life/life_rules.zig",
            "examples/quadruped/quadruped.zig",
            "examples/geno_dance/geno_dance.zig",
            // The controller motion_matching steers: its search, and what a step does with it (`Controller.searchNow`).
            "src/motion_matching.zig",
            "examples/zimrnum_fit/kernels.zig",
            "examples/zimrnum_flow/exact.zig",
            "examples/magic_isomorphic_keyboard/magic_isomorphic_keyboard.zig",
            "src/shaders/cel_fs.zig",
            "examples/four_ways/escape.zig",
            "examples/four_ways/four_ways.zig",
            "examples/plot_demo/plot_demo.zig",
            "examples/zimrphysics2d_demo/scenes.zig",
            "examples/mpc_cartpole/mpc_cartpole.zig",
            // The Go search the puzzles hero plays by (section 7, `runIteration`).
            "examples/goban/goban.zig",
            // Under the hood: the page's own script, the math library, a rule of the linter's, the entity store.
            "src/web/demo_loader.zig",
            "src/zimrmath.zig",
            "tools/zimrlint.zig",
            "examples/ecs_solar_system/ecs_solar_system.zig",
            // The last section, building zimr and a project of your own: a machine's setup and smoke check
            // (AGENTS.md), and the starter project's commands, dependency and build function (template/).
            "AGENTS.md",
            "template/README.md",
            "template/build.zig.zon",
            "template/build.zig",
        },
    },
    .{
        .doc = "src/notes/tutorials/particle-life-tutorial.html",
        .srcs = &.{
            "src/kompute.zig",
            "src/fastest_clock.zig",
            "src/fixed_clock.zig",
            "src/draw3d.zig",
            "src/zimrmath.zig",
            "src/light_canvas.zig",
            "src/shaders/light_shrink_fs.zig",
            "src/shaders/light_spread_fs.zig",
            "src/shaders/light_show_fs.zig",
            "examples/particle_life/life_kernels.zig",
            "examples/particle_life/life_kernels_3d.zig",
            "examples/particle_life/life_kernels_tests.zig",
            "examples/particle_life/life_panel.zig",
            "examples/particle_life/life_rules.zig",
            "examples/particle_life/life_search.zig",
            "examples/particle_life/life_settings.zig",
            "examples/particle_life/life_settings_3d.zig",
            "examples/particle_life/particle_life.zig",
            "examples/particle_life/shaders/life_light_vs.zig",
            "examples/particle_life/shaders/life_light_vs_io.zig",
            "examples/particle_life/shaders/life_light_fs.zig",
            "examples/particle_life_3d/particle_life_3d.zig",
            "examples/particle_life_3d/shaders/life_ball_vs.zig",
            "examples/particle_life_3d/shaders/life_ball_fs.zig",
            "examples/fluid_sort/sort_kernels.zig",
        },
    },
    .{
        .doc = "src/notes/tutorials/raytracer-v2-tutorial.html",
        .srcs = &.{
            "src/bvtree.zig",
            "src/gpu/rt_kernels.zig",
            "src/raytracer.zig",
            "src/raytracer_world.zig",
            "src/raytracer_lights.zig",
            "src/raytracer_view.zig",
            "src/kompute.zig",
            "examples/zimr_raytracer_v2/zimr_raytracer_v2.zig",
            "examples/zimr_raytracer_v2/panels.zig",
            "examples/zimr_raytracer_v2/two_level_scene.zig",
            "examples/zimr_raytracer_v2/toy_box.zig",
            "examples/zimr_raytracer_v2/torchlit_house.zig",
            "examples/zimr_raytracer_v2/convex_pieces.zig",
            "src/draw3d.zig",
            "src/zimrmath.zig",
            "src/shaders/compute_image_vs.zig",
            "src/shaders/compute_image_fs.zig",
        },
    },
    .{
        .doc = "src/notes/tutorials/cubyz-voxel-tutorial.html",
        .srcs = &.{
            "examples/cubyz/voxel.zig",
            "examples/cubyz/items.zig",
            "examples/cubyz/noise.zig",
            "examples/cubyz/landmarks.zig",
            "examples/cubyz/terrain.zig",
            "examples/cubyz/caves.zig",
            "examples/cubyz/flora.zig",
            "examples/cubyz/column_kernel.zig",
            "examples/cubyz/world_sim.zig",
            "examples/cubyz/streaming.zig",
            "examples/cubyz/land.zig",
            "examples/cubyz/trailhead.zig",
            "examples/cubyz/saved_player.zig",
            "examples/cubyz/save_queue.zig",
            "examples/cubyz/world_list.zig",
            "examples/cubyz/player_names.zig",
            "examples/cubyz/felling.zig",
            "examples/cubyz/hands.zig",
            "examples/cubyz/needs.zig",
            "examples/cubyz/net_protocol.zig",
            "examples/cubyz/meshing.zig",
            "examples/cubyz/kernels.zig",
            "examples/cubyz/physics.zig",
            "examples/cubyz/thing_kinds.zig",
            "examples/cubyz/things.zig",
            "examples/cubyz/building.zig",
            "examples/cubyz/bag.zig",
            "examples/cubyz/buttons.zig",
            "examples/cubyz/camera.zig",
            "examples/cubyz/hiker.zig",
            "examples/cubyz/hiker_outline.zig",
            "examples/cubyz/entities_fx.zig",
            "examples/cubyz/backcountry.zig",
            "examples/cubyz/wilderness_audio.zig",
            "examples/cubyz/cubyz_compute.zig",
            "examples/cubyz/renderer.zig",
            "examples/cubyz/bounced_light.zig",
            "examples/cubyz/bounced_light_land.zig",
            "examples/cubyz/bounced_light_sources.zig",
            "examples/cubyz/shadow_casters.zig",
            "examples/cubyz/land_draws.zig",
            "examples/cubyz/eye_adaptation.zig",
            "examples/cubyz/game_ui.zig",
            "examples/cubyz/shaders/menu_background_fs.zig",
            "examples/cubyz/shaders/chunk_opaque_vs.zig",
            "examples/cubyz/shaders/chunk_opaque_fs.zig",
            "examples/cubyz/shaders/land_shader.zig",
            "examples/cubyz/shaders/bounced_light.zig",
            "examples/cubyz/shaders/thing_shadow.zig",
            "src/gpu/forest_light_points.zig",
            "examples/cubyz/shaders/distance_fog.zig",
            "examples/cubyz/texture_levels.zig",
            "examples/cubyz/shaders/crisp_texels.zig",
            "examples/cubyz/shaders/closed_seams.zig",
            "examples/cubyz/shaders/chunk_transparent_dual_fs.zig",
            "examples/cubyz/shaders/chunk_transparent_alpha_fs.zig",
            "examples/cubyz/shaders/entity_box_vs.zig",
            "examples/cubyz/shaders/entity_box_fs.zig",
            "examples/cubyz/shaders/entity_shader.zig",
            "examples/cubyz/shaders/hdr_bloom_bright_fs.zig",
            "examples/cubyz/shaders/hdr_bloom_blur_fs.zig",
            "examples/cubyz/shaders/god_rays_fs.zig",
            "examples/cubyz/shaders/hdr_composite_fs.zig",
            "examples/cubyz/shaders/hiker_capsule_vs.zig",
            "examples/cubyz/shaders/hiker_mask_fs.zig",
            "examples/cubyz/shaders/hiker_outline_fs.zig",
            "examples/cubyz/shaders/sky_dome_fs.zig",
            "examples/cubyz/shaders/block_selection_fs.zig",
            "examples/cubyz/cubyz.zig",
            "src/net_core.zig",
            "src/codecs.zig",
            "src/gpu_abi.zig",
            "src/wgpu.zig",
            "src/wgpu_vulkan.zig",
            "src/wgpu_app.zig",
            "src/ui.zig",
            "src/shader_interface.zig",
            "src/spv2wgsl.zig",
            "src/x11.zig",
            "src/alsa.zig",
            "src/zimrphysics.zig",
            "src/web.zig",
            "src/bridge.zig",
            "src/jobs.zig",
        },
    },
    .{
        // GPU compute course: kompute, compute_host, 2D fluid_sort, and 3D Clavet fluid + moving-box voxel rafting.
        .doc = "src/notes/tutorials/gpu-compute-tutorial.html",
        .srcs = &.{
            "src/kompute.zig",
            "src/compute_host.zig",
            "src/gpu/robotgpu_probe.zig",
            "src/profiler.zig",
            "src/spv_vulkan.zig",
            "src/wgpu_vulkan.zig",
            "src/zimrmath.zig",
            "examples/compute_smoke/double_it.zig",
            "examples/fluid_sort/sort_kernels.zig",
            "examples/fluid_3d/fluid_3d_kernels.zig",
            "examples/fluid_3d/fluid_3d_settings.zig",
            "examples/fluid_3d/shaders/fluid_drop_fs.zig",
        },
    },
};

/// Replace the HTML entities a code block can legally contain. Deliberately not a general
/// un-escaper: if a block needs anything more exotic, that is worth noticing by hand.
fn unescape(gpa: Allocator, html: []const u8) ![]u8 {
    var out: ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var i: usize = 0;
    while (i < html.len) {
        if (html[i] == '&') {
            const rest: []const u8 = html[i..];
            const subs = [_]struct { from: []const u8, to: u8 }{
                .{ .from = "&amp;", .to = '&' },
                .{ .from = "&lt;", .to = '<' },
                .{ .from = "&gt;", .to = '>' },
                .{ .from = "&quot;", .to = '"' },
                .{ .from = "&#39;", .to = '\'' },
            };
            var matched: bool = false;
            for (subs) |sub| {
                if (startsWith(u8, rest, sub.from)) {
                    try out.append(gpa, sub.to);
                    i += sub.from.len;
                    matched = true;
                    break;
                }
            }
            if (matched) {
                continue;
            }
        }
        try out.append(gpa, html[i]);
        i += 1;
    }
    return out.toOwnedSlice(gpa);
}

/// Whether `line` is a comment showing another library's line over ours, for a reader who comes from it: such a line is
/// in none of our sources.
fn quotesAnotherLibrary(line: []const u8) bool {
    return startsWith(u8, line, "// raylib: ") or startsWith(u8, line, "// ImGui: ");
}

/// A `<pre ...>` opening tag carries a class that exempts the block from checking.
fn isExempt(open_tag: []const u8) bool {
    return indexOf(u8, open_tag, "class=\"bad\"") != null or
        indexOf(u8, open_tag, "class=\"sketch\"") != null;
}

const Report = struct { checked: u32, drifted: u32, exempt: u32 };

fn checkPair(gpa: Allocator, io: Io, pair: Pair) !Report {
    const limit: Io.Limit = .limited(64 * 1024 * 1024);
    const doc: []u8 = try Io.Dir.cwd().readFileAlloc(io, pair.doc, gpa, limit);
    defer gpa.free(doc);
    // The sources' texts, which `source_lines` points into.
    var sources: ArrayList([]u8) = .empty;
    defer {
        for (sources.items) |text| {
            gpa.free(text);
        }
        sources.deinit(gpa);
    }
    // Every line of every source, trimmed, in one set: a quoted line passes when it is one of them - a whole line,
    // indentation ignored. Line granularity is the right unit: it survives reflowing and reordering, and it still
    // catches every edit to the code itself. (Scanning every source for every quoted line, until Nov 22, was
    // quadratic - some 3 billion line compares a run, in Debug, for the two tutorials of that day.)
    var source_lines: StringHashMapUnmanaged(void) = .empty;
    defer source_lines.deinit(gpa);
    for (pair.srcs) |path| {
        const text: []u8 = try Io.Dir.cwd().readFileAlloc(io, path, gpa, limit);
        try sources.append(gpa, text);
        var text_lines = splitScalar(u8, text, '\n');
        while (text_lines.next()) |text_line| {
            try source_lines.put(gpa, trim(u8, text_line, " \t\r"), {});
        }
    }

    var rep: Report = .{ .checked = 0, .drifted = 0, .exempt = 0 };
    var scan: usize = 0;
    while (indexOfPos(u8, doc, scan, "<pre")) |open| {
        const tag_end: usize = indexOfPos(u8, doc, open, ">") orelse break;
        const body_start: usize = tag_end + 1;
        const close: usize = indexOfPos(u8, doc, body_start, "</pre>") orelse break;
        scan = close + "</pre>".len;

        if (isExempt(doc[open..tag_end])) {
            rep.exempt += 1;
            continue;
        }

        // Strip the inner <code> wrapper if present.  It now usually carries a
        // language class (`<code class="zig">`) so docfmt highlights it at build
        // time, so skip to the tag's `>` rather than matching a fixed opener -
        // matching `<code>` exactly made every classed block read as drifted.
        var body: []const u8 = doc[body_start..close];
        if (startsWith(u8, body, "<code")) {
            if (indexOf(u8, body, ">")) |gt| {
                body = body[gt + 1 ..];
            }
        }
        if (endsWith(u8, body, "</code>")) {
            body = body[0 .. body.len - "</code>".len];
        }

        const plain: []u8 = try unescape(gpa, body);
        defer gpa.free(plain);

        var lines = splitScalar(u8, plain, '\n');
        while (lines.next()) |raw| {
            const line: []const u8 = trim(u8, raw, " \t\r");
            if (line.len == 0 or endsWith(u8, line, "...") or quotesAnotherLibrary(line)) {
                continue;
            }
            rep.checked += 1;
            const found: bool = source_lines.contains(line);
            if (!found) {
                rep.drifted += 1;
                const msg: []u8 = try allocPrint(
                    gpa,
                    "{s}: line not found in any source:\n    {s}\n",
                    .{ pair.doc, line },
                );
                defer gpa.free(msg);
                try File.stderr().writeStreamingAll(io, msg);
            }
        }
    }
    return rep;
}

test "doc_sync: only a comment naming the other library is let through" {
    const expect = std.testing.expect;
    try expect(quotesAnotherLibrary("// raylib: float dt = GetFrameTime();"));
    try expect(quotesAnotherLibrary("// ImGui: ImGui::SameLine();"));
    try expect(!quotesAnotherLibrary("// raylib's own example"));
    try expect(!quotesAnotherLibrary("const dt: f32 = f.time.delta_time; // raylib: GetFrameTime()"));
}

/// The command line (std's cli, `src/command_line.zig`): none - but the parser still gives it `--help` and refuses
/// an argument it would otherwise ignore.
const NoArgs = struct {};

const doc_sync_cli: cli.Config(NoArgs) = .{
    .prog = "doc_sync",
    .description = "Checks that the code a tutorial shows is the code that actually ships.",
};

pub fn main(init: std.process.Init) !void {
    _ = cli.args(&init, NoArgs, doc_sync_cli);
    var arena: ArenaAllocator = .init(init.gpa);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();

    var failed: bool = false;
    for (pairs) |pair| {
        const rep: Report = try checkPair(gpa, init.io, pair);
        const msg: []u8 = try allocPrint(
            gpa,
            "{s}: {d} lines checked, {d} exempt block(s), {d} drifted\n",
            .{ pair.doc, rep.checked, rep.exempt, rep.drifted },
        );
        try File.stdout().writeStreamingAll(init.io, msg);
        if (rep.drifted > 0) {
            failed = true;
        }
    }
    if (failed) {
        const tail: []const u8 =
            "doc-sync FAILED: the tutorial teaches code that no longer exists.\n" ++
            "Fix the doc, or mark the block <pre class=\"sketch\"> if it is illustrative.\n";
        try File.stderr().writeStreamingAll(init.io, tail);
        std.process.exit(1);
    }
}
