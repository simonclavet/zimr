//! fluid_3d - 3D particle fluid simulation on the GPU and CPU from one source: Clavet, Beaudoin & Poulin (2005)
//! double density relaxation + linear/quadratic viscosity, running in both a fixed 3D glass tank (Dam Break, Double
//! Wave, Water Drop, Zero-G Orb) and a sliding moving box down a 3D voxel river canyon with a 2-way GPU-coupled
//! floating wooden raft (`river_rapids` - proving coarse 60 fps phone-ready rafting for Outfirst Trails).
//!
//! Controls:
//!   Left-drag / 1 finger : orbit camera          Wheel / pinch : zoom         Right-drag / 2 fingers : pan
//!   Shift + Left-drag    : push/stir water       1..5 : scenario              M : cycle material
//!   W A S D / Arrows     : paddle & steer raft   B : toggle raft              V : vortex   K : wave maker
//!   Space : pause        R : reset               H : hide/show UI             T : log GPU kernel timings
const std = @import("std");
const Allocator = std.mem.Allocator;
const z = @import("zimr");
const Ui = z.ui_real.Ui;
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Color = zm.Color;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const cross = zm.cross;
const dot3 = zm.dot3;
const isNan = zm.isNan;
const length3 = zm.length3;
const normalize3 = zm.normalize3;
const pi = zm.pi;
const splat = zm.splat;
const tanTurns = zm.tanTurns;
const fk = @import("fluid_3d_kernels.zig");
const fs = @import("fluid_3d_settings.zig");
const Settings = fs.Settings;
const Scenario = fs.Scenario;
const Material = fs.Material;

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

const Pipe = z.Compute(fk);
/// Each compute kernel's compiled program from `fluid_3d_kernels.zig`.
const kernel_programs: [fk.kernels.len]Pipe.KernelWgsl = blk: {
    var programs: [fk.kernels.len]Pipe.KernelWgsl = undefined;
    for (fk.kernels, &programs) |name, *program| {
        program.* = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
    }
    break :blk programs;
};

const shader_math = @import("shaders/fluid_shader_math.zig");
const bg_io = @import("shaders/fluid_bg_fs_io.zig");
const drop_io = @import("shaders/fluid_drop_vs_io.zig");
const SceneDrawer = z.DrawStorage(bg_io);
const DropDrawer = z.DrawStorage(drop_io);

// Comptime proof that the shader geometry/SDF constants cannot drift from `fluid_3d_kernels.zig`.
comptime {
    if (shader_math.raft_slot != fk.raft_slot) {
        @compileError("raft_slot mismatch");
    }
    if (shader_math.voxel_cols != fk.voxel_dims.columns) {
        @compileError("voxel_cols mismatch");
    }
    if (shader_math.voxel_rows != fk.voxel_dims.rows) {
        @compileError("voxel_rows mismatch");
    }
    if (shader_math.voxel_layers != fk.voxel_dims.layers) {
        @compileError("voxel_layers mismatch");
    }
    if (shader_math.voxel_base_word != fk.voxel_base_word) {
        @compileError("voxel_base_word mismatch");
    }
    if (shader_math.voxel_max_dist != fk.voxel_max_dist) {
        @compileError("voxel_max_dist mismatch");
    }
}

/// World unit direction toward the sun (high afternoon angle from front-right).
const sun_world: Vec = normalize3(.{ 0.45, 0.78, 0.43, 0 });
/// Vertical field of view in degrees.
const view_angle: f32 = 46;

const Tab = enum { play, fluid, forces, look, more };

const bar_color: Color = .{ .r = 32, .g = 48, .b = 72, .a = 232 };
const bright_color: Color = .{ .r = 24, .g = 112, .b = 224, .a = 244 };
const plate_color: Color = .{ .r = 8, .g = 12, .b = 20, .a = 185 };
const page_button_room: f32 = 66;

/// Live diagnostics read back asynchronously when the `more` tab is open.
const Report = struct {
    mean_density: f32 = 0,
    mean_near: f32 = 0,
    mean_neighbors: f32 = 0,
    mean_speed: f32 = 0,
    foam_share: f32 = 0,
    raft_y: f32 = 0,
    raft_submerged: f32 = 0,
    fullest_cell: u32 = 0,
    lost: u32 = 0,
    kernel_microseconds: [fk.kernels.len]f64 = @splat(0),
    tells_time: bool = false,
};

const State = struct {
    gpa: Allocator,
    font: z.Font,
    ui_host: z.UiHost,
    pipe: Pipe,
    /// Identical `fluid_3d_kernels.zig` run as plain Zig on the CPU: one source for both.
    twin: Pipe,
    runs_on_twin: bool = false,
    scene: SceneDrawer,
    drops: DropDrawer,
    canvas: z.LightCanvas,
    /// Host scratch arrays (allocated once in `initState`; zero per-frame allocations).
    pos_scratch: []Vec,
    vel_scratch: []Vec,
    voxel_solid: []bool,
    voxel_out: []f32,
    voxel_in: []f32,
    voxel_packed: []u32,

    settings: Settings = .{},
    box: Vec = .{ 22, 15, 15, 1 },
    origin: Vec = .{ 0, 0, 0, 0 },
    layout: k.room_grid.Layout = undefined,
    /// Continuous downstream coordinate in moving-box `river_rapids` mode.
    travel_x: f32 = 0,
    /// Simulation substep counter and elapsed clock for waves/flags.
    step_index: u32 = 0,
    sim_time: f32 = 0,
    /// 120 Hz fixed substep clock (capped at 4 steps/frame so slow devices gracefully slow sim instead of stuttering).
    clock: z.FixedClock = .{ .step_seconds = 1.0 / 120.0, .most_steps = 4 },
    pace: z.Pace = .{},
    camera: z.OrbitCamera = .{},
    /// Effective 3D gravity vector this frame (for diagnostics).
    gravity: Vec = .{ 0, -0.0028, 0, 0 },
    /// Interactive 3D pointer stir state (xyz + signed force in w).
    pointer: Vec = .{ 0, 0, 0, 0 },
    /// Player paddle inputs [-1, 1].
    paddle_forward: f32 = 0,
    paddle_turn: f32 = 0,

    // UI & phone state (panel starts closed so the fluid fills the screen cleanly).
    is_phone: bool = false,
    was_portrait: bool = false,
    has_real_motion: bool = false,
    last_window: Vec2 = .{ 960, 600 },
    is_paused: bool = false,
    shows_hud: bool = true,
    shows_panel: bool = false,
    active_tab: Tab = .play,
    stir_mode: bool = false,
    stir_pull: bool = false,
    report: Report = .{},
    log_timings_pending: u32 = 0,

    fn activePipe(s: *State) *Pipe {
        return if (s.runs_on_twin) &s.twin else &s.pipe;
    }
};

fn deinit(gpa: Allocator, s: *State) void {
    s.canvas.deinit();
    s.drops.deinit();
    s.scene.deinit();
    s.pipe.deinit();
    s.twin.deinit();
    s.ui_host.deinit();
    gpa.free(s.pos_scratch);
    gpa.free(s.vel_scratch);
    gpa.free(s.voxel_solid);
    gpa.free(s.voxel_out);
    gpa.free(s.voxel_in);
    gpa.free(s.voxel_packed);
    z.unloadFont(gpa, s.font);
}

fn windowOf(f: *const z.Frame) Vec2 {
    return .{ f.window.widthf(), f.window.heightf() };
}

fn isPortrait(f: *const z.Frame) bool {
    return f.window.heightf() > f.window.widthf();
}

fn halfHeight() f32 {
    return tanTurns(view_angle / 2 / 360);
}

/// Camera orthonormal basis `(right, up, toward_eye)` matching `fluid_bg_fs` and `fluid_drop_vs`.
const CameraBasis = struct {
    eye: Vec,
    right: Vec,
    up: Vec,
    toward_eye: Vec,
    look: Vec,
};

fn basisOf(camera: z.OrbitCamera) CameraBasis {
    const eye: Vec = camera.eye();
    const toward_eye: Vec = normalize3(eye - camera.target);
    const right: Vec = normalize3(cross(camera.up, toward_eye));
    const up: Vec = cross(toward_eye, right);
    return .{
        .eye = eye,
        .right = right,
        .up = up,
        .toward_eye = toward_eye,
        .look = -toward_eye,
    };
}

/// Bake and upload the 30 KB packed 8-bit 3D voxel SDF for `s.origin` into the active pipe (and GPU drawer).
fn uploadRiverVoxels(s: *State) void {
    const vox: f32 = s.settings.voxelSize();
    fs.bakeRiverVoxels(
        s.origin,
        vox,
        s.box[2],
        s.voxel_solid,
        s.voxel_out,
        s.voxel_in,
        s.voxel_packed,
    );
    s.pipe.uploadAt(.places, fk.voxel_base_word, s.voxel_packed);
    if (s.runs_on_twin) {
        s.twin.uploadAt(.places, fk.voxel_base_word, s.voxel_packed);
    }
}

fn detectPhone(f: *const z.Frame) bool {
    const win: Vec2 = windowOf(f);
    return fs.isPhoneViewport(win[0], win[1]) or f.input.motion.ok;
}

/// Frame the rectangular glass prism straight-on so its front face (`z = box.z`) fits snugly to the phone screen.
fn framePhonePrismCamera(s: *State) void {
    const center: Vec = s.origin + s.box * Vec{ 0.5, 0.5, 0.5, 0 };
    const half_h: f32 = halfHeight();
    const win_aspect: f32 = s.last_window[0] / @max(s.last_window[1], 1.0);
    const fit_fill: f32 = 0.96;
    const d_y: f32 = (s.box[1] * 0.5) / (half_h * fit_fill);
    const d_x: f32 = (s.box[0] * 0.5) / (half_h * win_aspect * fit_fill);
    const d_front: f32 = @max(d_x, d_y);
    s.camera = z.OrbitCamera.init(center, d_front + s.box[2] * 0.5);
    s.camera.yaw = 0.0;
    s.camera.pitch = 0.0;
}

/// Configure a dramatic camera pose framed for the active scenario.
fn frameScenarioCamera(s: *State) void {
    if (s.settings.usesPhonePrism()) {
        framePhonePrismCamera(s);
        return;
    }
    const center: Vec = s.origin + s.box * Vec{ 0.5, 0.44, 0.5, 0 };
    const box_span: f32 = @max(s.box[0], @max(s.box[1], s.box[2]));
    switch (s.settings.scenario) {
        .dam_break => {
            s.camera = z.OrbitCamera.init(center, box_span * 1.48);
            s.camera.yaw = 0.52;
            s.camera.pitch = 0.36;
        },
        .double_wave => {
            s.camera = z.OrbitCamera.init(center, box_span * 1.45);
            s.camera.yaw = 0.34;
            s.camera.pitch = 0.32;
        },
        .water_drop => {
            s.camera = z.OrbitCamera.init(s.origin + s.box * Vec{ 0.5, 0.48, 0.5, 0 }, box_span * 1.50);
            s.camera.yaw = 0.62;
            s.camera.pitch = 0.42;
        },
        .river_rapids => {
            const look_x: f32 = s.origin[0] + s.box[0] * 0.46;
            const look_z: f32 = fs.riverCenterZ(look_x, s.box[2]);
            const look_y: f32 = fs.riverBedY(look_x) + 2.6;
            s.camera = z.OrbitCamera.init(.{ look_x, look_y, look_z, 0 }, box_span * 1.05);
            s.camera.yaw = 0.48;
            s.camera.pitch = 0.58;
        },
        .zero_g_orb => {
            s.camera = z.OrbitCamera.init(s.origin + s.box * Vec{ 0.5, 0.5, 0.5, 0 }, box_span * 1.32);
            s.camera.yaw = 0.48;
            s.camera.pitch = 0.24;
        },
    }
}

/// Reset and upload particles, raft rigid body, voxel SDF, and spatial layout for `s.settings`.
fn spawn(s: *State, reset_camera: bool) void {
    const count: u32 = s.settings.physics.count;
    s.box = s.settings.boxSize();
    s.travel_x = 0;
    s.step_index = 0;
    s.sim_time = 0;
    s.origin = if (s.settings.scenario == .river_rapids)
        fs.riverOriginFor(0.0, s.box[0], s.settings.voxelSize())
    else
        .{ 0, 0, 0, 0 };
    s.layout = fk.layoutOf(count, s.box, s.origin);

    fs.spawnParticles(&s.settings, s.origin, s.pos_scratch[0..count], s.vel_scratch[0..count]);
    const raft_init: [4]Vec = fs.initialRaftState(&s.settings, s.origin);

    const pipe: *Pipe = s.activePipe();
    pipe.upload(.position, s.pos_scratch[0..count]);
    pipe.uploadAt(.position, fk.raft_slot, &raft_init);
    pipe.upload(.velocity, s.vel_scratch[0..count]);
    @memset(s.vel_scratch[0..count], .{ 0, 1, 0, 0 });
    pipe.upload(.ahead, s.vel_scratch[0..count]);
    @memset(s.vel_scratch[0..count], .{ s.settings.physics.rest_density, 0.5, 24, 0.4 });
    pipe.upload(.density, s.vel_scratch[0..count]);

    // Always upload initial raft pose to GPU buffer too so CPU-twin mode renders it on frame 0.
    if (s.runs_on_twin) {
        s.pipe.upload(.position, s.pos_scratch[0..count]);
        s.pipe.uploadAt(.position, fk.raft_slot, &raft_init);
        s.pipe.upload(.velocity, s.vel_scratch[0..count]);
    }
    if (s.settings.usesVoxels()) {
        uploadRiverVoxels(s);
    }

    s.clock = .{ .step_seconds = 1.0 / 120.0, .most_steps = 4 };
    s.is_paused = false;
    if (reset_camera) {
        frameScenarioCamera(s);
    }
}

fn switchScenario(s: *State, scenario: Scenario) void {
    s.settings.scenario = scenario;
    if (scenario == .zero_g_orb) {
        s.settings.physics.gravity = 0.0;
        s.settings.look.turning = 0.35;
    } else {
        if (s.settings.physics.gravity < 0.0002) {
            s.settings.physics.gravity = 0.0028;
        }
        s.settings.look.turning = 0.0;
    }
    spawn(s, true);
}

/// Enable phone-only 3D accelerometer & screen-fit prism mode on phones, and adapt cleanly on portrait/landscape flips.
fn syncPhoneMode(f: *const z.Frame, s: *State) void {
    const win: Vec2 = windowOf(f);
    s.last_window = win;
    if (f.input.motion.ok) {
        const ax: f32 = f.input.motion.accel_x;
        const ay: f32 = f.input.motion.accel_y;
        const az: f32 = f.input.motion.accel_z;
        if (ax * ax + ay * ay + az * az > 0.01) {
            s.has_real_motion = true;
        }
    }
    const now_phone: bool = s.is_phone or detectPhone(f);
    if (now_phone and !s.is_phone) {
        s.is_phone = true;
        s.was_portrait = win[1] > win[0];
        s.settings.physics.phone_gravity = true;
        s.settings.physics.phone_prism = true;
        s.settings.phone_aspect = win[0] / @max(win[1], 1.0);
        if (s.settings.usesPhonePrism()) {
            spawn(s, true);
        }
        return;
    }
    if (!s.is_phone) {
        return;
    }
    const portrait: bool = win[1] > win[0];
    if (portrait != s.was_portrait) {
        s.was_portrait = portrait;
        s.settings.phone_aspect = win[0] / @max(win[1], 1.0);
        if (s.settings.usesPhonePrism()) {
            spawn(s, true);
        }
    }
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    var pipe: Pipe = try .initGpu(gpa, f.gpu.device, f.gpu.queue, &kernel_programs);
    pipe.element_count = fk.most_particles;
    var twin: Pipe = .initCpu();
    // `places` is the longest list read back: the cells' starts, then the drawing order. Shorter ones stop at their own
    // end.
    twin.element_count = fk.voxel_base_word;
    const scene: SceneDrawer = try .init(gpa, f.gpu, .{
        .vertex = @embedFile("fluid_bg_vs.wgsl"),
        .fragment = @embedFile("fluid_bg_fs.wgsl"),
        .blend = .none,
        .color_format = z.LightCanvas.format,
    }, .{
        .bodies = pipe.deviceField(.position),
        .places = pipe.deviceField(.places),
    });
    const drops: DropDrawer = try .init(gpa, f.gpu, .{
        .vertex = @embedFile("fluid_drop_vs.wgsl"),
        .fragment = @embedFile("fluid_drop_fs.wgsl"),
        .blend = .premultiplied,
        .color_format = z.LightCanvas.format,
    }, .{
        .bodies = pipe.deviceField(.position),
        .velocity = pipe.deviceField(.velocity),
        .ahead = pipe.deviceField(.ahead),
        .density = pipe.deviceField(.density),
        .places = pipe.deviceField(.places),
    });
    const canvas: z.LightCanvas = try .init(gpa, f);
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 24);
    const vox_count: usize = fk.voxel_dims.count();
    s.* = .{
        .gpa = gpa,
        .font = font,
        .ui_host = z.UiHost.init(gpa, font),
        .pipe = pipe,
        .twin = twin,
        .scene = scene,
        .drops = drops,
        .canvas = canvas,
        .pos_scratch = try gpa.alloc(Vec, fk.max_water_particles),
        .vel_scratch = try gpa.alloc(Vec, fk.max_water_particles),
        .voxel_solid = try gpa.alloc(bool, vox_count),
        .voxel_out = try gpa.alloc(f32, vox_count),
        .voxel_in = try gpa.alloc(f32, vox_count),
        .voxel_packed = try gpa.alloc(u32, fk.voxel_words),
    };
    const win: Vec2 = windowOf(f);
    s.last_window = win;
    s.is_phone = detectPhone(f);
    s.was_portrait = win[1] > win[0];
    s.settings.physics.count = fs.usualCount(win[0], win[1]);
    if (s.is_phone) {
        s.settings.physics.phone_gravity = true;
        s.settings.physics.phone_prism = true;
        s.settings.phone_aspect = win[0] / @max(win[1], 1.0);
    }
    spawn(s, true);
}

// ---- Input, camera, and 3D pointer stirring ----

/// Compute a 3D world point where the pointer ray intersects the view-aligned plane passing through `camera.target`.
fn computePointerStir(f: *z.Frame, s: *const State, is_on_panel: bool) Vec {
    const shift_down: bool = z.isKeyDown(f.input, .left_shift) or z.isKeyDown(f.input, .right_shift);
    const is_stirring: bool = !is_on_panel and z.isMouseButtonDown(f.input, .left) and
        (s.settings.usesPhonePrism() or shift_down or s.stir_mode);
    if (!is_stirring) {
        return .{ 0, 0, 0, 0 };
    }
    const win: Vec2 = windowOf(f);
    const mouse: Vec2 = z.getMousePosition(f.input);
    const ndc_x: f32 = (mouse[0] / @max(win[0], 1.0)) * 2.0 - 1.0;
    const ndc_y: f32 = 1.0 - (mouse[1] / @max(win[1], 1.0)) * 2.0;
    const half_h: f32 = halfHeight();
    const zoom_x: f32 = (win[1] / @max(win[0], 1.0)) / half_h;
    const zoom_y: f32 = 1.0 / half_h;
    const basis: CameraBasis = basisOf(s.camera);
    const ray_dir: Vec = normalize3(
        basis.right * splat(ndc_x / zoom_x) + basis.up * splat(ndc_y / zoom_y) - basis.toward_eye,
    );
    const denom: f32 = dot3(ray_dir, basis.look);
    const t: f32 = if (@abs(denom) > 1e-4)
        dot3(s.camera.target - basis.eye, basis.look) / denom
    else
        s.camera.distance;
    const world_p: Vec = basis.eye + ray_dir * splat(@max(t, 1.0));
    const min_p: Vec = s.origin + splat(0.4);
    const max_p: Vec = s.origin + s.box - splat(0.4);
    const clamped_p: Vec = clamp(world_p, min_p, max_p);
    const is_pull: bool = s.stir_pull or z.isKeyDown(f.input, .left_alt) or z.isKeyDown(f.input, .right_alt);
    return .{ clamped_p[0], clamped_p[1], clamped_p[2], if (is_pull) -0.022 else 0.024 };
}

fn readKeyboard(f: *z.Frame, s: *State) void {
    if (z.isKeyPressed(f.input, .space)) {
        s.is_paused = !s.is_paused;
    }
    if (z.isKeyPressed(f.input, .r)) {
        spawn(s, true);
    }
    if (z.isKeyPressed(f.input, .one)) {
        switchScenario(s, .dam_break);
    }
    if (z.isKeyPressed(f.input, .two)) {
        switchScenario(s, .double_wave);
    }
    if (z.isKeyPressed(f.input, .three)) {
        switchScenario(s, .water_drop);
    }
    if (z.isKeyPressed(f.input, .four)) {
        switchScenario(s, .river_rapids);
    }
    if (z.isKeyPressed(f.input, .five)) {
        switchScenario(s, .zero_g_orb);
    }
    if (z.isKeyPressed(f.input, .m)) {
        const next_mat: Material = switch (s.settings.material) {
            .water => .honey,
            .honey => .mercury,
            .mercury => .luminous,
            .luminous => .water,
        };
        s.settings.applyMaterial(next_mat);
    }
    if (z.isKeyPressed(f.input, .b)) {
        s.settings.physics.has_raft = !s.settings.physics.has_raft;
        if (s.settings.usesRaft()) {
            const raft_init: [4]Vec = fs.initialRaftState(&s.settings, s.origin);
            s.activePipe().uploadAt(.position, fk.raft_slot, &raft_init);
            if (s.runs_on_twin) {
                s.pipe.uploadAt(.position, fk.raft_slot, &raft_init);
            }
        }
    }
    if (z.isKeyPressed(f.input, .v)) {
        s.settings.physics.vortex = !s.settings.physics.vortex;
    }
    if (z.isKeyPressed(f.input, .k)) {
        s.settings.physics.wave_maker = !s.settings.physics.wave_maker;
    }
    if (z.isKeyPressed(f.input, .h)) {
        s.shows_hud = !s.shows_hud;
    }
    if (z.isKeyPressed(f.input, .t)) {
        // Trigger per-dispatch GPU timestamps and async raft readback, logging after 6 warm-up frames.
        _ = s.pipe.kernelMicroseconds(&s.report.kernel_microseconds);
        _ = s.pipe.readLatest(.position);
        s.log_timings_pending = 6;
    }
}

fn readPaddleKeys(f: *z.Frame, s: *State) void {
    var fwd: f32 = 0;
    var turn: f32 = 0;
    if (z.isKeyDown(f.input, .w) or z.isKeyDown(f.input, .up)) {
        fwd += 1.0;
    }
    if (z.isKeyDown(f.input, .s) or z.isKeyDown(f.input, .down)) {
        fwd -= 1.0;
    }
    if (z.isKeyDown(f.input, .a) or z.isKeyDown(f.input, .left)) {
        turn += 1.0;
    }
    if (z.isKeyDown(f.input, .d) or z.isKeyDown(f.input, .right)) {
        turn -= 1.0;
    }
    s.paddle_forward = clamp(fwd, -1.0, 1.0);
    s.paddle_turn = clamp(turn, -1.0, 1.0);
}

fn moveCamera(f: *z.Frame, s: *State, is_on_panel: bool) void {
    if (s.settings.usesPhonePrism()) {
        // Keep the rectangular glass prism squarely fitted to the phone screen even as browser chrome resizes.
        framePhonePrismCamera(s);
        return;
    }
    const shift_down: bool = z.isKeyDown(f.input, .left_shift) or z.isKeyDown(f.input, .right_shift);
    const block_orbit: bool = is_on_panel or shift_down or s.stir_mode;
    const max_dist: f32 = @max(s.box[0], @max(s.box[1], s.box[2])) * 3.2;
    _ = s.camera.update(f, block_orbit, .{ .fovy_deg = view_angle, .min_distance = 5.0, .max_distance = max_dist });
    if (!z.isMouseButtonDown(f.input, .left) and s.settings.look.turning != 0) {
        s.camera.yaw += s.settings.look.turning / 60.0 * 2.0 * pi * f.time.delta_time;
    }
}

// ---- Physics stepping & moving-box river advancement ----

/// Full 3D effective gravity (m/s^2) in camera/screen space `(right, up, out-of-screen)`: mirrors `fluid_sort`'s
/// equivalence-principle `getDeviceGravity` in XY (rotated by `screen.orientation.angle`) and restores `-accel_z` so
/// tilting forward/back, laying the phone flat, or shaking in 3D sloshes across all six prism walls.
fn deviceGravity3(f: *const z.Frame, has_real_motion: bool) Vec {
    if (!has_real_motion) {
        return .{ 0.0, -9.8, 0.0, 0.0 };
    }
    const felt2: Vec2 = z.getDeviceGravity(f.input);
    const felt_z: f32 = -f.input.motion.accel_z;
    return .{
        clamp(felt2[0], -35.0, 35.0),
        clamp(-felt2[1], -35.0, 35.0),
        clamp(felt_z, -35.0, 35.0),
        0.0,
    };
}

fn computeGravity(f: *z.Frame, s: *const State) Vec {
    const mag: f32 = s.settings.physics.gravity;
    if (s.settings.scenario == .zero_g_orb or mag <= 0) {
        return .{ 0, 0, 0, 0 };
    }
    if (s.is_phone and s.settings.physics.phone_gravity and s.settings.scenario != .river_rapids) {
        const felt: Vec = deviceGravity3(f, s.has_real_motion);
        const scale: f32 = mag / 9.8;
        const basis: CameraBasis = basisOf(s.camera);
        return basis.right * splat(felt[0] * scale) +
            basis.up * splat(felt[1] * scale) +
            basis.toward_eye * splat(felt[2] * scale);
    }
    var gx: f32 = 0;
    var gz: f32 = 0;
    if (s.settings.physics.wave_maker) {
        gx = @sin(s.sim_time * 2.1) * mag * 0.55;
        gz = @cos(s.sim_time * 1.45) * mag * 0.25;
    }
    return .{ gx, -mag, gz, 0 };
}

fn advance(f: *z.Frame, s: *State, is_on_panel: bool) void {
    const steps: u32 = if (s.is_paused) 0 else s.clock.stepsFor(f.time.delta_time * s.settings.physics.speed);
    s.pace.count(f.time.raw_delta_time, steps);
    s.pointer = computePointerStir(f, s, is_on_panel);
    s.gravity = computeGravity(f, s);

    // Advance the moving-box river canyon smoothly downstream; re-bake the 30 KB voxel SDF only when crossing a voxel.
    if (steps > 0 and s.settings.scenario == .river_rapids) {
        const delta_travel: f32 = _f32(steps) * (s.settings.physics.river_flow * 0.72 + s.paddle_forward * 0.015);
        s.travel_x = @max(0.0, s.travel_x + delta_travel);
        const vox: f32 = s.settings.voxelSize();
        const next_origin: Vec = fs.riverOriginFor(s.travel_x, s.box[0], vox);
        const moved_voxel: bool = @abs(next_origin[0] - s.origin[0]) > 1e-3 or
            @abs(next_origin[1] - s.origin[1]) > 1e-3;
        if (moved_voxel) {
            s.origin = next_origin;
            s.layout = fk.layoutOf(s.settings.physics.count, s.box, s.origin);
            uploadRiverVoxels(s);
        }
        // Glide the camera smoothly down the winding river gorge (no voxel-step jump).
        const track_x: f32 = s.travel_x + s.box[0] * 0.46;
        const target_goal: Vec = .{
            track_x,
            fs.riverBedY(track_x) + 2.4,
            fs.riverCenterZ(track_x, s.box[2]),
            0,
        };
        const follow_alpha: f32 = clamp(f.time.delta_time * 5.0, 0.0, 0.35);
        s.camera.target = s.camera.target * splat(1.0 - follow_alpha) + target_goal * splat(follow_alpha);
    }

    const basis: CameraBasis = basisOf(s.camera);
    const count: u32 = s.settings.physics.count;
    const pipe: *Pipe = s.activePipe();
    const base_params: fk.Params = fs.buildParams(
        &s.settings,
        s.layout,
        s.origin,
        s.gravity,
        s.pointer,
        s.pointer[3],
        s.paddle_forward,
        s.paddle_turn,
        s.camera.target,
        basis.look,
        s.step_index,
    );

    if (steps > 0) {
        s.sim_time += _f32(steps) * s.clock.step_seconds;
        s.step_index +%= steps;
        pipe.beginBatch(base_params);
        for (0..steps) |_| {
            pipe.run("predict", count);
            pipe.run("countCells", count);
            pipe.run("sumCells", 1);
            pipe.run("placeInCells", count);
            pipe.run("gather", count);
            pipe.run("density", count);
            pipe.run("pressure", count);
            pipe.run("viscosity", count);
            if (s.settings.usesRaft()) {
                pipe.run("stepRaft", 1);
            }
        }
        pipe.run("countSlices", count);
        pipe.run("sumSlices", 1);
        pipe.run("placeInSlices", count);
        pipe.endBatch();
    } else {
        // Still keep back-to-front depth order fresh when orbiting while paused!
        pipe.beginBatch(base_params);
        pipe.run("countSlices", count);
        pipe.run("sumSlices", 1);
        pipe.run("placeInSlices", count);
        pipe.endBatch();
    }

    // If running on the CPU twin, upload the visual buffers so the exact same GPU shaders render it.
    if (s.runs_on_twin) {
        const pos_cpu: []const Vec = s.twin.readLatest(.position).?;
        s.pipe.upload(.position, pos_cpu[0..count]);
        s.pipe.uploadAt(.position, fk.raft_slot, pos_cpu[fk.raft_slot .. fk.raft_slot + 4]);
        s.pipe.upload(.velocity, s.twin.readLatest(.velocity).?[0..count]);
        s.pipe.upload(.ahead, s.twin.readLatest(.ahead).?[0..count]);
        s.pipe.upload(.density, s.twin.readLatest(.density).?[0..count]);
        const places_cpu: []const u32 = s.twin.readLatest(.places).?;
        s.pipe.uploadAt(.places, fk.first_drawn, places_cpu[fk.first_drawn .. fk.first_drawn + count]);
    }
}

// ---- Diagnostics & GPU kernel timing ----

fn measureDiagnostics(s: *State) void {
    const pipe: *Pipe = s.activePipe();
    s.report.tells_time = pipe.kernelMicroseconds(&s.report.kernel_microseconds);
    const count: u32 = s.settings.physics.count;
    const pos_all: []const Vec = pipe.readLatest(.position) orelse return;
    const velocities: []const Vec = (pipe.readLatest(.velocity) orelse return)[0..count];
    const densities: []const Vec = (pipe.readLatest(.density) orelse return)[0..count];
    const places: []const u32 = pipe.readLatest(.places) orelse return;

    const has_raft_slot: bool = pos_all.len > fk.raft_slot;
    var report: Report = .{
        .kernel_microseconds = s.report.kernel_microseconds,
        .tells_time = s.report.tells_time,
        .raft_y = if (has_raft_slot) pos_all[fk.raft_slot][1] else 0,
        .raft_submerged = if (has_raft_slot) pos_all[fk.raft_slot][3] else 0,
    };
    const inv_n: f32 = 1.0 / _f32(@max(count, 1));
    for (pos_all[0..count], velocities, densities) |pos, vel, dens| {
        if (isNan(pos[0] + pos[1] + pos[2])) {
            report.lost += 1;
            continue;
        }
        report.mean_density += dens[0] * inv_n;
        report.mean_near += dens[1] * inv_n;
        report.mean_neighbors += dens[2] * inv_n;
        report.mean_speed += length3(vel) * inv_n;
        if (pos[3] > 0.25) {
            report.foam_share += inv_n;
        }
    }
    const cell_count: u32 = s.layout.columns * s.layout.rows * s.layout.layers;
    for (places[0..cell_count], places[1 .. cell_count + 1]) |start, end| {
        report.fullest_cell = @max(report.fullest_cell, end -| start);
    }
    s.report = report;
}

fn maybeLogTimings(s: *State) void {
    if (s.log_timings_pending == 0) {
        return;
    }
    s.log_timings_pending -= 1;
    if (s.log_timings_pending != 0) {
        return;
    }
    if (!s.pipe.kernelMicroseconds(&s.report.kernel_microseconds)) {
        std.debug.print("fluid_3d: GPU timestamp queries unavailable on this device\n", .{});
        return;
    }
    var step_us: f64 = 0;
    var sort_us: f64 = 0;
    std.debug.print(
        "fluid_3d timings ({s}, {d} particles, {d}x{d}x{d} cells):\n",
        .{ s.settings.scenario.label(), s.settings.physics.count, s.layout.columns, s.layout.rows, s.layout.layers },
    );
    for (fk.kernels, s.report.kernel_microseconds, 0..) |name, us, idx| {
        std.debug.print("  {s:<14} {d:8.1} us\n", .{ name, us });
        if (idx < 9) {
            step_us += us;
        } else {
            sort_us += us;
        }
    }
    if (s.settings.usesRaft()) {
        if (s.pipe.readLatest(.position)) |positions| {
            if (positions.len > fk.raft_slot) {
                const rp: Vec = positions[fk.raft_slot];
                std.debug.print(
                    "  raft pos=({d:.2}, {d:.2}, {d:.2}) submerged={d:.0}% (box origin={d:.1},{d:.1})\n",
                    .{ rp[0], rp[1], rp[2], rp[3] * 100.0, s.origin[0], s.origin[1] },
                );
            }
        }
    }
    std.debug.print(
        "  TOTAL step={d:.1} us ({d:.2} ms), depth-sort={d:.1} us\n",
        .{ step_us, step_us / 1000.0, sort_us },
    );
}

// ---- Rendering ----

fn drawWorld(f: *z.Frame, s: *State) void {
    const win: Vec2 = windowOf(f);
    const basis: CameraBasis = basisOf(s.camera);
    const half_h: f32 = halfHeight();
    const zoom: Vec2 = .{ (win[1] / @max(win[0], 1.0)) / half_h, 1.0 / half_h };
    const look: fs.Look = s.settings.look;
    const has_voxels: u32 = if (s.settings.usesVoxels()) 1 else 0;
    const has_raft: u32 = if (s.settings.usesRaft()) 1 else 0;
    const is_zero_g: u32 = if (s.settings.scenario == .zero_g_orb) 1 else 0;

    s.canvas.open(f, .{
        .exposure = look.brightness,
        .glow = look.glow,
        .trail = look.trail,
    });
    s.scene.draw(f.gl, .{
        .eye = basis.eye,
        .right = basis.right,
        .up = basis.up,
        .toward_eye = basis.toward_eye,
        .sun = sun_world,
        .origin = s.origin,
        .box = s.box,
        .pointer = s.pointer,
        .zoom = zoom,
        .voxel_size = s.settings.voxelSize(),
        .paddle_turn = s.paddle_turn,
        .time_phase = s.sim_time,
        .has_voxels = has_voxels,
        .has_raft = has_raft,
        .is_zero_g = is_zero_g,
    }, .{ .corners = 6, .shapes = 1 });

    const sky_col: Vec = if (has_voxels != 0)
        .{ 0.56, 0.78, 0.96, 1.0 }
    else if (is_zero_g != 0)
        .{ 0.30, 0.52, 0.88, 1.0 }
    else
        .{ 0.40, 0.66, 0.92, 1.0 };

    s.drops.draw(f.gl, .{
        .target = s.camera.target,
        .eye = basis.eye,
        .right = basis.right,
        .up = basis.up,
        .toward_eye = basis.toward_eye,
        .sun_view = .{ dot3(sun_world, basis.right), dot3(sun_world, basis.up), dot3(sun_world, basis.toward_eye), 0 },
        .origin = s.origin,
        .box = s.box,
        .deep_color = look.deep_color,
        .shallow_color = look.shallow_color,
        .foam_color = look.foam_color,
        .sky_color = sky_col,
        .zoom = zoom,
        .distance = s.camera.distance,
        .pixel = 2.0 * half_h / @max(win[1], 1.0),
        .radius = look.droplet_size,
        .rest_density = s.settings.physics.rest_density,
        .opacity = look.opacity,
        .specular = look.specular,
        .luminous = look.luminous,
        .metallic = if (s.settings.material == .mercury) 1.0 else 0.0,
        .voxel_size = s.settings.voxelSize(),
        .has_voxels = has_voxels,
        .has_raft = has_raft,
        .first_drawn = fk.first_drawn,
    }, .{ .corners = 6, .shapes = s.settings.physics.count });
    s.canvas.close(f);
}

// ---- Phone-friendly UI ----

fn rowHeight(u: Ui) f32 {
    return u.style().font_size + 2.0 * u.style().frame_padding[1];
}

fn chipButton(u: Ui, label: [:0]const u8, active: bool, size: Vec2) bool {
    if (active) {
        u.pushStyle("button", bright_color);
    } else {
        u.pushStyle("button", bar_color);
    }
    defer u.popStyle();
    return u.button(label, .{ .size = size });
}

fn showPlayTab(u: Ui, s: *State) void {
    const h: f32 = rowHeight(u);
    const avail: f32 = u.getContentRegionAvail()[0];
    const gap: f32 = u.style().item_spacing[0];

    u.text("scenario", .{});
    const half_w: f32 = (avail - gap) * 0.5;
    inline for (.{
        .{ Scenario.dam_break, Scenario.double_wave },
        .{ Scenario.water_drop, Scenario.river_rapids },
    }) |pair| {
        if (chipButton(u, pair[0].label(), s.settings.scenario == pair[0], .{ half_w, h })) {
            switchScenario(s, pair[0]);
        }
        u.sameLine(.{});
        if (chipButton(u, pair[1].label(), s.settings.scenario == pair[1], .{ half_w, h })) {
            switchScenario(s, pair[1]);
        }
    }
    if (chipButton(u, Scenario.zero_g_orb.label(), s.settings.scenario == .zero_g_orb, .{ avail, h })) {
        switchScenario(s, .zero_g_orb);
    }

    u.text("material", .{});
    const mats = [_]Material{ .water, .honey, .mercury, .luminous };
    const mat_w: f32 = (avail - gap * 3.0) / 4.0;
    for (mats, 0..) |mat, idx| {
        if (idx > 0) {
            u.sameLine(.{});
        }
        if (chipButton(u, mat.label(), s.settings.material == mat, .{ mat_w, h })) {
            s.settings.applyMaterial(mat);
        }
    }

    u.text("particles (8k phone, 16k desktop)", .{});
    const counts = [_]u32{ 4_096, 8_192, 16_384, 32_768, 65_532 };
    const labels = [_][:0]const u8{ "4k", "8k", "16k", "32k", "65k" };
    const cnt_w: f32 = (avail - gap * 4.0) / 5.0;
    for (counts, labels, 0..) |cnt, lbl, idx| {
        if (idx > 0) {
            u.sameLine(.{});
        }
        if (chipButton(u, lbl, s.settings.physics.count == cnt, .{ cnt_w, h })) {
            s.settings.physics.count = cnt;
            spawn(s, true);
        }
    }

    _ = u.slider("speed", &s.settings.physics.speed, .{ .min = 0.1, .max = 1.6, .fmt = "{d:.2}" });
    if (s.settings.scenario != .river_rapids) {
        if (u.checkbox("floating wooden raft (B)", &s.settings.physics.has_raft)) {
            if (s.settings.physics.has_raft) {
                const raft_init: [4]Vec = fs.initialRaftState(&s.settings, s.origin);
                s.activePipe().uploadAt(.position, fk.raft_slot, &raft_init);
                if (s.runs_on_twin) {
                    s.pipe.uploadAt(.position, fk.raft_slot, &raft_init);
                }
            }
        }
    } else {
        u.text("raft: WASD / arrows or Forces tab", .{});
    }
    if (s.is_phone) {
        if (s.settings.usesPhonePrism()) {
            u.text("tilt phone to slosh  |  drag to stir", .{});
        } else {
            u.text("drag to orbit  |  pinch to zoom", .{});
        }
    } else {
        u.text("Shift+drag: stir  |  1-5: scene  M: mat", .{});
    }
}

fn showFluidTab(u: Ui, s: *State) void {
    const p: *fs.Physics = &s.settings.physics;
    _ = u.slider("rest density", &p.rest_density, .{ .min = 1.5, .max = 8.0, .fmt = "{d:.2}" });
    _ = u.slider("far stiffness", &p.far_stiffness, .{ .min = 0.001, .max = 0.015, .fmt = "{d:.4}" });
    _ = u.slider("near stiffness", &p.near_stiffness, .{ .min = 0.002, .max = 0.04, .fmt = "{d:.4}" });
    _ = u.slider("linear visc", &p.linear_viscosity, .{ .min = 0.0, .max = 0.45, .fmt = "{d:.3}" });
    _ = u.slider("quad visc", &p.quad_viscosity, .{ .min = 0.0, .max = 0.30, .fmt = "{d:.3}" });
    _ = u.slider("cohesion", &p.cohesion, .{ .min = 0.0, .max = 2.2, .fmt = "{d:.2}" });
    _ = u.slider("wall stop", &p.wall_stop, .{ .min = 0.0, .max = 1.0, .fmt = "{d:.2}" });
    _ = u.slider("wall friction", &p.wall_friction, .{ .min = 0.0, .max = 0.5, .fmt = "{d:.2}" });
}

fn showForcesTab(f: *z.Frame, u: Ui, s: *State) void {
    const p: *fs.Physics = &s.settings.physics;
    _ = u.slider("gravity", &p.gravity, .{ .min = 0.0, .max = 0.008, .fmt = "{d:.4}" });
    if (s.is_phone) {
        _ = u.checkbox("phone gravity", &p.phone_gravity);
        if (s.settings.scenario != .river_rapids and s.settings.scenario != .zero_g_orb) {
            if (u.checkbox("fit prism to screen", &p.phone_prism)) {
                s.settings.phone_aspect = s.last_window[0] / @max(s.last_window[1], 1.0);
                spawn(s, true);
            }
        }
        if (s.has_real_motion) {
            const felt: Vec = deviceGravity3(f, true);
            u.text("the phone feels ({d:.1}, {d:.1}, {d:.1})", .{ felt[0], felt[1], felt[2] });
        } else {
            u.text("tilt sensor waiting (needs https)", .{});
        }
    }
    _ = u.checkbox("wave maker (K)", &p.wave_maker);
    u.sameLine(.{});
    _ = u.checkbox("vortex (V)", &p.vortex);
    if (!s.settings.usesPhonePrism()) {
        _ = u.checkbox("touch stir mode", &s.stir_mode);
    }
    if (s.settings.usesPhonePrism() or s.stir_mode) {
        _ = u.checkbox("attract (pull inward)", &s.stir_pull);
    }
    if (s.settings.scenario == .river_rapids) {
        _ = u.slider("river flow", &p.river_flow, .{ .min = 0.04, .max = 0.28, .fmt = "{d:.3}" });
    }
    if (s.settings.usesRaft()) {
        const h: f32 = rowHeight(u);
        const avail: f32 = u.getContentRegionAvail()[0];
        const gap: f32 = u.style().item_spacing[0];
        const bw: f32 = (avail - gap * 2.0) / 3.0;
        u.text("hold to paddle raft", .{});
        _ = chipButton(u, "left", s.paddle_turn > 0.2, .{ bw, h });
        if (u.isItemActive()) {
            s.paddle_turn = 1.0;
        }
        u.sameLine(.{});
        _ = chipButton(u, "forward", s.paddle_forward > 0.2, .{ bw, h });
        if (u.isItemActive()) {
            s.paddle_forward = 1.0;
        }
        u.sameLine(.{});
        _ = chipButton(u, "right", s.paddle_turn < -0.2, .{ bw, h });
        if (u.isItemActive()) {
            s.paddle_turn = -1.0;
        }
    }
}

fn showLookTab(u: Ui, s: *State) void {
    const lk: *fs.Look = &s.settings.look;
    _ = u.slider("droplet size", &lk.droplet_size, .{ .min = 0.20, .max = 0.65, .fmt = "{d:.2}" });
    _ = u.slider("opacity", &lk.opacity, .{ .min = 0.15, .max = 0.95, .fmt = "{d:.2}" });
    _ = u.slider("specular", &lk.specular, .{ .min = 0.0, .max = 2.8, .fmt = "{d:.2}" });
    _ = u.slider("brightness", &lk.brightness, .{ .min = 0.4, .max = 2.0, .fmt = "{d:.2}" });
    _ = u.slider("glow", &lk.glow, .{ .min = 0.0, .max = 0.60, .fmt = "{d:.2}" });
    _ = u.slider("trail", &lk.trail, .{ .min = 0.0, .max = 0.15, .fmt = "{d:.3}" });
    _ = u.slider("luminous", &lk.luminous, .{ .min = 0.0, .max = 0.60, .fmt = "{d:.2}" });
    _ = u.slider("auto orbit", &lk.turning, .{ .min = -1.5, .max = 1.5, .fmt = "{d:.2}" });
}

fn showMoreTab(u: Ui, s: *State) void {
    if (u.checkbox("on the processor (CPU twin)", &s.runs_on_twin)) {
        spawn(s, false);
    }
    const r: *const Report = &s.report;
    u.text("{d} particles  {d}x{d}x{d} cells", .{
        s.settings.physics.count, s.layout.columns, s.layout.rows, s.layout.layers,
    });
    u.text("density {d:.2}  near {d:.2}  nbrs {d:.0}", .{ r.mean_density, r.mean_near, r.mean_neighbors });
    u.text("speed {d:.3}  foam {d:.0}%  lost {d}", .{ r.mean_speed, r.foam_share * 100.0, r.lost });
    u.text("gravity ({d:.4}, {d:.4}, {d:.4})", .{ s.gravity[0], s.gravity[1], s.gravity[2] });
    u.text("fullest cell {d}  box {d:.0}x{d:.0}x{d:.0}", .{ r.fullest_cell, s.box[0], s.box[1], s.box[2] });
    if (s.settings.usesRaft()) {
        u.text("raft y {d:.2}  submerged {d:.0}%", .{ r.raft_y, r.raft_submerged * 100.0 });
    }
    if (r.tells_time) {
        var total_us: f64 = 0;
        for (fk.kernels, r.kernel_microseconds) |name, us| {
            u.text("{s:<13} {d:6.0} us", .{ name, us });
            total_us += us;
        }
        u.text("sum {d:.0} us ({d:.2} ms)", .{ total_us, total_us / 1000.0 });
    } else {
        u.text("GPU timings unavailable here", .{});
    }
}

fn showInterface(f: *z.Frame, u: Ui, s: *State) void {
    if (!s.shows_hud) {
        return;
    }
    const win: Vec2 = windowOf(f);
    const portrait: bool = isPortrait(f);
    const text_size: f32 = if (portrait) 16 else 14;
    u.style().font_size = text_size;
    u.style().frame_padding = .{ text_size * 0.38, text_size * 0.40 };
    u.style().item_spacing = .{ text_size * 0.38, text_size * 0.40 };
    u.style().window_padding = .{ text_size * 0.45, text_size * 0.35 };
    u.style().window_bg = plate_color;

    const btn_h: f32 = if (portrait) 40 else 32;
    const bar_h: f32 = btn_h + 2.0 * u.style().window_padding[1];
    u.setNextWindowPos(.{ 0, 0 }, .{});
    u.setNextWindowSize(.{ win[0], bar_h }, .{});
    if (u.window("bar", .{
        .flags = .{ .no_move = true, .no_resize = true, .no_title_bar = true, .no_scrollbar = true },
    })) |window| {
        defer window.close();
        if (chipButton(u, if (s.shows_panel) "X" else "=", s.shows_panel, .{ btn_h, btn_h })) {
            s.shows_panel = !s.shows_panel;
        }
        u.sameLine(.{});
        if (chipButton(u, s.settings.scenario.label(), true, .{ 0, btn_h })) {
            switchScenario(s, s.settings.scenario.next());
        }
        u.sameLine(.{});
        if (chipButton(u, if (s.is_paused) "play" else "pause", s.is_paused, .{ 0, btn_h })) {
            s.is_paused = !s.is_paused;
        }
        u.sameLine(.{});
        if (chipButton(u, "reset", false, .{ 0, btn_h })) {
            spawn(s, true);
        }
        u.sameLine(.{});
        if (s.runs_on_twin) {
            u.text("CPU {d:.0} fps", .{s.pace.frames_per_second});
        } else {
            u.text("{d:.0} fps  {d:.0} step/s", .{ s.pace.frames_per_second, s.pace.steps_per_second });
        }
    }

    if (!s.shows_panel) {
        return;
    }

    const panel_w: f32 = if (portrait) win[0] else clamp(win[0] * 0.36, 300, 380);
    const panel_h: f32 = if (portrait)
        @min(win[1] * 0.48, 340)
    else
        @min(win[1] - bar_h - page_button_room, 460);
    const panel_y: f32 = if (portrait) win[1] - panel_h else bar_h;

    u.setNextWindowPos(.{ 0, panel_y }, .{});
    u.setNextWindowSize(.{ panel_w, panel_h }, .{});
    if (u.window("fluid_panel", .{
        .flags = .{ .no_move = true, .no_resize = true, .no_title_bar = true },
    })) |window| {
        defer window.close();
        const tabs = [_]Tab{ .play, .fluid, .forces, .look, .more };
        const tab_names = [_][:0]const u8{ "play", "fluid", "forces", "look", "more" };
        const avail: f32 = u.getContentRegionAvail()[0];
        const gap: f32 = 2.0;
        const tab_w: f32 = (avail - gap * 4.0) / 5.0;
        const h: f32 = rowHeight(u);
        u.pushStyle("item_spacing", Vec2{ gap, u.style().item_spacing[1] });
        for (tabs, tab_names, 0..) |tab, name, idx| {
            if (idx > 0) {
                u.sameLine(.{});
            }
            if (chipButton(u, name, s.active_tab == tab, .{ tab_w, h })) {
                s.active_tab = tab;
            }
        }
        u.popStyle();

        switch (s.active_tab) {
            .play => showPlayTab(u, s),
            .fluid => showFluidTab(u, s),
            .forces => showForcesTab(f, u, s),
            .look => showLookTab(u, s),
            .more => showMoreTab(u, s),
        }
    }
}

fn update(f: *z.Frame, s: *State) void {
    syncPhoneMode(f, s);
    const u: Ui = s.ui_host.begin(f);
    const is_on_panel: bool = u.wantCaptureMouse();
    readKeyboard(f, s);
    readPaddleKeys(f, s);
    showInterface(f, u, s);
    moveCamera(f, s, is_on_panel);
    advance(f, s, is_on_panel);
    if (s.shows_panel and s.active_tab == .more and s.pace.is_fresh) {
        measureDiagnostics(s);
    }
    maybeLogTimings(s);
    drawWorld(f, s);

    z.beginDrawing(f.gl);
    defer z.endDrawing(f.gl);
    s.canvas.draw(f);
    s.ui_host.render(f);
}

pub const app: z.AppSpec(State) = .{
    .memory = .managed,
    .manages_own_frame = true,
    .config = .{
        .window = .{
            .title = "zimr - 3D GPU Fluid & Rapids",
            .width = 960,
            .height = 600,
            .scale_mode = .responsive,
        },
        .max_frames_per_second = 60,
    },
    .init = initState,
    .deinit = deinit,
    .update = update,
};
