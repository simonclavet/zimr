//! examples/flow_player - Geno, playing what a kinematic flow dreams up.
//!
//! WHAT YOU ARE LOOKING AT
//!
//! Motion no actor performed. A flow (flow matching on motion capture: `tools/geno_trainer.zig`'s flow alone) was
//! trained on LAFAN1's walks, runs, dances and get-ups, then asked for rollouts - each a minute of motion sampled from
//! noise, one chunk after another, from a pose of the takes. This page plays those rollouts on Geno's skinned mesh,
//! one after another: if the flow learned the takes' distribution, the character walks, runs, dances, falls and gets
//! up again, and changes from one to the other as an actor might. Nothing here corrects the motion - no IK, no foot
//! locking, no physics - but the lift below, so what slides or shakes, the flow made.
//!
//! THE ROLLOUTS arrive packed (`tools/flow_pack.zig`: one frame in two of the flow's sixty a second, every channel a
//! 16-bit step between its rollout's extremes), in the asset table's `flow_rollouts` - a sample in the tree, a run's
//! own in the page `build_night_page.ps1` builds. The page rebuilds one rollout's BVH data at a time and plays it
//! between its frames - each bone's place and turn blended between the two frames it falls between - so thirty frames
//! a second play as smoothly as sixty.
//!
//! THE LIFT is `geno_fit`'s: Geno's fitted collision shapes posed on every frame, and the character raised by however
//! far the lowest of them is under the floor, widened and smoothed over a quarter second. The flow was trained on
//! the actors' bodies; Geno's limbs are a little thicker, and lying down they would otherwise sink into the ground.
//! Turn it off to see the flow's own heights.

const std = @import("std");
const z = @import("zimr");
const zm = @import("zm");
const _usize = zm._usize;
const common = @import("example_common");
const ui = z.ui;
const codecs = z.codecs;
const d3 = z.draw3d;
const fitted = z.robot_geno_shapes;

/// A wasm safety trap is a bare `RuntimeError: unreachable` without this - no message, no line.
pub const panic = std.debug.FullPanic(common.reportPanic);

const Allocator = std.mem.Allocator;
const Random = std.Random;
const eql = std.mem.eql;
const readInt = std.mem.readInt;
const Color = zm.Color;
const Camera3D = zm.Camera3D;
const Vec = zm.Vec;
const Mat = zm.Mat;
const Quat = zm.Quat;
const vec = zm.vec;
const _f32 = zm._f32;
const trunci = zm.trunci;
const clamp = zm.clamp;
const splat = zm.splat;
const mulMat = zm.mulMat;
const qmul = zm.qmul;
const rotate = zm.rotate;
const conjugate = zm.conjugate;
const translation = zm.translation;
const scaling = zm.scaling;
const exp = zm.exp;
const identity = zm.identity;
const inverse = zm.inverse;
const matFromQuat = zm.matFromQuat;
const translationV = zm.translationV;
const lerp = zm.lerp;
const slerp = zm.slerp;

const bind_bvh = @import("assets").geno_bind.bytes();
/// Geno's own mesh and skin weights. Only the mesh is taken from it: the pose comes from the rollout, and each
/// bone's bind frame from this page's own kinematics of the bind file.
const geno_fbx = @import("assets").geno_fbx.bytes();
/// The flow's rollouts, packed by `tools/flow_pack.zig`.
const rollouts_bin = @import("assets").flow_rollouts.bytes();
const roboto_mono_ttf = @embedFile("roboto_mono_ttf");

const bg: Color = .{ .r = 22, .g = 24, .b = 30, .a = 255 };
const ground_col: Color = .{ .r = 74, .g = 80, .b = 92, .a = 255 };
const line_col: Color = .{ .r = 98, .g = 106, .b = 120, .a = 255 };
const bone_col: Color = .{ .r = 230, .g = 210, .b = 120, .a = 255 };
const skin_col: Color = .{ .r = 225, .g = 205, .b = 190, .a = 255 };

/// The rollouts are in centimetres; everything here is metres.
const cm: f32 = 0.01;
/// The floor's lines: this far apart, this many each way from the square under the character.
const line_spacing: f32 = 0.5;
const lines_each_way: i32 = 16;
/// How quickly the camera catches up with the character: the share of the gap closed in a second, as a rate.
const follow_rate: f32 = 3.0;
/// The height the camera looks at above the character's hips' ground point.
const look_height: f32 = 0.9;

/// The packed file's first eight bytes (`tools/flow_pack.zig`).
const pack_magic: []const u8 = "ZFLOWRL1";

fn readU32(bytes: []const u8, at: usize) usize {
    return readInt(u32, bytes[at..][0..4], .little);
}

fn readF32(bytes: []const u8, at: usize) f32 {
    const bits: u32 = readInt(u32, bytes[at..][0..4], .little);
    return @bitCast(bits);
}

/// Where one rollout lies in the packed file: its frames, and the byte its lowest values start at.
const RolloutPlace = struct {
    frame_count: usize,
    first_byte: usize,
};

/// The packed rollouts, read: the skeleton (from the header, a BVH of one frame), the clock, and where each
/// rollout lies. Memory: `skeleton` its own, `places` with the `gpa` given to `deinit`.
const Pack = struct {
    skeleton: codecs.bvh.Data,
    channel_count: usize,
    frame_seconds: f32,
    places: []RolloutPlace,

    fn read(gpa: Allocator, bytes: []const u8) !Pack {
        const has_magic: bool = bytes.len > pack_magic.len and eql(u8, bytes[0..pack_magic.len], pack_magic);
        if (!has_magic) {
            return error.NotAFlowPack;
        }
        var at: usize = pack_magic.len;
        const header_len: usize = readU32(bytes, at);
        at += 4;
        var skeleton: codecs.bvh.Data = try codecs.bvh.parse(gpa, bytes[at..][0..header_len], null);
        errdefer skeleton.deinit();
        at += header_len;
        const channel_count: usize = readU32(bytes, at);
        const rollout_count: usize = readU32(bytes, at + 4);
        const frame_seconds: f32 = readF32(bytes, at + 8);
        at += 12;
        if (channel_count != skeleton.channel_count) {
            return error.PackChannelsDisagree;
        }
        const places: []RolloutPlace = try gpa.alloc(RolloutPlace, rollout_count);
        errdefer gpa.free(places);
        for (places) |*place| {
            const frame_count: usize = readU32(bytes, at);
            place.* = .{ .frame_count = frame_count, .first_byte = at + 4 };
            // Its lowest values and steps (four bytes each a channel), then two bytes a channel a frame.
            at += 4 + 8 * channel_count + 2 * channel_count * frame_count;
        }
        if (at != bytes.len) {
            return error.PackLengthDisagrees;
        }
        const pack: Pack = .{
            .skeleton = skeleton,
            .channel_count = channel_count,
            .frame_seconds = frame_seconds,
            .places = places,
        };
        return pack;
    }

    fn deinit(pack: *Pack, gpa: Allocator) void {
        gpa.free(pack.places);
        pack.skeleton.deinit();
    }

    /// Rollout `index` as a clip: its values rebuilt from the packed steps, handed to the BVH loader with the
    /// skeleton's joints. Memory: the clip with `gpa` (`d3.unloadBvhSkeletalClip`); the values freed before return.
    fn clipOf(
        pack: Pack,
        gpa: Allocator,
        bytes: []const u8,
        index: usize,
    ) !d3.BvhSkeletalClip {
        const place: RolloutPlace = pack.places[index];
        const channels: usize = pack.channel_count;
        const values: []f32 = try gpa.alloc(f32, place.frame_count * channels);
        defer gpa.free(values);
        const lowest_at: usize = place.first_byte;
        const steps_at: usize = lowest_at + 4 * channels;
        const stored_at: usize = steps_at + 4 * channels;
        for (0..place.frame_count) |frame| {
            const row: []f32 = values[frame * channels ..][0..channels];
            for (row, 0..) |*value, channel| {
                const lowest: f32 = readF32(bytes, lowest_at + 4 * channel);
                const step: f32 = readF32(bytes, steps_at + 4 * channel);
                const stored: u16 = readInt(u16, bytes[stored_at + 2 * (frame * channels + channel) ..][0..2], .little);
                value.* = lowest + step * _f32(stored);
            }
        }
        // The skeleton's joints, with this rollout's motion: the loader reads the joints, the counts, the clock and
        // the motion, never the arena.
        const data: codecs.bvh.Data = .{
            .arena = pack.skeleton.arena,
            .joints = pack.skeleton.joints,
            .frame_count = place.frame_count,
            .channel_count = channels,
            .frame_time = pack.frame_seconds,
            .motion = values,
        };
        return d3.loadBvhSkeletalClip(gpa, data);
    }
};

/// One clip, loaded and ready to pose: its bones' places and turns this frame (and the next frame's, to blend), and
/// for each fitted shape its bone. Memory: with the `gpa` given to `unloadCapture`.
const Capture = struct {
    clip: d3.BvhSkeletalClip,
    positions: []Vec,
    rotations: []Quat,
    next_positions: []Vec,
    next_rotations: []Quat,
    bone_of: []i32,
    /// How far to raise the character on each frame so no shape is below the floor (`planLift`).
    lift: []f32,

    fn frames(self: Capture) usize {
        return trunci(usize, _f32(@max(self.clip.animation.keyframeCount, 1)));
    }
};

/// A fitted shape, expressed in its bone's own frame.
const Placed = struct {
    shape: fitted.Shape,
    a: Vec,
    b: Vec,
    radius: f32,
    rotation: Quat,
    half: Vec,
};

const State = struct {
    gpa: Allocator,
    font: z.Font,
    ui_host: z.UiHost,
    cam: z.OrbitCamera,
    cube: z.Mesh,
    transform: [1]Mat,

    pack: Pack,
    placed: [fitted.geoms.len]Placed,
    /// The rollout on show, and where in it: seconds from its start.
    capture: Capture,
    which: usize = 0,
    seconds: f32 = 0,
    speed: f32 = 1.0,
    playing: bool = true,
    follow: bool = true,
    lifted: bool = true,
    show_mesh: bool = true,
    show_bones: bool = false,
    /// The pseudo-random draw for the "random" button.
    random: Random.DefaultPrng,

    /// Geno's mesh, and what it takes to skin it with a rollout - every rollout shares one skeleton, so once.
    geno: d3.FbxModel,
    /// Per model bone: the rollout bone that carries it - its own, or its nearest carried ancestor.
    carrier: []usize,
    /// Per model bone: that carrier's bind-pose frame, undone.
    unbind: []Mat,
    skin: []Mat,
    rest: [][]f32,
    rest_normals: [][]f32,
    posed: [][]f32,
    posed_normals: [][]f32,
};

fn boneIndex(clip: d3.BvhSkeletalClip, name: []const u8) ?usize {
    for (0..clip.boneCount()) |i| {
        if (eql(u8, clip.boneName(i), name)) {
            return i;
        }
    }
    return null;
}

/// `clip` made ready to pose. Memory: with `gpa` (`unloadCapture`); the clip is the capture's from here.
fn captureOf(gpa: Allocator, clip: d3.BvhSkeletalClip) !Capture {
    const count: usize = clip.boneCount();
    const positions: []Vec = try gpa.alloc(Vec, count);
    errdefer gpa.free(positions);
    const rotations: []Quat = try gpa.alloc(Quat, count);
    errdefer gpa.free(rotations);
    const next_positions: []Vec = try gpa.alloc(Vec, count);
    errdefer gpa.free(next_positions);
    const next_rotations: []Quat = try gpa.alloc(Quat, count);
    errdefer gpa.free(next_rotations);
    const bone_of: []i32 = try gpa.alloc(i32, fitted.geoms.len);
    errdefer gpa.free(bone_of);
    const frame_count: usize = @intCast(@max(clip.animation.keyframeCount, 1));
    const lift: []f32 = try gpa.alloc(f32, frame_count);
    @memset(lift, 0.0);
    for (fitted.geoms, 0..) |geom, g| {
        bone_of[g] = -1;
        for (0..count) |i| {
            if (eql(u8, clip.boneName(i), geom.bone)) {
                bone_of[g] = @intCast(i);
                break;
            }
        }
    }
    const capture: Capture = .{
        .clip = clip,
        .positions = positions,
        .rotations = rotations,
        .next_positions = next_positions,
        .next_rotations = next_rotations,
        .bone_of = bone_of,
        .lift = lift,
    };
    return capture;
}

fn unloadCapture(gpa: Allocator, capture: Capture) void {
    gpa.free(capture.lift);
    gpa.free(capture.bone_of);
    gpa.free(capture.next_rotations);
    gpa.free(capture.next_positions);
    gpa.free(capture.rotations);
    gpa.free(capture.positions);
    d3.unloadBvhSkeletalClip(gpa, capture.clip);
}

fn toVec(v: [3]f32) Vec {
    return vec(v[0], v[1], v[2]);
}

/// The lowest point any fitted shape reaches, with the capture posed at its current frame.
fn lowestShape(s: *const State, capture: *const Capture) f32 {
    var low: f32 = 1.0e9;
    for (s.placed, 0..) |shape, g| {
        const bone: i32 = capture.bone_of[g];
        if (bone < 0) {
            continue;
        }
        const at: Vec = capture.positions[@intCast(bone)] * splat(cm);
        const turn: Quat = capture.rotations[@intCast(bone)];
        switch (shape.shape) {
            .capsule => {
                const a: Vec = at + rotate(turn, shape.a);
                const b: Vec = at + rotate(turn, shape.b);
                low = @min(low, @min(a[1], b[1]) - shape.radius);
            },
            .box => {
                const centre: Vec = at + rotate(turn, shape.a);
                const facing: Quat = qmul(turn, shape.rotation);
                for ([_]f32{ -1, 1 }) |sx| {
                    for ([_]f32{ -1, 1 }) |sy| {
                        for ([_]f32{ -1, 1 }) |sz| {
                            const corner: Vec = centre + rotate(facing, shape.half * vec(sx, sy, sz));
                            low = @min(low, corner[1]);
                        }
                    }
                }
            },
        }
    }
    return low;
}

/// How far to raise the character on every frame (`geno_fit`'s plan): each frame's need - however far its lowest
/// shape is under the floor - widened to the largest need a quarter second around it, then smoothed by a Gaussian as
/// wide, never below the frame's own need.
fn planLift(gpa: Allocator, s: *const State, capture: *Capture) !void {
    const n: usize = capture.lift.len;
    const need: []f32 = try gpa.alloc(f32, n);
    defer gpa.free(need);
    for (0..n) |frame| {
        d3.bvhForwardKinematics(capture.clip, frame, capture.positions, capture.rotations);
        need[frame] = @max(0.0, -lowestShape(s, capture));
    }
    // A quarter second at the rollout's clock.
    const reach_seconds: f32 = 0.133;
    const reach: usize = @max(trunci(usize, @round(reach_seconds / capture.clip.frame_time)), 1);
    const wide: []f32 = try gpa.alloc(f32, n);
    defer gpa.free(wide);
    for (0..n) |frame| {
        var most: f32 = 0.0;
        const from: usize = frame -| reach;
        const to: usize = @min(n, frame + reach + 1);
        for (need[from..to]) |x| {
            most = @max(most, x);
        }
        wide[frame] = most;
    }
    const sigma: f32 = _f32(reach) / 3.0;
    for (0..n) |frame| {
        var sum: f32 = 0.0;
        var weight: f32 = 0.0;
        const from: usize = frame -| reach;
        const to: usize = @min(n, frame + reach + 1);
        for (from..to) |other| {
            const d: f32 = _f32(other) - _f32(frame);
            const w: f32 = exp(-0.5 * d * d / (sigma * sigma));
            sum += w * wide[other];
            weight += w;
        }
        capture.lift[frame] = @max(need[frame], sum / weight);
    }
}

/// Geno's mesh, and for each of its bones the rollouts' bone that carries it and where that carrier sat in the
/// bind pose: "undo the carrier's bind frame, apply its frame now".
fn loadMesh(gpa: Allocator, f: *z.Frame, s: *State, bind: *const Capture) !void {
    // Geno's normals need rebuilding: over half of the file's oppose their triangle's winding.
    s.geno = try d3.loadFbxModel(gpa, geno_fbx, .{ .recompute_normals = true, .scale = cm });
    const bones: usize = s.geno.clip.boneCount();
    s.skin = try gpa.alloc(Mat, bones);
    s.carrier = try gpa.alloc(usize, bones);
    s.unbind = try gpa.alloc(Mat, bones);
    const shown: *const Capture = &s.capture;
    for (0..bones) |b| {
        var at: i32 = @intCast(b);
        var found: ?usize = null;
        while (at >= 0) : (at = s.geno.clip.skeleton.bones[@intCast(at)].parent) {
            found = boneIndex(shown.clip, s.geno.clip.boneName(@intCast(at)));
            if (found != null) {
                break;
            }
        }
        const carrier: usize = found orelse 0;
        s.carrier[b] = carrier;
        const i: usize = boneIndex(bind.clip, shown.clip.boneName(carrier)) orelse 0;
        // Rotate, then translate: `mulMat(a, b)` applies b first.
        const world: Mat = mulMat(translationV(bind.positions[i] * splat(cm)), matFromQuat(bind.rotations[i]));
        s.unbind[b] = inverse(world);
    }
    const meshes: usize = @intCast(s.geno.model.meshCount);
    s.rest = try gpa.alloc([]f32, meshes);
    s.rest_normals = try gpa.alloc([]f32, meshes);
    s.posed = try gpa.alloc([]f32, meshes);
    s.posed_normals = try gpa.alloc([]f32, meshes);
    for (0..meshes) |m| {
        const mesh: z.Mesh = s.geno.model.meshes[m];
        const floats: usize = _usize(mesh.vertexCount) * 3;
        s.rest[m] = try gpa.dupe(f32, mesh.vertices[0..floats]);
        s.rest_normals[m] = try gpa.dupe(f32, mesh.normals[0..floats]);
        s.posed[m] = try gpa.alloc(f32, floats);
        s.posed_normals[m] = try gpa.alloc(f32, floats);
        // The instanced draw uploads lazily; skinning updates the GPU copy, so make one exist now.
        _ = z.uploadMeshGpu(f.gl, @ptrCast(&s.geno.model.meshes[m]));
    }
}

fn unloadMesh(gpa: Allocator, s: *State) void {
    for (0..s.rest.len) |m| {
        gpa.free(s.posed_normals[m]);
        gpa.free(s.posed[m]);
        gpa.free(s.rest_normals[m]);
        gpa.free(s.rest[m]);
    }
    gpa.free(s.posed_normals);
    gpa.free(s.posed);
    gpa.free(s.rest_normals);
    gpa.free(s.rest);
    gpa.free(s.unbind);
    gpa.free(s.carrier);
    gpa.free(s.skin);
    d3.unloadFbxModel(gpa, s.geno);
}

/// Geno's mesh on this frame's pose.
fn drawMesh(s: *State, gl: *z.WgpuGl) void {
    const capture: *const Capture = &s.capture;
    for (s.skin, 0..) |*matrix, b| {
        const k: usize = s.carrier[b];
        const world: Mat = mulMat(translationV(capture.positions[k] * splat(cm)), matFromQuat(capture.rotations[k]));
        matrix.* = mulMat(world, s.unbind[b]);
    }
    s.transform[0] = identity();
    for (0..s.rest.len) |m| {
        d3.skinMeshCpu(s.geno.model.meshes[m], s.rest[m], s.rest_normals[m], s.skin, s.posed[m], s.posed_normals[m]);
        z.updateMeshGpu(gl, s.geno.model.meshes[m]);
        z.drawMeshInstanced(gl, @ptrCast(&s.geno.model.meshes[m]), &s.transform, skin_col);
    }
}

/// The rollout's own skeleton: a line from every joint to its parent.
fn drawBones(gl: *z.WgpuGl, capture: *const Capture) void {
    for (0..capture.clip.boneCount()) |i| {
        const parent: i32 = capture.clip.skeleton.bones[i].parent;
        if (parent < 0) {
            continue;
        }
        const here: Vec = capture.positions[i] * splat(cm);
        const up: Vec = capture.positions[@intCast(parent)] * splat(cm);
        z.drawLine3D(gl, here, up, bone_col);
    }
}

/// The floor under the character wherever the rollout has taken it: a slab, and lines every half metre around the
/// square the character stands over - they slide by as it travels.
fn drawFloor(s: *State, gl: *z.WgpuGl, around: Vec) void {
    const centre_x: f32 = @round(around[0] / line_spacing) * line_spacing;
    const centre_z: f32 = @round(around[2] / line_spacing) * line_spacing;
    const reach: f32 = _f32(lines_each_way) * line_spacing;
    s.transform[0] = mulMat(translation(centre_x, -0.1, centre_z), scaling(2.0 * reach, 0.2, 2.0 * reach));
    z.drawMeshInstanced(gl, &s.cube, &s.transform, ground_col);
    // Just above the slab, so the lines are not lost in it.
    const height: f32 = 0.002;
    var line: i32 = -lines_each_way;
    while (line <= lines_each_way) : (line += 1) {
        const offset: f32 = _f32(line) * line_spacing;
        const along_x: f32 = centre_x + offset;
        const along_z: f32 = centre_z + offset;
        z.drawLine3D(gl, vec(along_x, height, centre_z - reach), vec(along_x, height, centre_z + reach), line_col);
        z.drawLine3D(gl, vec(centre_x - reach, height, along_z), vec(centre_x + reach, height, along_z), line_col);
    }
}

/// Show rollout `index` from its start: its clip rebuilt, its lift planned, the camera moved to it.
fn showRollout(s: *State, index: usize) !void {
    const clip: d3.BvhSkeletalClip = try s.pack.clipOf(s.gpa, rollouts_bin, index);
    var capture: Capture = captureOf(s.gpa, clip) catch |err| {
        d3.unloadBvhSkeletalClip(s.gpa, clip);
        return err;
    };
    planLift(s.gpa, s, &capture) catch |err| {
        unloadCapture(s.gpa, capture);
        return err;
    };
    unloadCapture(s.gpa, s.capture);
    s.capture = capture;
    s.which = index;
    s.seconds = 0;
    d3.bvhForwardKinematics(capture.clip, 0, capture.positions, capture.rotations);
    const hips: Vec = capture.positions[0] * splat(cm);
    s.cam.target = vec(hips[0], look_height, hips[2]);
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    s.* = .{
        .gpa = gpa,
        .font = try z.loadFont(f, gpa, roboto_mono_ttf, 16),
        .ui_host = undefined,
        .cam = z.OrbitCamera.init(vec(0.0, look_height, 0), 3.6),
        .cube = try z.genMeshCube(gpa, 1.0, 1.0, 1.0),
        .transform = .{zm.identity()},
        .pack = try Pack.read(gpa, rollouts_bin),
        .placed = undefined,
        .capture = undefined,
        .random = Random.DefaultPrng.init(0x5eed_f10e),
        .geno = undefined,
        .carrier = &.{},
        .unbind = &.{},
        .skin = &.{},
        .rest = &.{},
        .rest_normals = &.{},
        .posed = &.{},
        .posed_normals = &.{},
    };
    s.ui_host = z.UiHost.init(gpa, s.font);
    // The bind pose through the same kinematics the rollouts go through: each shape's bone frame there is what the
    // shape is attached in, and each bone's frame there is what the skin undoes.
    var bind_data: codecs.bvh.Data = try codecs.bvh.parse(gpa, bind_bvh, null);
    defer bind_data.deinit();
    const bind: Capture = try captureOf(gpa, try d3.loadBvhSkeletalClip(gpa, bind_data));
    defer unloadCapture(gpa, bind);
    d3.bvhForwardKinematics(bind.clip, 0, bind.positions, bind.rotations);
    for (fitted.geoms, 0..) |geom, g| {
        const bone: i32 = bind.bone_of[g];
        const at: Vec = if (bone >= 0) bind.positions[@intCast(bone)] * splat(cm) else vec(0, 0, 0);
        const turn: Quat = if (bone >= 0) bind.rotations[@intCast(bone)] else zm.qidentity();
        const undo: Quat = conjugate(turn);
        s.placed[g] = .{
            .shape = geom.shape,
            .a = rotate(undo, toVec(geom.a) - at),
            .b = rotate(undo, toVec(geom.b) - at),
            .radius = geom.radius,
            .rotation = qmul(undo, .{ geom.rotation[0], geom.rotation[1], geom.rotation[2], geom.rotation[3] }),
            .half = toVec(geom.half),
        };
    }
    // The first rollout gives the skeleton the mesh is bound to; `showRollout` then plans its lift and aims the camera.
    const first_clip: d3.BvhSkeletalClip = try s.pack.clipOf(gpa, rollouts_bin, 0);
    s.capture = try captureOf(gpa, first_clip);
    try loadMesh(gpa, f, s, &bind);
    try showRollout(s, 0);
}

fn deinit(gpa: Allocator, s: *State) void {
    unloadMesh(gpa, s);
    unloadCapture(gpa, s.capture);
    s.pack.deinit(gpa);
    z.unloadMesh(gpa, s.cube);
    s.ui_host.deinit();
    z.unloadFont(gpa, s.font);
}

/// The panel: which rollout, how far in, and the controls. Returns whether the UI holds the pointer.
///
/// SIZED TO THE VIEWPORT, as `cartpole`'s: this page is meant for a phone, where a panel in pixels is unreadable. On a
/// narrow screen it spans the width, about 30 characters across - its widest line, "rollout 12 of 24, 37.5 s of 60",
/// is 31 - and on a wide one it floats at a third of it.
fn drawPanel(s: *State, f: *z.Frame) bool {
    const u: ui.Ui = s.ui_host.begin(f);
    const captured: bool = u.wantCaptureMouse();
    const viewport_w: f32 = f.window.widthf();
    const narrow: bool = ui.Ui.isNarrow(viewport_w);
    const panel_w: f32 = if (narrow) viewport_w - 16 else @min(400.0, viewport_w * 0.32);
    _ = u.scaleToViewport(panel_w, if (narrow) 32.0 else 24.0);
    u.setNextWindowPos(.{ 8, 8 }, .{});
    u.setNextWindowSize(.{ panel_w, 0 }, .{});
    if (u.window("A flow's dreams", .{})) |window| {
        defer window.close();
        const rollout_count: usize = s.pack.places.len;
        const rollout_seconds: f32 = _f32(s.capture.frames()) * s.capture.clip.frame_time;
        u.text("rollout {d} of {d}, {d:.1} s of {d:.0}", .{ s.which + 1, rollout_count, s.seconds, rollout_seconds });
        var wanted: ?usize = null;
        if (u.button("next", .{})) {
            wanted = (s.which + 1) % rollout_count;
        }
        u.sameLine(.{});
        if (u.button("random", .{})) {
            const drawn: usize = s.random.random().uintLessThan(usize, rollout_count);
            wanted = drawn;
        }
        u.sameLine(.{});
        if (u.button("again", .{})) {
            s.seconds = 0;
        }
        _ = u.slider("speed", &s.speed, .{ .min = 0.25, .max = 2.0, .fmt = "{d:.2}" });
        _ = u.checkbox("play", &s.playing);
        u.sameLine(.{});
        _ = u.checkbox("follow", &s.follow);
        u.sameLine(.{});
        _ = u.checkbox("lift", &s.lifted);
        _ = u.checkbox("mesh", &s.show_mesh);
        u.sameLine(.{});
        _ = u.checkbox("bones", &s.show_bones);
        u.text("sampled from noise - no actor", .{});
        if (wanted) |index| {
            // A rollout that cannot be rebuilt leaves the one on show, paused.
            showRollout(s, index) catch {
                s.playing = false;
            };
        }
    }
    return captured;
}

/// The capture posed `seconds` into its rollout: the two frames around that moment, each bone's place and turn
/// blended between them, and the lift too.
fn poseAt(s: *State, seconds: f32) void {
    const capture: *Capture = &s.capture;
    const frames: usize = capture.frames();
    const at_frame: f32 = clamp(seconds / capture.clip.frame_time, 0.0, _f32(frames - 1));
    const before: usize = @floor(at_frame);
    const after: usize = @min(before + 1, frames - 1);
    const share: f32 = at_frame - _f32(before);
    d3.bvhForwardKinematics(capture.clip, before, capture.positions, capture.rotations);
    d3.bvhForwardKinematics(capture.clip, after, capture.next_positions, capture.next_rotations);
    for (
        capture.positions,
        capture.rotations,
        capture.next_positions,
        capture.next_rotations,
    ) |*p, *r, next_p, next_r| {
        p.* = lerp(p.*, next_p, share);
        r.* = slerp(r.*, next_r, share);
    }
    if (s.lifted) {
        // In the rollout's centimetres.
        const raise: f32 = (capture.lift[before] * (1.0 - share) + capture.lift[after] * share) / cm;
        for (capture.positions) |*p| {
            p.*[1] += raise;
        }
    }
}

fn update(f: *z.Frame, s: *State) void {
    const dt: f32 = if (f.time.delta_time > 0 and f.time.delta_time < 0.2) f.time.delta_time else 0.0;
    const rollout_seconds: f32 = _f32(s.capture.frames()) * s.capture.clip.frame_time;
    if (s.playing) {
        s.seconds += dt * s.speed;
        const is_over: bool = s.seconds >= rollout_seconds;
        if (is_over) {
            // On to the next: the rollouts were sampled independently, so any order is one of the flow's.
            showRollout(s, (s.which + 1) % s.pack.places.len) catch {
                s.seconds = 0;
            };
        }
    }
    poseAt(s, s.seconds);
    const hips: Vec = s.capture.positions[0] * splat(cm);
    if (s.follow) {
        const wanted: Vec = vec(hips[0], look_height, hips[2]);
        const share: f32 = 1.0 - exp(-follow_rate * dt);
        s.cam.target = lerp(s.cam.target, wanted, share);
    }

    z.clearViewport(f, bg);
    defer s.ui_host.render(f);
    const captured: bool = drawPanel(s, f);
    const cam: Camera3D = s.cam.update(f, captured, .{ .min_distance = 1.0, .max_distance = 14.0 });
    const gl = f.gl;
    z.beginMode3D(gl, cam);
    drawFloor(s, gl, hips);
    if (s.show_bones) {
        drawBones(gl, &s.capture);
    }
    if (s.show_mesh) {
        drawMesh(s, gl);
    }
    z.endMode3D(gl);
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - a flow's dreams, on Geno",
            .width = 960,
            .height = 540,
            .scale_mode = .responsive,
            .depth_format = .depth24_plus,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
