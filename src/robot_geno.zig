//! robot_geno - Geno's own measurements, as the robot's.
//!
//! WHY THIS FILE EXISTS
//!
//! The captures we train on are the LaFAN *resolved* set: already retargeted onto the Geno character
//! by the people who published it. Every one of their 35 joints is a Geno joint - Geno has 40 more,
//! all fingers - and their bone offsets agree with Geno's to under two millimetres. So a robot built
//! from Geno's own skeleton needs no retargeting at all: tracking a capture becomes copying its joint
//! rotations, with nothing to align and nothing to tune.
//!
//! That matters beyond tidiness. A retarget that matches SEGMENT DIRECTIONS silently rotates anything
//! whose rest orientation differs, and the foot is exactly such a thing: in Geno's rest pose the line
//! from ankle to toe DESCENDS about 22 degrees, because the toe joint sits below the ankle and a mocap
//! skeleton has no heel at all. A robot whose foot segment is horizontal inherits that 22 degrees as
//! sole tilt, and then cannot stand on the reference it is asked to follow. Built from these
//! measurements, the anatomy is inside the model instead of being fought by it.
//!
//! WHAT IS HERE
//!
//!   - **R1, the skeleton.** The bind pose (the A-pose the mesh is skinned in) and the stance pose (a
//!     T-pose) as the viewer ships them, parsed into bones with parents and offsets IN METRES - Geno's
//!     files are centimetres, y-up - and every bone's rotation, both in the world and relative to its
//!     parent.
//!   - **R2, the rest pose.** Which pose the robot calls "no rotation" (bind - see `rest_pose` for
//!     why), and the two small functions the whole robot will rest on: a pose's joint rotations
//!     measured away from rest (`jointFromLocal`, which is all retargeting is now) and the kinematics
//!     that turn them back into a pose (`restForward`).
//!   - **R3, the mesh and the sole.** Geno's skinned mesh read whole (`readMesh`), and the plane each
//!     foot stands on derived from it (`solePlane`) - so the robot's feet are placed from the body they
//!     copy, not from a guess.
//!   - **R5, mass and inertia.** The volume inside the skin, measured (`measureVolume`), and shared out
//!     between the bones: every segment's mass, centre and inertia tensor - cut at the joints the way
//!     the anthropometry tables cut them (`Partition.joint_planes`, R5b).
//!
//!   - **R6, joint ranges.** How far every joint actually turns across the tracking set's four clips -
//!     total, swing and twist, each limit holding 99.5 % of the frames, the rarer extremes named.
//!
//!   - **R6b, the model.** All of the above written out as MJCF the engine loads (`writeModel`): the
//!     kinematic tree in the bind pose, ball joints with measured limits, the body's own masses.
//!
//! The shapes, the floor and the actuators follow, one measured step at a time.

const std = @import("std");
const report = @import("test_report.zig");
const zm = @import("zm");
const codecs = @import("codecs.zig");
const character_flow = @import("character_flow.zig");
/// The task's clip format - a copied clip is one, exactly as an IK-baked clip is.
const dance = @import("robot_dance.zig");
/// SuperTrack's learner on the CPU: the latent world model and the policy trained through it.
const latent = @import("robot_latent.zig");
/// DReCon's observation and action layer, and the SAC agent - for the model-free trials on Geno (S2b).
const robot_policy = @import("robot_policy.zig");
const robot_gym = @import("robot_gym.zig");
/// The task's servo - the law a policy acts through - which Geno must be driven by unchanged (R8a).
const robot_ground = @import("robot_ground.zig");
const robot_track = @import("robot_track.zig");
const gradient = @import("robot_track_gradient.zig");
const rbt = @import("robot");
/// The stable spring both servo laws share.
const robot_maximal = @import("robot_maximal.zig");
/// The collision shapes `tools/geno_fit.py` fitted to Geno's mesh (R4), in bind-pose world coordinates.
const shapes = @import("robot_geno_shapes.zig");
/// The asset table's rows (assets/assets.zon) this file reads: Geno's model, his bind pose and his captures, by
/// `GenoTask` and the tests, and his mesh, by the tests. A program that makes a task gives its build an `assets`
/// module with the task's rows (st_bench's, in build.zig); one that does not - the trainer - needs none, since Zig
/// resolves the import only where code that reads it is compiled.
const assets = @import("assets");

const Allocator = std.mem.Allocator;
const bufPrint = std.fmt.bufPrint;
const ArrayList = std.ArrayList;
const Io = std.Io;
const Random = std.Random;
const testing_allocator = std.testing.allocator;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const ArenaAllocator = std.heap.ArenaAllocator;
const indexOf = std.mem.indexOf;
const indexOfScalar = std.mem.indexOfScalar;
const copyForwards = std.mem.copyForwards;
const readInt = std.mem.readInt;
const sortSlice = std.mem.sort;
const Vec = zm.Vec;
const Quat = zm.Quat;
const vec = zm.vec;
const assertf = zm.assertf;
const splat = zm.splat;
const qmul = zm.qmul;
const rotate = zm.rotate;
const qidentity = zm.qidentity;
const conjugate = zm.conjugate;
const dot3 = zm.dot3;
const normalize3 = zm.normalize3;
const dot4 = zm.dot4;
const normalize4 = zm.normalize4;
const isFinite = zm.isFinite;
const atan2Rad = zm.atan2Rad;
const trunci = zm.trunci;
const inf = zm.inf;
const _f32 = zm._f32;
const pow = zm.pow;
const _f64 = zm._f64;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const radFromDeg = zm.radFromDeg;
const degFromRad = zm.degFromRad;
const quatFromTo = zm.quatFromTo;
const cross = zm.cross;
const quatToEulerXYZ = zm.quatToEulerXYZ;
const quatToEulerZXY = zm.quatToEulerZXY;
const asinRad = zm.asinRad;
const acosRad = zm.acosRad;
const cosTurns = zm.cosTurns;
const clamp = zm.clamp;
const pi = zm.pi;
const length3 = zm.length3;

/// Geno's files are in centimetres; everything in zimr is metres.
pub const cm: f32 = 0.01;

/// One bone of the skeleton: what it is called, whose child it is, and where it sits in its parent's
/// frame when nothing is rotated.
pub const Bone = struct {
    name: []const u8,
    /// Index of the parent bone, or -1 for the root.
    parent: i32,
    /// The offset from the parent, in METRES.
    offset: Vec,
};

/// A pose of the skeleton: every bone's world position and rotation, with the skeleton it came from.
pub const Posed = struct {
    bones: []Bone,
    /// Every bone's place in the world, in metres.
    positions: []Vec,
    /// Every bone's rotation in the WORLD.
    rotations: []Quat,
    /// Every bone's OWN rotation - the one its channels spell out, relative to its parent. The robot
    /// is built from these (its body frames are the rest pose's locals, R2), and copying a capture onto
    /// it is comparing a capture's locals with the rest's, joint by joint.
    locals: []Quat,
    names: [][]u8,

    pub fn deinit(self: *Posed, gpa: Allocator) void {
        for (self.names) |name| {
            gpa.free(name);
        }
        gpa.free(self.names);
        gpa.free(self.locals);
        gpa.free(self.rotations);
        gpa.free(self.positions);
        gpa.free(self.bones);
    }

    /// The bone with this exact name, or null. Names are Geno's own ("LeftFoot", "LeftToeBase").
    pub fn find(self: Posed, want: []const u8) ?usize {
        for (self.bones, 0..) |bone, i| {
            if (eql(u8, bone.name, want)) {
                return i;
            }
        }
        return null;
    }

    /// Where a named bone sits, in metres.
    pub fn at(self: Posed, want: []const u8) ?Vec {
        return if (self.find(want)) |i| self.positions[i] else null;
    }
};

/// One channel of a BVH frame, applied to a joint's local place and turn: a position channel SETS its
/// coordinate (centimetres in, metres out), a rotation channel COMPOSES onto the turn so far. Rotations
/// go on in the order the file lists them - files disagree (ZYX, XYZ and ZXY all occur in the wild), so
/// that order is read from each file, never assumed.
fn applyChannel(channel: codecs.bvh.Channel, value: f32, local: *Vec, turn: *Quat) void {
    switch (channel) {
        .x_position => local.*[0] = value * cm,
        .y_position => local.*[1] = value * cm,
        .z_position => local.*[2] = value * cm,
        .x_rotation => turn.* = qmul(turn.*, quatFromAxisAngle(vec(1, 0, 0), radFromDeg(value))),
        .y_rotation => turn.* = qmul(turn.*, quatFromAxisAngle(vec(0, 1, 0), radFromDeg(value))),
        .z_rotation => turn.* = qmul(turn.*, quatFromAxisAngle(vec(0, 0, 1), radFromDeg(value))),
    }
}

/// Read one of Geno's pose files - the bind pose or the stance - into bones and their world places.
/// The file's single frame IS the pose; its hierarchy is the skeleton.
///
/// The kinematics are done here rather than borrowed from the renderer's, because this file belongs to
/// the shader-free tier that the robot's tests run in - and because the offsets then come straight out
/// of the file instead of being recovered from a pose.
pub fn readPose(gpa: Allocator, bytes: []const u8) !Posed {
    var data: codecs.bvh.Data = try codecs.bvh.parse(gpa, bytes, null);
    defer data.deinit();
    const count: usize = data.joints.len;
    assertf(count > 0, @src(), "readPose: a skeleton with no joints", .{});

    const positions: []Vec = try gpa.alloc(Vec, count);
    errdefer gpa.free(positions);
    const rotations: []Quat = try gpa.alloc(Quat, count);
    errdefer gpa.free(rotations);
    const locals: []Quat = try gpa.alloc(Quat, count);
    errdefer gpa.free(locals);
    const names: [][]u8 = try gpa.alloc([]u8, count);
    errdefer gpa.free(names);
    var made: usize = 0;
    errdefer for (names[0..made]) |name| {
        gpa.free(name);
    };
    const bones: []Bone = try gpa.alloc(Bone, count);
    errdefer gpa.free(bones);

    const frame: []const f32 = data.frame(0);
    var taken: usize = 0;
    for (data.joints, 0..) |joint, i| {
        names[i] = try gpa.dupe(u8, joint.name);
        made += 1;
        const offset: Vec = vec(joint.offset[0], joint.offset[1], joint.offset[2]) * splat(cm);
        bones[i] = .{ .name = names[i], .parent = joint.parent, .offset = offset };

        // The channels of this joint, in the order the file lists them - which is also the order the
        // rotations must be applied in. Files disagree (ZYX, XYZ and ZXY all occur in the wild), so the
        // order is read, never assumed.
        var local: Vec = offset;
        var turn: Quat = qidentity();
        for (joint.channels) |channel| {
            applyChannel(channel, frame[taken], &local, &turn);
            taken += 1;
        }
        locals[i] = turn;
        if (joint.parent < 0) {
            positions[i] = local;
            rotations[i] = turn;
        } else {
            const up: usize = @intCast(joint.parent);
            positions[i] = positions[up] + rotate(rotations[up], local);
            rotations[i] = qmul(rotations[up], turn);
        }
    }
    return .{ .bones = bones, .positions = positions, .rotations = rotations, .locals = locals, .names = names };
}

// -------- R2: the rest pose --------
//
// Every joint of a robot reads "no rotation" in ONE pose - its zero pose - and much of the model is
// measured from there: a joint's range is an angle away from it, a hinge's axis is drawn in it, and the
// servo holding the robot still is holding it there. So which pose that is gets DECIDED, and written
// down once, before anything is built on top of it.

/// The two poses Geno ships in - either could be the robot's zero.
pub const RestPose = enum {
    /// The A-pose the mesh is skinned in: arms 45 degrees down, feet flat on the floor.
    bind,
    /// A T-pose: arms out level. The same bones and offsets as bind; only the rotations differ.
    stance,
};

/// DECLARED: the robot's zero pose is Geno's BIND pose.
///
/// Three reasons, the first of which settles it on its own:
///
///   1. **The mesh lives there.** Geno's mesh is skinned in the bind pose, so everything this phase
///      measures from the body - the collision shapes (R4), the sole each foot stands on (R3), every
///      segment's mass (R5) - is measured in bind. With bind as the zero pose all of that is exact at
///      q = 0, and there is no pose conversion anywhere between the mesh and the model to get wrong.
///   2. **The file's own zero is a poor middle.** With every ROTATION at zero (the translations kept,
///      which in these files are the offsets), Geno stands with both arms straight UP - the upper arm
///      89 degrees above level, the fingertips 2.1 m above the toes - legs straight down and feet level.
///      A robot whose body frames were simply the offsets would call that "no rotation", and centre
///      every joint range on the arms overhead: about as far from how arms are used as a pose can be.
///      (Measured, and asserted in the R2 test. Careful measuring it: Geno's files carry POSITION
///      channels on every joint, not just the root, so zeroing every channel collapses the skeleton
///      onto its hips - which is not the file's zero, just a broken pose.)
///
///      It also shows where the foot's anatomy lives. At zero rotation the ankle-to-ball line is LEVEL;
///      it is the ankle's rest rotation that tilts it 23 degrees down. So the tilt is in the pose, not
///      in the bones - which is why a copy of the rotations carries it for free.
///   3. **It is a natural middle.** Arms half down, legs straight, feet flat: most joints spend their
///      everyday motion around it, which is where a symmetric limit wants its centre.
///
/// The stance stays one file away as a stored pose, and `jointFromLocal` turns it into joint rotations
/// like any other pose.
pub const rest_pose: RestPose = .bind;

/// THE ANATOMY CONSTANT, written once. In the rest pose, with the foot flat on the floor, the line from
/// the ankle to the ball of the foot DESCENDS by this many degrees - the toe joint sits below the ankle,
/// and a mocap skeleton has no heel. It is not an error to correct; it is the shape of a foot. A robot
/// whose foot segment was level inherited it as sole tilt (35.7 degrees on average when a foot was down,
/// on the old robot); a robot built from Geno carries it inside its foot instead. (The stance reads
/// 21.9; the R2 test holds this number to the measurement.)
pub const rest_sole_descent_deg: f32 = 23.3;

/// A pose's joint rotation, as the ROBOT's joint reads it: the turn AWAY FROM THE REST POSE.
///
/// This is how the robot will be put together (R6b builds it exactly so): every body's frame is the
/// rest pose's local rotation, and its joint turns on top of that. So a body's world rotation is
///
///     the robot's:    parent_world * rest_local * joint
///     the capture's:  parent_world * pose_local
///
/// and the two are the same rotation exactly when `joint = conj(rest_local) * pose_local`, which is all
/// this function does. Now that the robot and the captures share one skeleton, that single line IS
/// retargeting (R7) - no inverse kinematics, no alignment, nothing to tune.
pub fn jointFromLocal(rest_local: Quat, pose_local: Quat) Quat {
    return qmul(conjugate(rest_local), pose_local);
}

/// Forward kinematics as the ROBOT will do it: from joint rotations measured away from the rest pose
/// (identity = rest), rather than from a file's channels. Writes every bone's world position and
/// rotation.
///
/// It exists to prove the convention BEFORE a model is built on it. Identity joints must give back the
/// rest pose itself; `jointFromLocal` of any other pose must give back THAT pose - bone for bone, to
/// float noise. If either ever stops being true, the robot and its captures have quietly parted, and
/// every number measured afterwards would be about the wrong body.
pub fn restForward(
    bones: []const Bone,
    rest_locals: []const Quat,
    root_position: Vec,
    joints: []const Quat,
    out_positions: []Vec,
    out_rotations: []Quat,
) void {
    const n: usize = bones.len;
    const matched: bool = rest_locals.len == n and joints.len == n;
    assertf(matched, @src(), "restForward: {d} bones, {d} rest rotations, {d} joints", .{
        n,
        rest_locals.len,
        joints.len,
    });
    assertf(out_positions.len >= n and out_rotations.len >= n, @src(), "restForward: room for {d} bones, need {d}", .{
        @min(out_positions.len, out_rotations.len),
        n,
    });
    for (bones, 0..) |bone, i| {
        // The body's own frame - its rest rotation - and then its joint on top of it.
        const turn: Quat = qmul(rest_locals[i], joints[i]);
        if (bone.parent < 0) {
            // The root is not an offset from anything: the pose says where it is.
            out_positions[i] = root_position;
            out_rotations[i] = turn;
        } else {
            // Parents come before their children in the file, so the parent is already placed.
            assertf(bone.parent < i, @src(), "restForward: bone {d}'s parent {d} comes after it", .{ i, bone.parent });
            const up: usize = @intCast(bone.parent);
            out_positions[i] = out_positions[up] + rotate(out_rotations[up], bone.offset);
            out_rotations[i] = qmul(out_rotations[up], turn);
        }
    }
}

// -------- R3: Geno's mesh, and the sole it stands on --------

/// Geno's skinned mesh, exactly as the viewer's export script writes it
/// (`GenoView/resources/export_geno.py`, the `Geno.bin` it saves):
///
///     three u32 counts                      vertices, triangles, joints
///     per vertex, each a solid block:       position (3 f32, METRES), texture coordinate (2 f32),
///                                           normal (3 f32), four joint indices (u8), four weights (f32)
///     per triangle                          three vertex indices (u16)
///     per joint                             name (32 bytes, zero-padded), parent (i32)
///     per joint, again                      world transform in the bind pose: position (3 f32),
///                                           rotation (x, y, z, w), scale (3 f32, always 1)
///
/// Only what the robot needs is kept: where the vertices are, which joints move them, the triangles (R5
/// measures volumes with them), and each joint's name and bind position - the last so a test can prove
/// the mesh and our own skeleton share one frame before anything is measured across the two.
pub const Mesh = struct {
    /// Every vertex in the bind pose, in metres, y-up, the floor at y = 0.
    positions: []Vec,
    /// Up to four joints moving each vertex (indices into `joint_names`), and how much each does.
    joints: [][4]u8,
    weights: [][4]f32,
    /// Three vertex indices per triangle.
    triangles: [][3]u16,
    joint_names: [][]u8,
    joint_parents: []i32,
    /// Each joint's world position in the bind pose, as the exporter wrote it.
    joint_bind_positions: []Vec,

    pub fn deinit(self: *Mesh, gpa: Allocator) void {
        for (self.joint_names) |name| {
            gpa.free(name);
        }
        gpa.free(self.joint_bind_positions);
        gpa.free(self.joint_parents);
        gpa.free(self.joint_names);
        gpa.free(self.triangles);
        gpa.free(self.weights);
        gpa.free(self.joints);
        gpa.free(self.positions);
    }

    /// The joint that moves vertex `v` the most - in plain words, whose flesh this is.
    pub fn owner(self: Mesh, v: usize) usize {
        var best: usize = 0;
        for (1..4) |k| {
            if (self.weights[v][k] > self.weights[v][best]) {
                best = k;
            }
        }
        return self.joints[v][best];
    }

    /// The joint with this exact name, or null.
    pub fn joint(self: Mesh, want: []const u8) ?usize {
        for (self.joint_names, 0..) |name, j| {
            if (eql(u8, name, want)) {
                return j;
            }
        }
        return null;
    }
};

/// Reads little-endian numbers off the front of a byte slice, for the one binary format in this file.
/// A short read is an assertion, not an error: the file is a fixture we ship, and a truncated or
/// misunderstood one is a bug that should stop everything and say where.
const LittleEndian = struct {
    bytes: []const u8,
    at: usize = 0,

    fn take(self: *LittleEndian, n: usize) []const u8 {
        assertf(self.at + n <= self.bytes.len, @src(), "readMesh: wanted {d} bytes at {d}, the file has {d}", .{
            n,
            self.at,
            self.bytes.len,
        });
        const out: []const u8 = self.bytes[self.at .. self.at + n];
        self.at += n;
        return out;
    }

    fn skip(self: *LittleEndian, n: usize) void {
        _ = self.take(n);
    }

    fn byte(self: *LittleEndian) u8 {
        return self.take(1)[0];
    }

    fn uint16(self: *LittleEndian) u16 {
        return readInt(u16, self.take(2)[0..2], .little);
    }

    fn uint32(self: *LittleEndian) u32 {
        return readInt(u32, self.take(4)[0..4], .little);
    }

    fn int32(self: *LittleEndian) i32 {
        return readInt(i32, self.take(4)[0..4], .little);
    }

    fn float32(self: *LittleEndian) f32 {
        return @bitCast(self.uint32());
    }

    fn triple(self: *LittleEndian) Vec {
        const x: f32 = self.float32();
        const y: f32 = self.float32();
        const z: f32 = self.float32();
        return vec(x, y, z);
    }
};

/// Read Geno's skinned mesh (the layout is spelled out on `Mesh`). The whole file must be accounted
/// for - a byte left over means the layout above is not the file's, and nothing measured from it could
/// be trusted.
pub fn readMesh(gpa: Allocator, bytes: []const u8) !Mesh {
    var r: LittleEndian = .{ .bytes = bytes };
    const vertex_count: usize = r.uint32();
    const triangle_count: usize = r.uint32();
    const joint_count: usize = r.uint32();

    const positions: []Vec = try gpa.alloc(Vec, vertex_count);
    errdefer gpa.free(positions);
    for (positions) |*p| {
        p.* = r.triple();
    }
    // Texture coordinates (two floats each) and normals (three): a robot has no use for either.
    r.skip(vertex_count * (2 + 3) * @sizeOf(f32));

    const joints: [][4]u8 = try gpa.alloc([4]u8, vertex_count);
    errdefer gpa.free(joints);
    for (joints) |*four| {
        for (0..4) |k| {
            four[k] = r.byte();
        }
    }
    const weights: [][4]f32 = try gpa.alloc([4]f32, vertex_count);
    errdefer gpa.free(weights);
    for (weights) |*four| {
        for (0..4) |k| {
            four[k] = r.float32();
        }
    }
    const triangles: [][3]u16 = try gpa.alloc([3]u16, triangle_count);
    errdefer gpa.free(triangles);
    for (triangles) |*three| {
        for (0..3) |k| {
            three[k] = r.uint16();
        }
    }

    const joint_names: [][]u8 = try gpa.alloc([]u8, joint_count);
    errdefer gpa.free(joint_names);
    var named: usize = 0;
    errdefer for (joint_names[0..named]) |name| {
        gpa.free(name);
    };
    const joint_parents: []i32 = try gpa.alloc(i32, joint_count);
    errdefer gpa.free(joint_parents);
    for (0..joint_count) |j| {
        // A C-style name: 32 bytes, the name, then zeros.
        const raw: []const u8 = r.take(32);
        const name_length: usize = indexOfScalar(u8, raw, 0) orelse raw.len;
        joint_names[j] = try gpa.dupe(u8, raw[0..name_length]);
        named += 1;
        joint_parents[j] = r.int32();
    }
    const joint_bind_positions: []Vec = try gpa.alloc(Vec, joint_count);
    errdefer gpa.free(joint_bind_positions);
    for (joint_bind_positions) |*p| {
        p.* = r.triple();
        // The rotation (four floats) and the scale (three, always 1): our own kinematics of the bind
        // file give the rotations, in the convention the robot uses, so these are not needed.
        r.skip(7 * @sizeOf(f32));
    }
    assertf(r.at == bytes.len, @src(), "readMesh: {d} bytes left over - the layout is not the file's", .{
        bytes.len - r.at,
    });
    return .{
        .positions = positions,
        .joints = joints,
        .weights = weights,
        .triangles = triangles,
        .joint_names = joint_names,
        .joint_parents = joint_parents,
        .joint_bind_positions = joint_bind_positions,
    };
}

/// Which foot.
pub const Side = enum {
    left,
    right,

    /// How Geno's bone names begin on this side: "LeftFoot", "RightToeBase".
    pub fn prefix(side: Side) []const u8 {
        return switch (side) {
            .left => "Left",
            .right => "Right",
        };
    }
};

/// "Touching the floor" means within this much of the sole plane. A flat sole's lowest vertices lie
/// within a few millimetres of one another, while a lifted heel or toe clears the floor by centimetres,
/// so the band sits comfortably between the two.
pub const touch_band: f32 = 0.005;

/// Where one foot meets the floor in the rest pose, measured on the mesh.
pub const Sole = struct {
    /// The sole plane's height: the foot's lowest vertex, in metres. The floor is y = 0.
    height: f32,
    /// How far the ankle joint rides above the sole - the foot's depth. A robot foot without it
    /// hovers wherever the capture's foot is planted (the old robot's was 2.7 cm).
    ankle_height: f32,
    /// How far the touching region reaches along the foot, from the ankle, along the foot's forward
    /// direction on the floor: `heel` is its rearmost point (negative means behind the ankle) and `toe`
    /// its foremost.
    heel: f32,
    toe: f32,
    /// Where the ball of the foot - the toe joint - sits along that same line. Anything touching past
    /// it is under the toes.
    ball: f32,
    /// How many of the foot's vertices lie within `touch_band` of the sole.
    touching: usize,
};

/// R3: derive a foot's sole from Geno's own mesh, in the rest pose.
///
/// The foot's flesh is every vertex whose strongest joint is the foot or its toe. Its lowest point is
/// the sole plane - the plane the robot's foot geoms must share when the model is assembled (R6b takes
/// it from here, not from a guess). The vertices within `touch_band` of that plane are the ones that
/// touch, and how far they reach along the foot says whether the heel AND the toes are down - which is
/// what "flat" means for a foot whose ankle-to-ball line is tilted by `rest_sole_descent_deg`.
pub fn solePlane(mesh: Mesh, bind: Posed, side: Side) !Sole {
    var foot_buffer: [32]u8 = undefined;
    var toe_buffer: [32]u8 = undefined;
    const foot_name: []const u8 = try bufPrint(&foot_buffer, "{s}Foot", .{side.prefix()});
    const toe_name: []const u8 = try bufPrint(&toe_buffer, "{s}ToeBase", .{side.prefix()});

    // The foot's own frame on the floor: from the ankle, pointing where the foot points.
    const ankle: Vec = bind.at(foot_name) orelse return error.NoAnkle;
    const ball: Vec = bind.at(toe_name) orelse return error.NoBall;
    const forward: Vec = normalize3((ball - ankle) * vec(1, 0, 1));

    const foot_joint: usize = mesh.joint(foot_name) orelse return error.NoFootInMesh;
    const toe_joint: usize = mesh.joint(toe_name) orelse return error.NoToeInMesh;

    // First pass: the lowest point of the foot's flesh.
    var lowest: f32 = 1.0e9;
    for (mesh.positions, 0..) |p, v| {
        const whose: usize = mesh.owner(v);
        if (whose == foot_joint or whose == toe_joint) {
            lowest = @min(lowest, p[1]);
        }
    }
    if (lowest == 1.0e9) {
        return error.NoFootVertices;
    }

    // Second pass: the vertices that touch, and how far along the foot they reach.
    var heel: f32 = 1.0e9;
    var toe: f32 = -1.0e9;
    var touching: usize = 0;
    for (mesh.positions, 0..) |p, v| {
        const whose: usize = mesh.owner(v);
        if ((whose == foot_joint or whose == toe_joint) and p[1] <= lowest + touch_band) {
            const along: f32 = dot3(p - ankle, forward);
            heel = @min(heel, along);
            toe = @max(toe, along);
            touching += 1;
        }
    }
    return .{
        .height = lowest,
        .ankle_height = ankle[1] - lowest,
        .heel = heel,
        .toe = toe,
        .ball = dot3(ball - ankle, forward),
        .touching = touching,
    };
}

// -------- R5: mass and inertia, from the body's own volume --------
//
// A robot's masses are usually guesses - a density times each collision shape's volume, or numbers out
// of a table. Ours can do better, because the body itself is right here: Geno's mesh is a skin around a
// volume, and that volume can be MEASURED, then shared out between the bones by the same rule that says
// whose flesh a vertex is. The collision shapes are the wrong thing to weigh: they are sized to meet the
// floor where the skin does and to overlap at every joint, so their volumes add up to far more than the
// body's (108 litres against Geno's own, measured below).

/// What the robot is made of: water, a thousand kilograms a cubic metre. A living body is within a few
/// percent of that - lungs and fat below it, muscle and bone above - and ONE density everywhere is the
/// point: the flesh's shape decides how the mass is shared, not a table.
pub const density: f32 = 1000.0;

/// How finely the volume is sampled: vertical columns this far apart across the floor, and steps this
/// long up each column. A centimetre puts every limb dozens of samples across.
pub const volume_step: f32 = 0.01;

/// One bone's share of the body, summed as the volume is sampled. Kept in f64: a segment is thousands of
/// tiny samples, and f32 would quietly lose the small ones against the running total.
pub const Share = struct {
    /// Cubic metres.
    volume: f64 = 0.0,
    /// The first moment: the sum of volume times position, which divided by the volume is the centre.
    first: [3]f64 = .{ 0.0, 0.0, 0.0 },
    /// The second moment about the WORLD origin: the sum of volume times position_i times position_j,
    /// plus each sample's own spread. The inertia tensor comes out of it (see `inertia`).
    second: [3][3]f64 = .{ .{ 0.0, 0.0, 0.0 }, .{ 0.0, 0.0, 0.0 }, .{ 0.0, 0.0, 0.0 } },

    /// Add one sample: a small upright box of `size` (x, y, z) around `at`. Its own spread about its
    /// centre is added too - a uniform box's second moment along an axis is its length there squared
    /// over twelve, per unit volume - which makes the sum EXACT for anything built of such boxes, and
    /// keeps small segments (a hand is ten samples across) from reading too light in rotation.
    fn addBox(self: *Share, at: Vec, size: [3]f64) void {
        const v: f64 = size[0] * size[1] * size[2];
        const p: [3]f64 = .{ at[0], at[1], at[2] };
        self.volume += v;
        for (0..3) |i| {
            self.first[i] += v * p[i];
            for (0..3) |j| {
                self.second[i][j] += v * p[i] * p[j];
            }
            self.second[i][i] += v * size[i] * size[i] / 12.0;
        }
    }

    /// Fold another share into this one - how bones become segments.
    pub fn merge(self: *Share, other: Share) void {
        self.volume += other.volume;
        for (0..3) |i| {
            self.first[i] += other.first[i];
            for (0..3) |j| {
                self.second[i][j] += other.second[i][j];
            }
        }
    }

    /// Kilograms.
    pub fn mass(self: Share) f32 {
        return @floatCast(self.volume * density);
    }

    /// The centre of mass, in the rest pose's world coordinates.
    pub fn centre(self: Share) Vec {
        return vec(
            @floatCast(self.first[0] / self.volume),
            @floatCast(self.first[1] / self.volume),
            @floatCast(self.first[2] / self.volume),
        );
    }

    /// The inertia tensor about the centre of mass, in world axes, kilogram square metres.
    ///
    /// From the moments by the parallel-axis theorem in matrix form: move the second moment from the
    /// origin to the centre (`S_c = S - V c c^T`), then `I = density (trace(S_c) 1 - S_c)` - which is
    /// just the definition, `I = integral of (|r|^2 1 - r r^T) dm`, with the integral already summed.
    pub fn inertia(self: Share) [3][3]f32 {
        const c: [3]f64 = .{ self.first[0] / self.volume, self.first[1] / self.volume, self.first[2] / self.volume };
        var about_centre: [3][3]f64 = undefined;
        for (0..3) |i| {
            for (0..3) |j| {
                about_centre[i][j] = self.second[i][j] - self.volume * c[i] * c[j];
            }
        }
        const trace: f64 = about_centre[0][0] + about_centre[1][1] + about_centre[2][2];
        var out: [3][3]f32 = undefined;
        for (0..3) |i| {
            for (0..3) |j| {
                const diagonal: f64 = if (i == j) trace else 0.0;
                out[i][j] = @floatCast(density * (diagonal - about_centre[i][j]));
            }
        }
        return out;
    }
};

/// Which vertex is nearest a point, answered fast. Every vertex is filed under the cube of side `cell`
/// it sits in; a query searches outward from its own cube, one shell of cubes at a time, and stops as
/// soon as nothing in an unsearched shell could be closer than the best found - every cube `ring`
/// shells out is at least `ring` whole cubes from any point in the middle one.
const Nearest = struct {
    positions: []const Vec,
    cell: f32,
    low: Vec,
    size: [3]usize,
    /// For cube k, its vertices are `order[first[k]..first[k + 1]]`.
    first: []u32,
    order: []u32,

    fn init(gpa: Allocator, positions: []const Vec, cell: f32) !Nearest {
        var low: Vec = positions[0];
        var high: Vec = positions[0];
        for (positions) |p| {
            low = @min(low, p);
            high = @max(high, p);
        }
        var size: [3]usize = undefined;
        // A vector's lanes can only be picked at compile time, hence the inline loop.
        inline for (0..3) |axis| {
            size[axis] = trunci(usize, (high[axis] - low[axis]) / cell) + 1;
        }
        var grid: Nearest = .{
            .positions = positions,
            .cell = cell,
            .low = low,
            .size = size,
            .first = &.{},
            .order = &.{},
        };
        const cubes: usize = size[0] * size[1] * size[2];

        // A counting sort by cube: count, add up, then drop each vertex into its place.
        const first: []u32 = try gpa.alloc(u32, cubes + 1);
        errdefer gpa.free(first);
        @memset(first, 0);
        for (positions) |p| {
            first[grid.cubeOf(p) + 1] += 1;
        }
        for (1..cubes + 1) |k| {
            first[k] += first[k - 1];
        }
        const order: []u32 = try gpa.alloc(u32, positions.len);
        errdefer gpa.free(order);
        const next: []u32 = try gpa.alloc(u32, cubes);
        defer gpa.free(next);
        @memcpy(next, first[0..cubes]);
        for (positions, 0..) |p, v| {
            const k: usize = grid.cubeOf(p);
            order[next[k]] = @intCast(v);
            next[k] += 1;
        }
        grid.first = first;
        grid.order = order;
        return grid;
    }

    fn deinit(self: *Nearest, gpa: Allocator) void {
        gpa.free(self.order);
        gpa.free(self.first);
    }

    /// The cube a point falls in along one axis, held inside the grid.
    fn along(self: Nearest, p: Vec, comptime axis: usize) i64 {
        const raw: f32 = (p[axis] - self.low[axis]) / self.cell;
        const top: i64 = @intCast(self.size[axis] - 1);
        return if (raw <= 0.0) 0 else @min(trunci(i64, raw), top);
    }

    fn index(self: Nearest, x: i64, y: i64, z: i64) usize {
        const ux: usize = @intCast(x);
        const uy: usize = @intCast(y);
        const uz: usize = @intCast(z);
        return (ux * self.size[1] + uy) * self.size[2] + uz;
    }

    fn cubeOf(self: Nearest, p: Vec) usize {
        return self.index(self.along(p, 0), self.along(p, 1), self.along(p, 2));
    }

    fn find(self: Nearest, p: Vec) usize {
        const cx: i64 = self.along(p, 0);
        const cy: i64 = self.along(p, 1);
        const cz: i64 = self.along(p, 2);
        const widest: i64 = @intCast(@max(self.size[0], @max(self.size[1], self.size[2])));
        var best: usize = 0;
        var best_squared: f32 = 1.0e30;
        var ring: i64 = 0;
        while (ring <= widest) : (ring += 1) {
            var dx: i64 = -ring;
            while (dx <= ring) : (dx += 1) {
                var dy: i64 = -ring;
                while (dy <= ring) : (dy += 1) {
                    var dz: i64 = -ring;
                    while (dz <= ring) : (dz += 1) {
                        // Only this shell - everything inside it was searched on an earlier ring.
                        if (@max(magnitude(dx), @max(magnitude(dy), magnitude(dz))) != ring) {
                            continue;
                        }
                        const x: i64 = cx + dx;
                        const y: i64 = cy + dy;
                        const z: i64 = cz + dz;
                        const outside: bool = x < 0 or y < 0 or z < 0 or x >= self.size[0] or
                            y >= self.size[1] or z >= self.size[2];
                        if (outside) {
                            continue;
                        }
                        const k: usize = self.index(x, y, z);
                        for (self.order[self.first[k]..self.first[k + 1]]) |v| {
                            const d: Vec = self.positions[v] - p;
                            const squared: f32 = dot3(d, d);
                            if (squared < best_squared) {
                                best_squared = squared;
                                best = v;
                            }
                        }
                    }
                }
            }
            const reach: f32 = _f32(ring) * self.cell;
            if (best_squared <= reach * reach) {
                break;
            }
        }
        return best;
    }

    fn magnitude(v: i64) i64 {
        return if (v < 0) -v else v;
    }
};

/// The body's volume, sampled and shared out: one `Share` per mesh joint, and how cleanly it went.
pub const BodyVolume = struct {
    /// Indexed like the mesh's joints.
    shares: []Share,
    /// How many columns met the skin at all, and how many met it an ODD number of times. A closed skin
    /// is always crossed an even number of times - in, out, in, out - so an odd count marks a hole or a
    /// seam there, and its last crossing is dropped rather than guessed at.
    columns_hit: usize,
    odd_columns: usize,

    pub fn deinit(self: *BodyVolume, gpa: Allocator) void {
        gpa.free(self.shares);
    }

    /// Everything, as one share: the whole body.
    pub fn whole(self: BodyVolume) Share {
        var all: Share = .{};
        for (self.shares) |share| {
            all.merge(share);
        }
        return all;
    }
};

// -------- R5b: cutting the mass at the joints --------
//
// The skin weights say which bone each bit of flesh MOVES with, and near a joint that answer is a blend:
// a vertex that is half foot and half shin goes wherever its larger half does. The anthropometry tables -
// and every rigid-body model of a person built from them - cut differently, at planes through the joint
// centres. Measured (R5), the two agree everywhere except the shoulder, where the skin weights give the
// arm the whole cap of the shoulder, and the ankle, where they give the foot the ankle's flesh: the upper
// arm and the foot came out 31 % and 37 % heavier than the nearer table. So for MASS the body is cut the
// tables' way (D21). The collision shapes keep the skin weights - for them, "what moves with the bone" is
// exactly the right question.

/// The robot's bodies: EVERY bone of Geno's that the captures turn, so that copying a capture onto the
/// robot stays a copy (retargeting must not lose quality). Only the fingers and the leaf "End"
/// joints are left out - the captures never turn a finger, and an end joint turns nothing below it.
///
/// Collision shapes are a separate matter: a body may have none. The clavicles (`LeftShoulder`,
/// `RightShoulder`) and `Neck1` are full bodies with ball joints and their own share of the mass, but
/// carry no shape - their round pills looked wrong and cost collisions, and the chest and the slim neck
/// capsule cover them.
pub const body_names = [_][]const u8{
    "Hips",        "Spine",     "Spine1",        "Spine2",       "Spine3",
    "Neck",        "Neck1",     "Head",          "LeftShoulder", "LeftArm",
    "LeftForeArm", "LeftHand",  "RightShoulder", "RightArm",     "RightForeArm",
    "RightHand",   "LeftUpLeg", "LeftLeg",       "LeftFoot",     "LeftToeBase",
    "RightUpLeg",  "RightLeg",  "RightFoot",     "RightToeBase",
};

/// The bodies that make up the trunk. Its long axis stands upright in the rest pose, which is what a
/// limb joining it is cut square to.
const trunk_names = [_][]const u8{ "Hips", "Spine", "Spine1", "Spine2", "Spine3", "LeftShoulder", "RightShoulder" };

fn isTrunk(name: []const u8) bool {
    for (trunk_names) |trunk| {
        if (eql(u8, trunk, name)) {
            return true;
        }
    }
    return false;
}

fn isBody(name: []const u8) bool {
    for (body_names) |body| {
        if (eql(u8, body, name)) {
            return true;
        }
    }
    return false;
}

/// Where a body points when no body hangs off it to say so: the hand at its middle finger, the head at
/// the top of the skull, the toes at their tips.
fn tipOf(name: []const u8) ?[]const u8 {
    const tips = [_][2][]const u8{
        .{ "LeftHand", "LeftHandMiddle1" },
        .{ "RightHand", "RightHandMiddle1" },
        .{ "Head", "HeadEnd" },
        .{ "LeftToeBase", "LeftToeBaseEnd" },
        .{ "RightToeBase", "RightToeBaseEnd" },
    };
    for (tips) |pair| {
        if (eql(u8, pair[0], name)) {
            return pair[1];
        }
    }
    return null;
}

/// How the sampled volume is shared out between the bones.
pub const Partition = enum {
    /// By the skin weights alone: each sample goes to whichever joint owns the nearest skin vertex. Every
    /// mesh joint gets its own share - fingers and helper joints included.
    skin_weights,
    /// By the skin weights, then settled at every joint by a plane through the joint centre, and summed
    /// per BODY (`body_names`). The plane follows the anthropometry tables' own convention: it is
    /// perpendicular to the PROXIMAL segment's long axis. Along a limb that is the limb itself (the knee
    /// is cut square to the thigh, the ankle square to the shank - so the heel stays with the foot). Where
    /// a limb meets the TRUNK - the shoulder, the hip, the neck - the proximal axis is the trunk's, which
    /// stands upright, so the cut is level: the cap of the shoulder above the joint centre is trunk.
    ///
    /// (Tried first and measured worse: the MITRE between the two segments. At the shoulder it is nearly
    /// vertical, and handed the arm everything outboard of the joint - clavicle flesh included.)
    joint_planes,
};

/// The bodies and the planes between them, worked out once from the mesh's own bind skeleton (which the
/// R3 test shows sits on our kinematics to a fraction of a micrometre).
const Bodies = struct {
    /// For every mesh joint: the mesh joint of the body it belongs to - itself, for a body.
    body_of: []usize,
    /// For every body: its parent body (the root's is itself). Unused for other joints.
    parent: []usize,
    /// For every body: the normal of the plane through its joint, pointing INTO the body.
    normal: []Vec,

    fn init(gpa: Allocator, mesh: Mesh) !Bodies {
        const n: usize = mesh.joint_names.len;
        const body_of: []usize = try gpa.alloc(usize, n);
        errdefer gpa.free(body_of);
        const parent: []usize = try gpa.alloc(usize, n);
        errdefer gpa.free(parent);
        const normal: []Vec = try gpa.alloc(Vec, n);
        errdefer gpa.free(normal);

        // Every joint rides the first body at or above it.
        for (0..n) |j| {
            var at: i32 = @intCast(j);
            while (at >= 0 and !isBody(mesh.joint_names[@intCast(at)])) {
                at = mesh.joint_parents[@intCast(at)];
            }
            assertf(at >= 0, @src(), "joint {s} hangs from no body", .{mesh.joint_names[j]});
            body_of[j] = @intCast(at);
        }
        for (0..n) |j| {
            const up: i32 = mesh.joint_parents[j];
            parent[j] = if (up < 0 or !isBody(mesh.joint_names[j])) j else body_of[@intCast(up)];
            normal[j] = vec(0, 1, 0);
        }

        // The plane at each body's joint is square to the PROXIMAL segment's long axis - the direction
        // the parent ARRIVES at this joint along, or upright where the parent is the trunk - and faces
        // the way this body LEAVES: toward the middle of the bodies hanging off it, or its tip.
        for (0..n) |j| {
            if (parent[j] == j) {
                continue;
            }
            const here: Vec = mesh.joint_bind_positions[j];
            var ahead: Vec = vec(0, 0, 0);
            var children: f32 = 0.0;
            for (0..n) |k| {
                if (k != j and parent[k] == j) {
                    ahead += mesh.joint_bind_positions[k];
                    children += 1.0;
                }
            }
            if (children > 0.0) {
                ahead = ahead / splat(children);
            } else {
                const tip: []const u8 = tipOf(mesh.joint_names[j]) orelse return error.BodyWithoutTip;
                ahead = mesh.joint_bind_positions[mesh.joint(tip) orelse return error.NoTipJoint];
            }
            const leaving: Vec = normalize3(ahead - here);
            const axis: Vec = if (isTrunk(mesh.joint_names[parent[j]]))
                vec(0, 1, 0)
            else
                normalize3(here - mesh.joint_bind_positions[parent[j]]);
            // Square to the axis, facing into this body: flip the axis if the body leaves against it.
            normal[j] = if (dot3(axis, leaving) >= 0.0) axis else -axis;
        }
        return .{ .body_of = body_of, .parent = parent, .normal = normal };
    }

    fn deinit(self: *Bodies, gpa: Allocator) void {
        gpa.free(self.normal);
        gpa.free(self.parent);
        gpa.free(self.body_of);
    }

    /// Where a sample at `p`, which the skin gives to `body`, belongs once the planes are drawn: behind
    /// its own body's plane it is the parent's, and past a child's plane it is that child's. Only the two
    /// bodies meeting at a joint ever trade flesh there - the chest never loses anything to an elbow.
    fn settle(self: Bodies, mesh: Mesh, body: usize, p: Vec) usize {
        const up: usize = self.parent[body];
        if (up != body and dot3(p - mesh.joint_bind_positions[body], self.normal[body]) < 0.0) {
            return up;
        }
        for (self.parent, 0..) |its_parent, child| {
            if (child != body and its_parent == body) {
                if (dot3(p - mesh.joint_bind_positions[child], self.normal[child]) > 0.0) {
                    return child;
                }
            }
        }
        return body;
    }
};

/// R5: measure the volume inside the mesh, and share it between the joints whose flesh it is.
///
/// HOW. Vertical rays, one up each column of a grid laid across the floor `step` apart. Where a ray
/// meets the skin is found triangle by triangle (each triangle only visits the columns under its own
/// footprint), the crossings are sorted up each column, and they pair off - in, out, in, out - into
/// the stretches of the column that lie inside the body. That is EXACT up the column, a midpoint rule
/// across it, and indifferent to which way the triangles wind: only the count of crossings matters.
///
/// Each stretch is then walked in steps of `step`, and every step - a little upright box - goes to the
/// joint that owns the NEAREST VERTEX of the skin: the skin weights' own answer to "whose flesh is
/// this", the same rule the collision shapes were fitted with, carried inward from the surface. With
/// `.joint_planes` it is then settled at the joint planes and summed per body (see `Partition`).
///
/// The column grid is nudged by odd fractions of a step, different in x and z, so no column runs
/// exactly through a vertex or along an edge - there, two triangles would both report one crossing, and
/// the in/out pairing would break.
pub fn measureVolume(
    gpa: Allocator,
    mesh: Mesh,
    step: f32,
    partition: Partition,
) !BodyVolume {
    assertf(step > 0.0, @src(), "measureVolume: a step of {d}", .{step});
    var bodies: ?Bodies = if (partition == .joint_planes) try Bodies.init(gpa, mesh) else null;
    defer if (bodies) |*b| b.deinit(gpa);
    var low: Vec = mesh.positions[0];
    var high: Vec = mesh.positions[0];
    for (mesh.positions) |p| {
        low = @min(low, p);
        high = @max(high, p);
    }
    const nudge_x: f32 = 0.0123 * step;
    const nudge_z: f32 = 0.0371 * step;
    const wide: usize = trunci(usize, (high[0] - low[0]) / step) + 2;
    const deep: usize = trunci(usize, (high[2] - low[2]) / step) + 2;
    const Crossing = struct {
        column: u32,
        y: f32,

        fn before(_: void, a: @This(), b: @This()) bool {
            return a.column < b.column or (a.column == b.column and a.y < b.y);
        }
    };

    // Every place a column crosses the skin.
    var crossings: ArrayList(Crossing) = .empty;
    defer crossings.deinit(gpa);
    for (mesh.triangles) |triangle| {
        const a: Vec = mesh.positions[triangle[0]];
        const b: Vec = mesh.positions[triangle[1]];
        const c: Vec = mesh.positions[triangle[2]];
        // The triangle seen from above. A wall-on triangle has no footprint and no crossing.
        const denominator: f32 = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
        if (@abs(denominator) < 1.0e-12) {
            continue;
        }
        const from_x: f32 = (@min(a[0], @min(b[0], c[0])) - low[0] - nudge_x) / step - 0.5;
        const to_x: f32 = (@max(a[0], @max(b[0], c[0])) - low[0] - nudge_x) / step - 0.5;
        const from_z: f32 = (@min(a[2], @min(b[2], c[2])) - low[2] - nudge_z) / step - 0.5;
        const to_z: f32 = (@max(a[2], @max(b[2], c[2])) - low[2] - nudge_z) / step - 0.5;
        const first_x: usize = if (from_x <= 0.0) 0 else trunci(usize, from_x);
        const first_z: usize = if (from_z <= 0.0) 0 else trunci(usize, from_z);
        const last_x: usize = if (to_x <= 0.0) 0 else @min(trunci(usize, to_x) + 1, wide - 1);
        const last_z: usize = if (to_z <= 0.0) 0 else @min(trunci(usize, to_z) + 1, deep - 1);
        for (first_x..last_x + 1) |ix| {
            const x: f32 = low[0] + (_f32(ix) + 0.5) * step + nudge_x;
            for (first_z..last_z + 1) |iz| {
                const z: f32 = low[2] + (_f32(iz) + 0.5) * step + nudge_z;
                // Barycentric weights of the column's point in the footprint; all three non-negative
                // means the column passes through this triangle, at the height they interpolate.
                const wa: f32 = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / denominator;
                const wb: f32 = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / denominator;
                const wc: f32 = 1.0 - wa - wb;
                if (wa >= 0.0 and wb >= 0.0 and wc >= 0.0) {
                    try crossings.append(gpa, .{
                        .column = @intCast(ix * deep + iz),
                        .y = wa * a[1] + wb * b[1] + wc * c[1],
                    });
                }
            }
        }
    }
    sortSlice(Crossing, crossings.items, {}, Crossing.before);

    var nearest: Nearest = try .init(gpa, mesh.positions, 0.03);
    defer nearest.deinit(gpa);
    const shares: []Share = try gpa.alloc(Share, mesh.joint_names.len);
    errdefer gpa.free(shares);
    @memset(shares, .{});

    const items: []const Crossing = crossings.items;
    var columns_hit: usize = 0;
    var odd_columns: usize = 0;
    var start: usize = 0;
    while (start < items.len) {
        var end: usize = start;
        while (end < items.len and items[end].column == items[start].column) {
            end += 1;
        }
        const run: []const Crossing = items[start..end];
        columns_hit += 1;
        if (run.len % 2 == 1) {
            odd_columns += 1;
        }
        const ix: usize = run[0].column / deep;
        const iz: usize = run[0].column % deep;
        const x: f32 = low[0] + (_f32(ix) + 0.5) * step + nudge_x;
        const z: f32 = low[2] + (_f32(iz) + 0.5) * step + nudge_z;
        // In, out; in, out. An odd last crossing has no partner and is left alone.
        var pair: usize = 0;
        while (pair + 1 < run.len) : (pair += 2) {
            const top: f32 = run[pair + 1].y;
            var y: f32 = run[pair].y;
            while (y < top) {
                const next: f32 = @min(y + step, top);
                const at: Vec = vec(x, 0.5 * (y + next), z);
                // Whose flesh (the skin's answer), then - if cutting at the joints - whose body.
                const owner: usize = mesh.owner(nearest.find(at));
                const holder: usize = if (bodies) |b| b.settle(mesh, b.body_of[owner], at) else owner;
                shares[holder].addBox(at, .{ step, next - y, step });
                y = next;
            }
        }
        start = end;
    }
    return .{ .shares = shares, .columns_hit = columns_hit, .odd_columns = odd_columns };
}

// -------- R6: joint ranges, from what the captures actually do --------
//
// A joint limit is a claim about the body: this far, and no further. Guessed, it is either too tight -
// the robot cannot reach a pose its captures ask for, and the tracker spends itself fighting a wall - or
// too loose, and a policy discovers that a knee can fold backwards. Measured, it is exactly what the
// captures USE, with the rare extreme named instead of quietly allowed.

/// How far one joint turns across a library of captures, measured away from the rest pose (R2).
///
/// Three measures, because the robot's joint types are still being chosen (D18):
///   - the TOTAL turn: what a ball joint's single limit bounds;
///   - the SWING: how far the bone's DIRECTION moves from where it points at rest - for a knee or an
///     elbow, its bend;
///   - the TWIST: the signed turn about the bone itself - which a hinge cannot make at all, so a narrow
///     twist band is the evidence that a hinge would do.
/// Every limit holds 99.5 % of the frames (the twist's two tails together). What lies beyond is the
/// joint's tail, and `excess` says how far it reaches past the limit.
pub const Range = struct {
    /// The body this joint moves (`body_names`).
    name: []const u8,
    frames: usize,
    total_limit: f32,
    total_max: f32,
    swing_limit: f32,
    swing_max: f32,
    twist_low: f32,
    twist_high: f32,
    twist_min: f32,
    twist_max: f32,

    /// How far the furthest frame goes past this joint's limits, in degrees.
    pub fn excess(self: Range) f32 {
        const total: f32 = self.total_max - self.total_limit;
        const swing: f32 = self.swing_max - self.swing_limit;
        const twist: f32 = @max(self.twist_low - self.twist_min, self.twist_max - self.twist_high);
        return @max(total, @max(swing, twist));
    }
};

/// A rotation's swing and twist, in degrees (see `swingTwist`).
const SwingTwist = struct {
    /// How far the axis itself is carried off, never negative.
    swing: f32,
    /// The signed turn about the axis, in (-180, 180].
    twist: f32,
};

/// A rotation split into the TWIST about `axis` and the SWING that carries `axis` somewhere else
/// (rotation = swing * twist), each as an angle in degrees - the twist signed, the swing not.
///
/// The twist is the rotation's projection onto the axis: keep the part of its vector along the axis, and
/// its scalar, and renormalise. What is left once the twist is taken out is the swing.
fn swingTwist(q: Quat, axis: Vec) SwingTwist {
    const along: f32 = dot3(q, axis);
    const size: f32 = @sqrt(along * along + q[3] * q[3]);
    if (size < 1.0e-9) {
        // The axis is turned right round: a pure half-turn swing, and no twist to speak of.
        return .{ .swing = 180.0, .twist = 0.0 };
    }
    const twist: Quat = .{ axis[0] * along / size, axis[1] * along / size, axis[2] * along / size, q[3] / size };
    const swing: Quat = qmul(q, conjugate(twist));
    var twist_angle: f32 = degFromRad(2.0 * atan2Rad(along, q[3]));
    // A quaternion and its negative are one rotation; fold the twist into (-180, 180].
    if (twist_angle > 180.0) {
        twist_angle -= 360.0;
    }
    if (twist_angle <= -180.0) {
        twist_angle += 360.0;
    }
    return .{ .swing = degFromRad(2.0 * atan2Rad(length3(swing), @abs(swing[3]))), .twist = twist_angle };
}

/// The value below which a fraction `p` of `sorted` lies.
fn percentile(sorted: []const f32, p: f32) f32 {
    const at: usize = @trunc(p * _f32(sorted.len - 1) + 0.5);
    return sorted[@min(at, sorted.len - 1)];
}

/// The nearest body at or above bone `i` of a pose's skeleton, or null for none.
fn bodyAbove(pose: Posed, i: usize) ?usize {
    var at: i32 = @intCast(i);
    while (at >= 0) : (at = pose.bones[@intCast(at)].parent) {
        if (isBody(pose.bones[@intCast(at)].name)) {
            return @intCast(at);
        }
    }
    return null;
}

/// R6: measure every joint's range over a library of captures, all on Geno's skeleton.
///
/// Every body but the root (a free joint has no range) is measured as the robot will move it: its
/// rotation away from rest, `jointFromLocal(rest, pose)` (R2). Should a skeleton joint ever sit BETWEEN
/// two bodies without being one, its rotation is carried by the body below it: both the rest and the
/// pose rotations of a body are taken as the product down the chain from just below its parent body to
/// itself. (Today every turned bone is a body, so every chain is one bone long.) The swing and twist are
/// measured about the bone as it lies in its own rest frame, pointing at the bodies it carries (or at its
/// tip - the middle finger, the top of the skull, the end of the toes).
///
/// The caller owns the returned slice. Names point into `body_names`.
pub fn measureRanges(
    gpa: Allocator,
    rest: Posed,
    captures: []const []const u8,
) ![]Range {
    assertf(eql(u8, body_names[0], "Hips"), @src(), "measureRanges: the root must come first", .{});
    const measured: []const []const u8 = body_names[1..];
    const count: usize = measured.len;

    // In the rest pose, for each joint: its chain of skeleton bones, the chain's rest turn, and its bone
    // axis in its own rest frame.
    const chains: [][]usize = try gpa.alloc([]usize, count);
    defer gpa.free(chains);
    var chained: usize = 0;
    defer for (chains[0..chained]) |chain| {
        gpa.free(chain);
    };
    const rest_turns: []Quat = try gpa.alloc(Quat, count);
    defer gpa.free(rest_turns);
    const axes: []Vec = try gpa.alloc(Vec, count);
    defer gpa.free(axes);
    for (measured, 0..) |name, m| {
        const bone: usize = rest.find(name) orelse return error.BodyNotInSkeleton;
        // The chain, from the body upward to just below its parent body.
        var up_to: usize = 0;
        var walk: i32 = @intCast(bone);
        while (walk >= 0) : (walk = rest.bones[@intCast(walk)].parent) {
            if (walk != bone and isBody(rest.bones[@intCast(walk)].name)) {
                break;
            }
            up_to += 1;
        }
        const chain: []usize = try gpa.alloc(usize, up_to);
        chains[m] = chain;
        chained += 1;
        // Filled from the top down, so that the rotations compose parent first.
        walk = @intCast(bone);
        var slot: usize = up_to;
        while (slot > 0) : (walk = rest.bones[@intCast(walk)].parent) {
            slot -= 1;
            chain[slot] = @intCast(walk);
        }
        var turn: Quat = qidentity();
        for (chain) |k| {
            turn = qmul(turn, rest.locals[k]);
        }
        rest_turns[m] = turn;

        // Where the bone points: the middle of the bodies it carries, or its tip.
        var ahead: Vec = vec(0, 0, 0);
        var carried: f32 = 0.0;
        for (rest.bones, 0..) |other, k| {
            if (k != bone and isBody(other.name) and other.parent >= 0) {
                const above: ?usize = bodyAbove(rest, @intCast(other.parent));
                if (above != null and above.? == bone) {
                    ahead += rest.positions[k];
                    carried += 1.0;
                }
            }
        }
        if (carried > 0.0) {
            ahead = ahead / splat(carried);
        } else {
            const tip: []const u8 = tipOf(name) orelse return error.BodyWithoutTip;
            ahead = rest.at(tip) orelse return error.NoTipBone;
        }
        axes[m] = rotate(conjugate(rest.rotations[bone]), normalize3(ahead - rest.positions[bone]));
    }

    // Every frame of every capture: the three angles, per joint.
    var totals: []ArrayList(f32) = try gpa.alloc(ArrayList(f32), count);
    defer gpa.free(totals);
    var swings: []ArrayList(f32) = try gpa.alloc(ArrayList(f32), count);
    defer gpa.free(swings);
    var twists: []ArrayList(f32) = try gpa.alloc(ArrayList(f32), count);
    defer gpa.free(twists);
    for (0..count) |m| {
        totals[m] = .empty;
        swings[m] = .empty;
        twists[m] = .empty;
    }
    defer for (0..count) |m| {
        totals[m].deinit(gpa);
        swings[m].deinit(gpa);
        twists[m].deinit(gpa);
    };
    for (captures) |bytes| {
        var data: codecs.bvh.Data = try codecs.bvh.parse(gpa, bytes, null);
        defer data.deinit();
        // Each chain's bones, found by name in this capture's own skeleton.
        const lookup: [][]usize = try gpa.alloc([]usize, count);
        defer gpa.free(lookup);
        var looked: usize = 0;
        defer for (lookup[0..looked]) |found| {
            gpa.free(found);
        };
        for (chains, 0..) |chain, m| {
            const found: []usize = try gpa.alloc(usize, chain.len);
            lookup[m] = found;
            looked += 1;
            for (chain, 0..) |k, c| {
                found[c] = for (data.joints, 0..) |joint, j| {
                    if (eql(u8, joint.name, rest.bones[k].name)) {
                        break j;
                    }
                } else return error.CaptureMissesJoint;
            }
        }
        const locals: []Quat = try gpa.alloc(Quat, data.joints.len);
        defer gpa.free(locals);
        for (0..data.frame_count) |f| {
            const frame: []const f32 = data.frame(f);
            var taken: usize = 0;
            for (data.joints, 0..) |joint, j| {
                var place: Vec = vec(0, 0, 0);
                var turn: Quat = qidentity();
                for (joint.channels) |channel| {
                    applyChannel(channel, frame[taken], &place, &turn);
                    taken += 1;
                }
                locals[j] = turn;
            }
            for (lookup, 0..) |found, m| {
                var pose: Quat = qidentity();
                for (found) |j| {
                    pose = qmul(pose, locals[j]);
                }
                const joint: Quat = jointFromLocal(rest_turns[m], pose);
                const split: SwingTwist = swingTwist(joint, axes[m]);
                try totals[m].append(gpa, degFromRad(2.0 * atan2Rad(length3(joint), @abs(joint[3]))));
                try swings[m].append(gpa, split.swing);
                try twists[m].append(gpa, split.twist);
            }
        }
    }

    const ranges: []Range = try gpa.alloc(Range, count);
    for (measured, 0..) |name, m| {
        const total: []f32 = totals[m].items;
        const swing: []f32 = swings[m].items;
        const twist: []f32 = twists[m].items;
        sortSlice(f32, total, {}, std.sort.asc(f32));
        sortSlice(f32, swing, {}, std.sort.asc(f32));
        sortSlice(f32, twist, {}, std.sort.asc(f32));
        ranges[m] = .{
            .name = name,
            .frames = total.len,
            .total_limit = percentile(total, 0.995),
            .total_max = total[total.len - 1],
            .swing_limit = percentile(swing, 0.995),
            .swing_max = swing[swing.len - 1],
            .twist_low = percentile(twist, 0.0025),
            .twist_high = percentile(twist, 0.9975),
            .twist_min = twist[0],
            .twist_max = twist[twist.len - 1],
        };
    }
    return ranges;
}

// -------- R6b: the model, assembled --------

/// The one turn between Geno's world and the engine's. Geno's files are y-up; the engine's robots are
/// z-up (MuJoCo's convention - gravity along -z). A quarter turn about x takes one to the other:
/// (x, y, z) goes to (x, -z, y).
pub const y_up_to_z_up: Quat = .{ 0.70710678, 0.0, 0.0, 0.70710678 };

/// How far past the library's largest turn a joint may go. R6 found the 99.5 % limits too tight - most
/// joints' rarest frames pass them by 2 to 10 degrees - so a limit is the whole library's maximum plus
/// this, and every captured frame is reachable.
pub const range_margin_deg: f32 = 5.0;

const ModelError = error{ OutOfMemory, BodyNotInMesh, BodyWithoutRange };

/// Every ball joint's ARMATURE - rotor inertia on the joint's own degrees of freedom - and DAMPING: the old
/// robot's own defaults, and MuJoCo's standard remedy for light links (hands, toes, the neck bones, the
/// clavicles) stepped at 60 Hz against a stiff floor. Armature adds inertia to a joint's motion alone, so
/// the body's measured masses are untouched. (No passive STIFFNESS, which the old robot also had: it would
/// pull every joint toward the bind pose and bias every pose Geno holds.)
pub const joint_armature: f32 = 0.01;
/// The floor's friction. A contact's friction is the geometric mean of the two surfaces' - Geno's shapes
/// carry MJCF's 1.0 - so the floor's own number sets how well the feet grip. Measured on the held stand:
/// at the collision world's default (0.5, so 0.71 combined) a foot SKATED 28 cm in 2 s while the robot only
/// tried to stand; at 4.0 (2.0 combined), 5 cm. 2.0 (1.41 combined) is a grippy shoe on a floor. (The servo-
/// only get-up scores lower with grip - 2.60 s against 3.02 - because sliding had let the body follow a
/// reference that sinks into the floor while lying down: a score that rewarded skating.)
pub const floor_friction: f32 = 2.0;

/// DReCon's choice of bodies, in Geno's names - the same anatomy the old robot's policy used: the feet, the
/// chest, the head and the forearms WATCHED; the spine above the pelvis, the legs and the upper arms
/// ACTUATED, elbows and toes left to the reference. Geno's root is its hips, so the old robot's "pelvis"
/// joint is Geno's first spine joint. Ten actuated ball joints: 30 of the robot's 69 action dimensions.
pub const drecon_watched = [_][]const u8{
    "LeftToeBase", "RightToeBase", "Spine3", "Head", "LeftForeArm", "RightForeArm",
};
pub const drecon_actuated = [_][]const u8{
    "Spine",      "Spine1",   "LeftUpLeg", "LeftLeg", "LeftFoot",
    "RightUpLeg", "RightLeg", "RightFoot", "LeftArm", "RightArm",
};

/// The armature that lets Geno STAND (S2c): in the task's servo a joint's strength is its free-flight inertia,
/// and 2 on every joint makes each as strong standing as the load it carries needs. With the capture-point
/// reflex it holds the T-pose the full 10 s; it costs the dance nothing (1.26 s against 1.24 for the servo).
pub const standing_armature: f32 = 2.0;

/// Geno's physics, as everything that trains, judges or shows him builds it: 60 steps a second, Earth's gravity
/// along -z, room for a whole body's contacts and joint limits at once, and the Newton solver set as MuJoCo
/// Playground trains its humanoids - one definition, so that a program pacing its frames to the physics reads the
/// model's own timestep (`Model.opt.timestep`), and so that the physics a policy is trained in is the physics it
/// plays in.
///
/// * THREE NEWTON ROUNDS AT MOST, FIVE LINE-SEARCH ITERATIONS AT MOST - Playground's G1, T1 and Berkeley humanoid.
/// Measured on Geno walking and running at 60 Hz, a capped solve against the converged one at the same states: 0.15%
/// of the largest acceleration apart on average (two rounds 1.6%, one round 12%), at the converged solve's cost on
/// average - 1.78 rounds a step against 1.81 on the walk, most steps ending in one or two - the cap cutting only the
/// slow tail.
///
/// * MUJOCO'S DEFAULT INERTIA FOR EACH ROW'S SOFTNESS, from the reference pose (`rbt.ConstraintInertia`). Measured on
/// Geno's contacts: 0.90 of the exact inertia on average, 99.8% of rows within a factor of two, the same survival
/// under the servo, and 8.5% off the forward pass - no back-substitution through M for every row of every step.
///
/// The warm start stays MuJoCo's, on: on Geno at 60 Hz it is as cheap as a cold start or a little cheaper.
pub fn physicsOptions() rbt.Options {
    var options: rbt.Options = .{ .timestep = 1.0 / 60.0, .gravity = vec(0, 0, -9.81), .max_contacts = 256 };
    options.solver.algorithm = .newton;
    options.solver.max_iterations = 3;
    options.solver.line_search_iterations = 5;
    options.constraint_inertia = .reference_pose;
    return options;
}

const robot_mjcf = @import("robot_mjcf.zig");

const mjcf = @import("mjcf.zig");

/// HOW HIS JOINTS ARE DRIVEN (robotgpu_plan.md, 4.36). In every axis of his ball joints turns a flywheel, and the
/// joint's spring gives the torque that all it turns, the flywheel with it, needs for the acceleration it asks for. So
/// a joint holds as much as its flywheel is heavy - and answers as slowly: a leg with 2 kg m^2 at the hip, the knee and
/// the ankle meets the floor like a pole, whatever its springs do, and the floor stops him with several times his
/// weight. A light flywheel with quick springs holds him as well and gives way.
///
/// A policy knows the body it learned with and no other: its file says how that body's joints were driven
/// (`robot_dynaflow_trainer.Player.drive`), and whoever plays it builds that body.
pub const Drive = struct {
    /// How heavy the flywheel is in each axis of each ball joint, in kg m^2 (`mjcf.Joint.armature`).
    flywheels: f32 = standing_armature,
    /// How fast a joint's spring swings by itself where its limb's stiffness is 0, in turns a second
    /// (`robot_track.Gains.frequency`).
    hertz: f32 = (robot_track.Gains{}).frequency,

    /// Whether a body can be driven so: both numbers finite and above 0.
    pub fn isUsable(drive: Drive) bool {
        const are_finite: bool = isFinite(drive.flywheels) and isFinite(drive.hertz);
        return are_finite and drive.flywheels > 0 and drive.hertz > 0;
    }

    /// The flywheels put into the joints of `robot`, before its physics model is built (`robot_mjcf.build`).
    pub fn putInto(drive: Drive, robot: *mjcf.Robot) void {
        for (robot.joints) |*joint| {
            if (joint.kind == .ball) {
                joint.armature = drive.flywheels;
            }
        }
    }

    /// The flywheels put into a model that is built already - a page that plays one policy after another in one body -
    /// and what the model measured with the old ones measured again. Memory: `gpa`'s, freed before the return.
    pub fn putIntoModel(drive: Drive, gpa: Allocator, model: *rbt.Model) !void {
        for (model.joint_type, model.joint_first_dof) |kind, first_dof| {
            if (kind == .ball) {
                @memset(model.dof_armature[first_dof..][0..3], drive.flywheels);
            }
        }
        try rbt.refreshReferenceInverseWeights(gpa, model);
    }
};

/// THE CAPTURE-POINT REFLEX (S2c), shared by `ServoRun` and the page: lean the body back through the ankles'
/// targets when its capture point drifts ahead of the feet. Treat the body as an inverted pendulum on its
/// feet: its capture point, `com + velocity / omega` with `omega = sqrt(g / height)`, is where the centre of
/// mass would come to rest if the feet were put there. A foot held flat by the floor, turned +d against its
/// shin, tips everything above it by -d - and -d about the sideways axis x is BACKWARD here, since Geno faces
/// -y in the engine's z-up world. Fore and aft only for now: the T-pose falls forward.
pub const Reflex = struct {
    /// The feet's bodies, where their ball joints keep their quaternions, and the root whose subtree's
    /// centre of mass is the whole body's.
    feet: [2]u32,
    foot_adr: [2]usize,
    root: u32,
    /// The centre of mass one frame ago, for its velocity.
    com_before: Vec = .{ 0, 0, 0, 0 },
    have_com: bool = false,

    pub fn init(imported: *const robot_mjcf.Imported, root: u32) !Reflex {
        const m: *const rbt.Model = &imported.model;
        var reflex: Reflex = .{ .feet = undefined, .foot_adr = undefined, .root = root };
        for ([_][]const u8{ "LeftFoot", "RightFoot" }, 0..) |name, k| {
            reflex.feet[k] = imported.bodyIndex(name) orelse return error.NoFoot;
            const joint: usize = for (m.joint_body, 0..) |owner, j| {
                if (owner == reflex.feet[k]) {
                    break j;
                }
            } else return error.FootWithoutJoint;
            reflex.foot_adr[k] = m.joint_first_coordinate[joint];
        }
        return reflex;
    }

    /// Forget the last frame: after any jump, the next velocity would be the jump's.
    pub fn forget(self: *Reflex) void {
        self.have_com = false;
    }

    /// `target` with the lean in its ankles, written into `goal` - `gain` radians per metre of capture point
    /// ahead of the feet, clamped to 0.35 rad (about 20 degrees).
    pub fn apply(
        self: *Reflex,
        d: *const rbt.Data,
        gain: f32,
        frame_time: f32,
        target: []const f32,
        goal: []f32,
    ) void {
        const com: Vec = d.subtree_centres_of_mass[self.root];
        const velocity: Vec = if (self.have_com) (com - self.com_before) / splat(frame_time) else vec(0, 0, 0);
        self.com_before = com;
        self.have_com = true;
        const support: Vec = (d.body_positions[self.feet[0]] + d.body_positions[self.feet[1]]) * splat(0.5);
        const omega: f32 = @sqrt(9.81 / @max(com[2], 0.3));
        const capture: Vec = com + velocity / splat(omega);
        const ahead: f32 = support[1] - capture[1];
        const lean: f32 = clamp(gain * ahead, -0.35, 0.35);
        @memcpy(goal, target);
        const turn: Quat = quatFromAxisAngle(vec(1, 0, 0), lean);
        for (self.feet, self.foot_adr) |foot, adr| {
            // The turn about the world's x, carried into the ankle joint's own frame (w last: R7).
            const world: Quat = d.body_orientations[foot];
            const local: Quat = qmul(qmul(conjugate(world), turn), world);
            const q: []f32 = goal[adr..][0..4];
            const bent: Quat = qmul(.{ q[0], q[1], q[2], q[3] }, local);
            q[0] = bent[0];
            q[1] = bent[1];
            q[2] = bent[2];
            q[3] = bent[3];
        }
    }
};

/// The servo's spring for Geno: the task's defaults - a critically damped 20 Hz spring - with ONE change,
/// chosen by the tuning sweep over the get-up (the "S1 tuning sweep" test): the acceleration cap raised from
/// 400 to 3000 rad/s^2. The cap was clipping the servo's authority exactly when the body needed it: mean
/// time to failure on the get-up 2.61 -> 3.02 s. (Higher caps change nothing - it stops binding near 3000;
/// heavier armature and damping, alone or combined, did not beat it.)
pub const servo_gains: robot_track.Gains = .{ .max_acceleration = 3000.0 };
pub const joint_damping: f32 = 0.2;

/// Which body carries a fitted shape. Every shape rides its own bone - except the neck's, which rides
/// Neck1: the shapes are designed to OVERLAP at every joint (so a joint reads as connected), and the
/// engine, like MuJoCo, only spares ADJACENT bodies from colliding. With Neck1 a body again (the copy
/// must stay exact), the neck capsule on Neck would sit two joints from the head it overlaps by 9.5 cm -
/// and that overlap, collided, threw the standing robot through the floor. On Neck1 it is adjacent to the
/// head. The chest's own overlaps across shapeless bodies - with the neck, and with the upper arms across
/// the clavicles - are named in the model's contact exclusions instead (`writeExclusions`).
pub fn carrierOf(bone: []const u8) []const u8 {
    return if (eql(u8, bone, "Neck")) "Neck1" else bone;
}

/// One collision shape of Geno's model in its body's frame, as the model file states it.
const ShapeRecord = union(enum) {
    /// A fitted capsule whose two ends met: a sphere at their middle (the pelvis).
    sphere: Sphere,
    /// A capsule, from one end of its segment to the other.
    capsule: Capsule,
    /// A box: its centre, its turn and its half sizes.
    box: Box,

    const Sphere = struct { centre: Vec, radius: f32 };
    const Capsule = struct { from: Vec, to: Vec, radius: f32 };
    const Box = struct { centre: Vec, facing: Quat, half: Vec };
};

/// ONE BODY OF GENO's MODEL, as the model file states it: where the body sits and how it is turned in its parent's
/// frame (the root, in the world turned z-up), its joint's limit, its mass with its centre and inertia in its own
/// frame, and its collision shape. `modelRecords` makes them from the measurements; `writeRecords` writes them.
const BodyRecord = struct {
    /// The body's name: its capture joint's.
    name: []const u8,
    /// How deep in the tree the body hangs: the root at 0.
    depth: usize,
    /// The record of the body it hangs from; none for the root.
    parent: ?usize,
    place: Vec,
    facing: Quat,
    /// The ball joint's largest turn, in degrees; none at the root, whose joint is free.
    range_degrees: ?f32,
    mass: f32,
    centre: Vec,
    inertia: [3][3]f32,
    /// The body's collision shape; the clavicles and `Neck` carry none.
    shape: ?ShapeRecord,
};

/// The body above a record's own, in both of its numberings: its bone in the bind pose, and its record.
const RecordAbove = struct { bone: usize, record: usize };

const RecordError = ModelError || error{ BodyWithTwoShapes, NoRoot };

/// One body's record, and then its children's, depth first - the order the file nests them in.
fn appendBodyRecords(
    gpa: Allocator,
    records: *ArrayList(BodyRecord),
    rest: Posed,
    mesh: Mesh,
    masses: BodyVolume,
    ranges: []const Range,
    bone: usize,
    above: ?RecordAbove,
    depth: usize,
) RecordError!void {
    const name: []const u8 = rest.bones[bone].name;
    const here: Vec = rest.positions[bone];
    const turn: Quat = rest.rotations[bone];

    // Where the body sits, and how it is turned, in its parent body's frame - both straight from the bind pose. The
    // root alone is placed in the world, and only it meets the z-up turn.
    var place: Vec = undefined;
    var facing: Quat = undefined;
    if (above) |up| {
        const back: Quat = conjugate(rest.rotations[up.bone]);
        place = rotate(back, here - rest.positions[up.bone]);
        facing = qmul(back, turn);
    } else {
        place = rotate(y_up_to_z_up, here);
        facing = qmul(y_up_to_z_up, turn);
    }

    // The joint: free at the root, a ball everywhere else, limited by the library's largest turn.
    var range_degrees: ?f32 = null;
    if (above != null) {
        const range: Range = for (ranges) |candidate| {
            if (eql(u8, candidate.name, name)) {
                break candidate;
            }
        } else return error.BodyWithoutRange;
        range_degrees = @min(range.total_max + range_margin_deg, 180.0);
    }

    // The body's own mass (R5, cut at the joints: R5b), its centre and inertia moved into its frame.
    const share: Share = masses.shares[mesh.joint(name) orelse return error.BodyNotInMesh];
    const centre: Vec = rotate(conjugate(turn), share.centre() - here);
    const world: [3][3]f32 = share.inertia();
    // The body's axes, seen from the world; the tensor in the body's frame is I_ij = a_i . I a_j.
    var axes: [3][3]f32 = undefined;
    inline for (0..3) |i| {
        var unit: Vec = vec(0, 0, 0);
        unit[i] = 1.0;
        const a: Vec = rotate(turn, unit);
        axes[i] = .{ a[0], a[1], a[2] };
    }
    var local: [3][3]f32 = undefined;
    for (0..3) |i| {
        for (0..3) |j| {
            var sum: f32 = 0.0;
            for (0..3) |r| {
                for (0..3) |c| {
                    sum += axes[i][r] * world[r][c] * axes[j][c];
                }
            }
            local[i][j] = sum;
        }
    }

    // The body's collision shape (R4), carried into its frame - at most one: each fitted shape has one carrier.
    var shape: ?ShapeRecord = null;
    for (shapes.geoms) |geom| {
        if (!eql(u8, carrierOf(geom.bone), name)) {
            continue;
        }
        if (shape != null) {
            return error.BodyWithTwoShapes;
        }
        const back: Quat = conjugate(turn);
        switch (geom.shape) {
            .capsule => {
                const a: Vec = rotate(back, vec(geom.a[0], geom.a[1], geom.a[2]) - here);
                const b: Vec = rotate(back, vec(geom.b[0], geom.b[1], geom.b[2]) - here);
                // A capsule whose ends meet IS a sphere - the pelvis is one: its section is no wider than it is
                // deep, so the fit left it no length. MJCF's `fromto` needs a direction to point the capsule
                // along, and a zero-length segment has none; a sphere needs none.
                if (length3(b - a) < 1.0e-4) {
                    shape = .{ .sphere = .{ .centre = (a + b) * splat(0.5), .radius = geom.radius } };
                } else {
                    shape = .{ .capsule = .{ .from = a, .to = b, .radius = geom.radius } };
                }
            },
            .box => {
                const r: [4]f32 = geom.rotation;
                shape = .{ .box = .{
                    .centre = rotate(back, vec(geom.a[0], geom.a[1], geom.a[2]) - here),
                    .facing = qmul(back, .{ r[0], r[1], r[2], r[3] }),
                    .half = vec(geom.half[0], geom.half[1], geom.half[2]),
                } };
            },
        }
    }

    try records.append(gpa, .{
        .name = name,
        .depth = depth,
        .parent = if (above) |up| up.record else null,
        .place = place,
        .facing = facing,
        .range_degrees = range_degrees,
        .mass = share.mass(),
        .centre = centre,
        .inertia = local,
        .shape = shape,
    });
    const own: RecordAbove = .{ .bone = bone, .record = records.items.len - 1 };

    // The bodies hanging off this one: every body whose nearest body above is this.
    for (rest.bones, 0..) |other, k| {
        if (k != bone and isBody(other.name) and other.parent >= 0) {
            if (bodyAbove(rest, @intCast(other.parent))) |body_above| {
                if (body_above == bone) {
                    try appendBodyRecords(gpa, records, rest, mesh, masses, ranges, k, own, depth + 1);
                }
            }
        }
    }
}

/// EVERY BODY OF GENO's MODEL as the file states it (`BodyRecord`), in the order the file nests them: depth first
/// from the root. Each body's frame is its bone's in the bind pose; its mass and shape are carried into that frame
/// from the bind pose's world, where they were measured. The caller owns the records.
pub fn modelRecords(
    gpa: Allocator,
    rest: Posed,
    mesh: Mesh,
    masses: BodyVolume,
    ranges: []const Range,
) RecordError![]BodyRecord {
    var records: ArrayList(BodyRecord) = .empty;
    errdefer records.deinit(gpa);
    const root: usize = rest.find(body_names[0]) orelse return error.NoRoot;
    try appendBodyRecords(gpa, &records, rest, mesh, masses, ranges, root, null, 0);
    return records.toOwnedSlice(gpa);
}

/// Two spaces a level, the root's body two levels in (inside `<mujoco>` and `<worldbody>`).
fn indentRecord(
    gpa: Allocator,
    text: *ArrayList(u8),
    depth: usize,
) error{OutOfMemory}!void {
    try text.appendNTimes(gpa, ' ', 2 * (depth + 2));
}

/// One body's opening tag, joint, inertial and shape.
fn writeBodyRecord(
    gpa: Allocator,
    text: *ArrayList(u8),
    record: BodyRecord,
) error{OutOfMemory}!void {
    const place: Vec = record.place;
    const facing: Quat = record.facing;
    try indentRecord(gpa, text, record.depth);
    // MJCF writes a quaternion scalar-first: w x y z.
    try text.print(gpa, "<body name=\"{s}\" pos=\"{d:.6} {d:.6} {d:.6}\" " ++
        "quat=\"{d:.7} {d:.7} {d:.7} {d:.7}\">\n", .{
        record.name, place[0], place[1], place[2], facing[3], facing[0], facing[1], facing[2],
    });
    try indentRecord(gpa, text, record.depth + 1);
    if (record.range_degrees) |range_degrees| {
        try text.print(gpa, "<joint name=\"{s}\" type=\"ball\" range=\"0 {d:.2}\" " ++
            "armature=\"{d}\" damping=\"{d}\"/>\n", .{
            record.name,
            range_degrees,
            joint_armature,
            joint_damping,
        });
    } else {
        try text.appendSlice(gpa, "<freejoint/>\n");
    }
    const centre: Vec = record.centre;
    const local: [3][3]f32 = record.inertia;
    try indentRecord(gpa, text, record.depth + 1);
    // MJCF's full inertia order: Ixx Iyy Izz Ixy Ixz Iyz.
    try text.print(gpa, "<inertial pos=\"{d:.6} {d:.6} {d:.6}\" mass=\"{d:.5}\" " ++
        "fullinertia=\"{e:.6} {e:.6} {e:.6} {e:.6} {e:.6} {e:.6}\"/>\n", .{
        centre[0],   centre[1],   centre[2],   record.mass,
        local[0][0], local[1][1], local[2][2], local[0][1],
        local[0][2], local[1][2],
    });
    // Massless: the body already weighs what its flesh weighs (R5), and a shape - sized to meet the floor where the
    // skin does - must not add a second guess at it.
    const shape: ShapeRecord = record.shape orelse return;
    try indentRecord(gpa, text, record.depth + 1);
    switch (shape) {
        .sphere => |sphere| {
            try text.print(gpa, "<geom name=\"{s}\" type=\"sphere\" " ++
                "pos=\"{d:.6} {d:.6} {d:.6}\" size=\"{d:.6}\" mass=\"0\"/>\n", .{
                record.name, sphere.centre[0], sphere.centre[1], sphere.centre[2], sphere.radius,
            });
        },
        .capsule => |capsule| {
            const a: Vec = capsule.from;
            const b: Vec = capsule.to;
            try text.print(gpa, "<geom name=\"{s}\" type=\"capsule\" " ++
                "fromto=\"{d:.6} {d:.6} {d:.6} {d:.6} {d:.6} {d:.6}\" size=\"{d:.6}\" mass=\"0\"/>\n", .{
                record.name, a[0], a[1], a[2], b[0], b[1], b[2], capsule.radius,
            });
        },
        .box => |box| {
            const at: Vec = box.centre;
            const turned: Quat = box.facing;
            try text.print(gpa, "<geom name=\"{s}\" type=\"box\" pos=\"{d:.6} {d:.6} {d:.6}\" " ++
                "quat=\"{d:.7} {d:.7} {d:.7} {d:.7}\" size=\"{d:.6} {d:.6} {d:.6}\" mass=\"0\"/>\n", .{
                record.name, at[0],       at[1],       at[2],
                turned[3],   turned[0],   turned[1],   turned[2],
                box.half[0], box.half[1], box.half[2],
            });
        },
    }
}

/// The closest distance between two segments (Ericson, Real-Time Collision Detection, 5.1.9). A sphere is
/// a segment of no length.
fn segmentGap(p1: Vec, q1: Vec, p2: Vec, q2: Vec) f32 {
    const d1: Vec = q1 - p1;
    const d2: Vec = q2 - p2;
    const r: Vec = p1 - p2;
    const a: f32 = dot3(d1, d1);
    const e: f32 = dot3(d2, d2);
    const f: f32 = dot3(d2, r);
    var s: f32 = 0.0;
    var t: f32 = 0.0;
    if (a <= 1.0e-12 and e <= 1.0e-12) {
        return length3(r);
    }
    if (a <= 1.0e-12) {
        t = clamp(f / e, 0.0, 1.0);
    } else {
        const c: f32 = dot3(d1, r);
        if (e <= 1.0e-12) {
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            const b: f32 = dot3(d1, d2);
            const denominator: f32 = a * e - b * b;
            s = if (denominator > 1.0e-12) clamp((b * f - c * e) / denominator, 0.0, 1.0) else 0.0;
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    return length3((p1 + d1 * splat(s)) - (p2 + d2 * splat(t)));
}

/// SELF-COLLISION, OFF FOR NOW: the copied dance puts Geno's limbs inside each other - hand
/// into hand 62 mm, hand into forearm 57, spine into forearm 33 (the fitted shapes are fuller than the actor's
/// flesh) - and the solver throws them apart, a limb missing the next frame by up to 29 mm in one step. A
/// learner would be punished for overlaps no policy can undo. So the model excludes every pair of Geno's
/// bodies; set this back to `true` once training works, and it excludes only the pairs overlapping at rest.
pub const self_collision: bool = false;

/// SHAPES THAT OVERLAP AT REST NEVER COLLIDE. The shapes are designed to overlap - at every joint, so a
/// joint reads as connected, and down the torso, whose pills stack into one body. Shapes that already
/// overlap in the rest pose are one piece of the body, not two things colliding; left to collide, the
/// torso's pills - each overlapping the one TWO joints away, not just its neighbour - blow the spine apart
/// on the very first step. The engine spares adjacent bodies on its own; every other pair of shapes that
/// overlaps at rest is named here (MuJoCo's own practice). Capsules and the pelvis's sphere only: the
/// feet's and toes' boxes overlap nothing but their adjacent neighbours.
///
/// While `self_collision` is off, EVERY pair of shape-carrying bodies is excluded instead: Geno collides with
/// the floor and nothing else.
fn writeExclusions(gpa: Allocator, text: *ArrayList(u8)) !void {
    if (!self_collision) {
        // Each shape-carrying body once, in the table's order, then every pair of them.
        var carriers: [shapes.geoms.len][]const u8 = undefined;
        var count: usize = 0;
        for (shapes.geoms) |geom| {
            const body: []const u8 = carrierOf(geom.bone);
            const seen: bool = for (carriers[0..count]) |known| {
                if (eql(u8, known, body)) {
                    break true;
                }
            } else false;
            if (!seen) {
                carriers[count] = body;
                count += 1;
            }
        }
        for (carriers[0..count], 0..) |first, i| {
            for (carriers[i + 1 .. count]) |second| {
                try text.print(gpa, "    <exclude body1=\"{s}\" body2=\"{s}\"/>\n", .{ first, second });
            }
        }
        return;
    }
    for (shapes.geoms, 0..) |first, i| {
        if (first.shape != .capsule) {
            continue;
        }
        for (shapes.geoms[i + 1 ..]) |second| {
            if (second.shape != .capsule) {
                continue;
            }
            const gap: f32 = segmentGap(
                vec(first.a[0], first.a[1], first.a[2]),
                vec(first.b[0], first.b[1], first.b[2]),
                vec(second.a[0], second.a[1], second.a[2]),
                vec(second.b[0], second.b[1], second.b[2]),
            );
            if (gap < first.radius + second.radius) {
                try text.print(gpa, "    <exclude body1=\"{s}\" body2=\"{s}\"/>\n", .{
                    carrierOf(first.bone),
                    carrierOf(second.bone),
                });
            }
        }
    }
}

/// The model's MJCF from its records (`modelRecords`): the floor, the bodies nested as the records' depths say, and the
/// contact exclusions. The caller owns the text.
fn writeRecords(gpa: Allocator, records: []const BodyRecord) error{OutOfMemory}![]u8 {
    var text: ArrayList(u8) = .empty;
    errdefer text.deinit(gpa);
    try text.appendSlice(gpa, "<mujoco model=\"geno\">\n  <compiler angle=\"degree\"/>\n  <worldbody>\n");
    // The floor: the z = 0 plane of the engine's z-up world, where Geno's y = 0 lands.
    try text.appendSlice(gpa, "    <geom name=\"floor\" type=\"plane\" size=\"20 20 0.1\"/>\n");
    for (records, 0..) |record, index| {
        try writeBodyRecord(gpa, &text, record);
        // The next record is a child of this one, or it climbs back up: close this body and each body above it
        // that the next one is not inside - down to the next one's depth, or to the root's after the last.
        const next_depth: usize = if (index + 1 < records.len) records[index + 1].depth else 0;
        const next_is_child: bool = index + 1 < records.len and next_depth == record.depth + 1;
        if (next_is_child) {
            continue;
        }
        var closing: usize = record.depth + 1;
        while (closing > next_depth) {
            closing -= 1;
            try indentRecord(gpa, &text, closing);
            try text.appendSlice(gpa, "</body>\n");
        }
    }
    try text.appendSlice(gpa, "  </worldbody>\n  <contact>\n");
    try writeExclusions(gpa, &text);
    try text.appendSlice(gpa, "  </contact>\n</mujoco>\n");
    return text.toOwnedSlice(gpa);
}

/// R6b: write the robot as MJCF - the kinematic tree, its mass, its collision shapes and the floor.
/// The actuators and the standing guard follow.
///
/// How it is built - and why a capture will copy onto it exactly:
///   - **every body's frame IS its bone's frame in the rest pose** (R2): its `pos` and `quat` are the
///     bone's rest place and turn relative to its parent body, straight from the bind pose. With every
///     joint at zero the model stands in the bind pose - to the micrometre, which the R6b test checks
///     through the engine's own kinematics.
///   - **only the root meets the z-up turn.** Everything below it is relative, and relative numbers do
///     not care which way is up - so a capture's joint rotations (`jointFromLocal`) drive the model
///     exactly as they come, with no conversion anywhere.
///   - **every joint is a ball** (D18, from R6: the elbows twist across about 75 degrees and the right
///     knee 46 - a hinge would throw captured motion away), limited to the library's largest turn plus
///     `range_margin_deg`.
///   - **masses and inertias are the body's own** (R5, cut at the joints: R5b), as full tensors in each
///     body's frame.
///
/// Every bone the captures turn is a body (see `body_names`), so a capture copies onto it bone for bone.
/// (Folding Neck1 into the head was tried and measured: 12.9 mm off at the head. Not a copy.) The caller
/// owns the returned text.
pub fn writeModel(
    gpa: Allocator,
    rest: Posed,
    mesh: Mesh,
    masses: BodyVolume,
    ranges: []const Range,
) ![]u8 {
    const records: []BodyRecord = try modelRecords(gpa, rest, mesh, masses, ranges);
    defer gpa.free(records);
    return writeRecords(gpa, records);
}

// -------- R7: retargeting, which is now a copy --------

/// One frame of a capture, read into every joint's local place (from its position channels) and local
/// turn (from its rotation channels, in the file's own order).
pub fn captureFrame(
    capture: codecs.bvh.Data,
    frame: usize,
    places: []Vec,
    turns: []Quat,
) void {
    const values: []const f32 = capture.frame(frame);
    var taken: usize = 0;
    for (capture.joints, 0..) |joint, j| {
        var place: Vec = vec(joint.offset[0], joint.offset[1], joint.offset[2]) * splat(cm);
        var turn: Quat = qidentity();
        for (joint.channels) |channel| {
            applyChannel(channel, values[taken], &place, &turn);
            taken += 1;
        }
        places[j] = place;
        turns[j] = turn;
    }
}

/// Writes a capture's frames into the robot's position vector - R7, retargeting, which on a robot built
/// from the capture's own skeleton is a COPY: each body's joint takes `jointFromLocal(rest, pose)` of the
/// capture joints it carries, and the root takes the capture root's place and turn, turned z-up.
///
/// Two of the engine's conventions matter here, and neither is assumed - both are read off the engine's
/// own rest pose, where every ball joint holds the identity and the root holds its rest place and turn:
/// where a quaternion keeps its w (MuJoCo writes it first), and whether the free joint's turn is the root's
/// whole world turn or a turn on top of the root body's own frame.
pub const Copier = struct {
    const Link = struct {
        /// Where this body's ball joint keeps its four numbers.
        adr: u32,
        /// The capture joints whose turns this body carries, parent first (one, while every turned bone
        /// is a body).
        chain: [4]u16,
        chain_len: u8,
        /// That chain's turn in the rest pose.
        rest: Quat,
    };
    links: []Link,
    root_adr: u32,
    root_joint: u16,
    w_first: bool,
    root_absolute: bool,
    /// The root body's rest turn in the engine's world - what a composed free joint turns on top of.
    root_rest: Quat,

    pub fn init(
        gpa: Allocator,
        imported: *const robot_mjcf.Imported,
        rest: Posed,
        capture: codecs.bvh.Data,
    ) !Copier {
        const model: *const rbt.Model = &imported.model;
        const links: []Link = try gpa.alloc(Link, body_names.len - 1);
        errdefer gpa.free(links);
        var copier: Copier = undefined;
        for (body_names, 0..) |name, n| {
            const body: u32 = imported.bodyIndex(name) orelse return error.BodyMissingFromModel;
            const joint: usize = for (model.joint_body, 0..) |owner, j| {
                if (owner == body) {
                    break j;
                }
            } else return error.BodyWithoutJoint;
            const captured: u16 = @intCast(for (capture.joints, 0..) |candidate, c| {
                if (eql(u8, candidate.name, name)) {
                    break c;
                }
            } else return error.CaptureMissesBody);
            if (n == 0) {
                copier.root_adr = model.joint_first_coordinate[joint];
                copier.root_joint = captured;
                continue;
            }
            // The chain, as in `measureRanges`: from this body up to just below its parent body.
            const bone: usize = rest.find(name) orelse return error.BodyNotInSkeleton;
            var chain: [4]u16 = undefined;
            var chain_length: u8 = 0;
            var walk: i32 = @intCast(bone);
            while (walk >= 0) : (walk = rest.bones[@intCast(walk)].parent) {
                if (walk != bone and isBody(rest.bones[@intCast(walk)].name)) {
                    break;
                }
                chain_length += 1;
            }
            walk = @intCast(bone);
            var turn: Quat = qidentity();
            var slot: u8 = chain_length;
            while (slot > 0) : (walk = rest.bones[@intCast(walk)].parent) {
                slot -= 1;
                const bone_name: []const u8 = rest.bones[@intCast(walk)].name;
                chain[slot] = @intCast(for (capture.joints, 0..) |candidate, c| {
                    if (eql(u8, candidate.name, bone_name)) {
                        break c;
                    }
                } else return error.CaptureMissesJoint);
            }
            for (chain[0..chain_length]) |c| {
                const rest_bone: usize = rest.find(capture.joints[c].name) orelse return error.BodyNotInSkeleton;
                turn = qmul(turn, rest.locals[rest_bone]);
            }
            links[n - 1] = .{
                .adr = model.joint_first_coordinate[joint],
                .chain = chain,
                .chain_len = chain_length,
                .rest = turn,
            };
        }
        // At rest a ball joint holds the identity: the 1 is its w.
        const first: f32 = model.reference_joint_positions[links[0].adr];
        const last: f32 = model.reference_joint_positions[links[0].adr + 3];
        const identity_found: bool = @abs(first - 1.0) < 1.0e-6 or @abs(last - 1.0) < 1.0e-6;
        assertf(identity_found, @src(), "Copier: rest ball joint reads {d}, {d}", .{
            first,
            last,
        });
        copier.w_first = @abs(first - 1.0) < 1.0e-6;
        copier.links = links;
        // At rest the root's turn is either its whole rest turn (absolute) or nothing on top of it.
        const root_bone: usize = rest.find(body_names[0]) orelse return error.NoRoot;
        copier.root_rest = qmul(y_up_to_z_up, rest.rotations[root_bone]);
        const held: Quat = copier.load(model.reference_joint_positions, copier.root_adr + 3);
        copier.root_absolute = @abs(dot4(held, copier.root_rest)) > 1.0 - 1.0e-5;
        const composed: bool = @abs(held[3]) > 1.0 - 1.0e-5;
        assertf(copier.root_absolute or composed, @src(), "Copier: the root's rest turn is neither", .{});
        return copier;
    }

    pub fn deinit(self: *Copier, gpa: Allocator) void {
        gpa.free(self.links);
    }

    fn load(self: Copier, qpos: []const f32, adr: u32) Quat {
        const q: []const f32 = qpos[adr .. adr + 4];
        return if (self.w_first) .{ q[1], q[2], q[3], q[0] } else .{ q[0], q[1], q[2], q[3] };
    }

    fn store(self: Copier, qpos: []f32, adr: u32, q: Quat) void {
        const out: []f32 = qpos[adr .. adr + 4];
        if (self.w_first) {
            out[0] = q[3];
            out[1] = q[0];
            out[2] = q[1];
            out[3] = q[2];
        } else {
            out[0] = q[0];
            out[1] = q[1];
            out[2] = q[2];
            out[3] = q[3];
        }
    }

    /// ONE FRAME READ BACK FROM `qpos` - `write` turned around: every body's capture joint's local turn into
    /// `out_turns` (indexed as the capture's joints), the root's local place into `out_root_place`, both in the
    /// capture's frame, y up. Every bone the captures turn is a body (`body_names`), so each body carries one capture
    /// joint and the reading is exact: a joint holds its turn away from rest, `jointFromLocal(rest, pose)`, which is
    /// rest* pose, and the pose is the rest times it. The root's place and turn come back from the z-up world as
    /// `write` sent them.
    /// Joints no body carries - the fingers, the ends - keep what `out_turns` held: the caller's rest turns.
    pub fn read(
        self: Copier,
        qpos: []const f32,
        out_turns: []Quat,
        out_root_place: *Vec,
    ) void {
        const z_up_to_y_up: Quat = conjugate(y_up_to_z_up);
        const place: Vec = vec(qpos[self.root_adr], qpos[self.root_adr + 1], qpos[self.root_adr + 2]);
        out_root_place.* = rotate(z_up_to_y_up, place);
        const held: Quat = self.load(qpos, self.root_adr + 3);
        const whole: Quat = if (self.root_absolute) held else qmul(self.root_rest, held);
        out_turns[self.root_joint] = qmul(z_up_to_y_up, whole);
        for (self.links) |link| {
            assertf(link.chain_len == 1, @src(), "Copier.read: a body carrying {d} capture joints", .{link.chain_len});
            const joint_turn: Quat = self.load(qpos, link.adr);
            out_turns[link.chain[0]] = qmul(link.rest, joint_turn);
        }
    }

    /// Write one frame - every capture joint's local turn, and the root's local place - into `qpos`.
    pub fn write(self: Copier, turns: []const Quat, root_place: Vec, qpos: []f32) void {
        const place: Vec = rotate(y_up_to_z_up, root_place);
        qpos[self.root_adr] = place[0];
        qpos[self.root_adr + 1] = place[1];
        qpos[self.root_adr + 2] = place[2];
        const whole: Quat = qmul(y_up_to_z_up, turns[self.root_joint]);
        self.store(qpos, self.root_adr + 3, if (self.root_absolute) whole else qmul(conjugate(self.root_rest), whole));
        for (self.links) |link| {
            var pose: Quat = qidentity();
            for (link.chain[0..link.chain_len]) |c| {
                pose = qmul(pose, turns[c]);
            }
            self.store(qpos, link.adr, jointFromLocal(link.rest, pose));
        }
    }
};

// -------- R8a: the training task's inputs, for Geno --------

/// Where Geno's model lives as a file, so the task and the pages load it instead of re-measuring the body
/// (sampling its volume takes seconds): the symmetric model (`writeSymmetricModel`). A test holds it equal to a
/// fresh one, and rewrites it when the model has changed - so a new model is always a diff someone sees, never a
/// silent drift.
pub const model_fixture_path: []const u8 = "src/tests/fixtures/robot/geno.xml";

/// A whole capture as the task's clip: every frame copied onto the robot (`Copier`), in the engine's own
/// position layout - the same `dance.Clip` the IK baker makes, so the task takes it as it is.
///
/// Each frame's residual is how far the farthest body sits from the RECORDED capture, and which body that
/// is. On a copy that is never a fitting error - rotations are exact, and so are positions for rigid bones
/// (R7) - it is the capture's own stretch, the thighs and upper arms changing length by up to 3 mm where a
/// rigid robot cannot follow, and the symmetric model's bones, each pair evened (`symmetrizeRecords`): 7.3 mm
/// at most, at a hand. The caller owns the clip.
pub fn copyClip(
    gpa: Allocator,
    imported: *const robot_mjcf.Imported,
    rest: Posed,
    capture: codecs.bvh.Data,
) !dance.Clip {
    var copier: Copier = try .init(gpa, imported, rest, capture);
    defer copier.deinit(gpa);
    const nq: usize = imported.model.reference_joint_positions.len;
    const frames: usize = capture.frame_count;
    const targets: []f32 = try gpa.alloc(f32, frames * nq);
    errdefer gpa.free(targets);
    const residual: []f32 = try gpa.alloc(f32, frames);
    errdefer gpa.free(residual);
    const residual_body: []u32 = try gpa.alloc(u32, frames);
    errdefer gpa.free(residual_body);

    var data: rbt.Data = try .init(gpa, &imported.model);
    defer data.deinit();
    @memcpy(data.joint_positions, imported.model.reference_joint_positions);
    @memset(data.joint_velocities, 0);
    const count: usize = capture.joints.len;
    const places: []Vec = try gpa.alloc(Vec, count);
    defer gpa.free(places);
    const turns: []Quat = try gpa.alloc(Quat, count);
    defer gpa.free(turns);
    const recorded: []Vec = try gpa.alloc(Vec, count);
    defer gpa.free(recorded);
    const world_turns: []Quat = try gpa.alloc(Quat, count);
    defer gpa.free(world_turns);

    for (0..frames) |f| {
        captureFrame(capture, f, places, turns);
        // The capture as recorded, for the residual.
        for (capture.joints, 0..) |joint, j| {
            if (joint.parent >= 0) {
                const up: usize = @intCast(joint.parent);
                recorded[j] = recorded[up] + rotate(world_turns[up], places[j]);
                world_turns[j] = qmul(world_turns[up], turns[j]);
            } else {
                recorded[j] = places[j];
                world_turns[j] = turns[j];
            }
        }
        // The copy, into this frame's slot of the clip.
        const pose: []f32 = targets[f * nq ..][0..nq];
        @memcpy(pose, data.joint_positions);
        copier.write(turns, places[copier.root_joint], pose);
        @memcpy(data.joint_positions, pose);
        data.stage = .stale;
        rbt.kinematics(&imported.model, &data);
        // Where the robot's bodies stand, against the recording.
        var worst: f32 = 0.0;
        var worst_body: u32 = 0;
        for (body_names) |name| {
            const b: u32 = imported.bodyIndex(name) orelse return error.BodyMissingFromModel;
            const j: usize = for (capture.joints, 0..) |candidate, c| {
                if (eql(u8, candidate.name, name)) {
                    break c;
                }
            } else return error.CaptureMissesBody;
            const off: f32 = length3(data.body_positions[b] - rotate(y_up_to_z_up, recorded[j]));
            if (off > worst) {
                worst = off;
                worst_body = b;
            }
        }
        residual[f] = worst;
        residual_body[f] = worst_body;
    }
    return .{
        .gpa = gpa,
        .frame_count = frames,
        .frame_time = capture.frame_time,
        .nq = nq,
        .targets = targets,
        .residual = residual,
        .residual_body = residual_body,
    };
}

/// A TAKE OF THE KINEMATIC FLOW's FROM THE RAGDOLL's POSES - the copy turned around (`Copier.read`): `qpos_frames`,
/// positions of the model one after another (`frame_seconds` apart), each read back into the capture's joints, then
/// laid joint by joint, by name, on `take_skeleton` - a take's skeleton, the flow's own (`character_flow.readTake` of
/// Geno's bind pose: the fingers left out). Each joint's local turn is its capture joint's; its local place is its
/// bind offset, the root's its read-back place. A joint no body carries keeps its turn in `bind_capture`'s first frame,
/// the bind pose. Each joint's turns are kept continuous in sign from frame to frame, as `readTake` keeps them.
///
/// What a simulated body is to the flow: a perturbed state - a body thrown to the floor - made a take, then prepared
/// as the takes are (`character_flow.prepareTake`) and read as the flow's frame. The take's slices and its skeleton's
/// from `gpa` (`character_flow.Take.deinit`); the scratch freed before the return.
pub fn takeOfRagdollPoses(
    gpa: Allocator,
    copier: Copier,
    bind_capture: codecs.bvh.Data,
    take_skeleton: character_flow.Skeleton,
    qpos_frames: []const f32,
    coordinate_count: usize,
    frame_seconds: f32,
) !character_flow.Take {
    assertf(qpos_frames.len % coordinate_count == 0, @src(), "{d} positions in frames of {d}", .{
        qpos_frames.len,
        coordinate_count,
    });
    const frame_count: usize = qpos_frames.len / coordinate_count;
    const joint_count: usize = take_skeleton.jointCount();
    // Which capture joint each of the take's joints is.
    const capture_joints: []usize = try gpa.alloc(usize, joint_count);
    defer gpa.free(capture_joints);
    for (take_skeleton.names, capture_joints) |name, *capture_joint| {
        capture_joint.* = for (bind_capture.joints, 0..) |joint, index| {
            if (eql(u8, joint.name, name)) {
                break index;
            }
        } else return error.TakeJointNotInCapture;
    }
    // The bind pose's turns, what a joint no body carries keeps.
    const capture_count: usize = bind_capture.joints.len;
    const bind_places: []Vec = try gpa.alloc(Vec, capture_count);
    defer gpa.free(bind_places);
    const bind_turns: []Quat = try gpa.alloc(Quat, capture_count);
    defer gpa.free(bind_turns);
    captureFrame(bind_capture, 0, bind_places, bind_turns);
    const turns: []Quat = try gpa.alloc(Quat, capture_count);
    defer gpa.free(turns);
    var skeleton: character_flow.Skeleton = try character_flow.copySkeleton(gpa, take_skeleton);
    errdefer skeleton.deinit(gpa);
    const local_positions: []Vec = try gpa.alloc(Vec, frame_count * joint_count);
    errdefer gpa.free(local_positions);
    const local_rotations: []Quat = try gpa.alloc(Quat, frame_count * joint_count);
    errdefer gpa.free(local_rotations);
    for (0..frame_count) |frame| {
        @memcpy(turns, bind_turns);
        var root_place: Vec = undefined;
        const qpos: []const f32 = qpos_frames[frame * coordinate_count ..][0..coordinate_count];
        copier.read(qpos, turns, &root_place);
        const first: usize = frame * joint_count;
        for (capture_joints, take_skeleton.offsets, 0..) |capture_joint, offset, joint| {
            const is_root: bool = take_skeleton.parents[joint] < 0;
            local_positions[first + joint] = if (is_root) root_place else offset;
            var turn: Quat = turns[capture_joint];
            // Continuous in sign: the turn nearer the frame before's.
            if (frame > 0 and dot4(turn, local_rotations[first - joint_count + joint]) < 0) {
                turn = -turn;
            }
            local_rotations[first + joint] = turn;
        }
    }
    const take: character_flow.Take = .{
        .skeleton = skeleton,
        .frame_count = frame_count,
        .frame_seconds = frame_seconds,
        .local_positions = local_positions,
        .local_rotations = local_rotations,
    };
    return take;
}

/// THE FLOW's FRAME OF A RAGDOLL's PRESENT POSE - a perturbed state as the kinematic flow begins from it. The flow's
/// frame of a pose is more than the pose: its simulation bone is smoothed over a window of frames, its velocities are
/// differences between frames, and its contacts are voted over frames (`character_flow.prepareTake`). So a body's
/// state is its recent past: `qpos_frames`, the model's positions over the last stretch - `frame_seconds` apart, the
/// takes' own frame time, at least the simulation bone's direction window of them, the last the present - made a take
/// (`takeOfRagdollPoses`), prepared as the takes are with `preparation`, its last frame written as a pose vector
/// (`character_flow.writePoseVector`) and normalised by the flow's own pose statistics into `out_normalised_pose`:
/// what the autoencoder encodes into the flow's start (`PoseAutoencoder.encodePoses`,
/// `LatentStatistics.normaliseLatents`). At the window's last frame the smoothing filters fit their one-sided edge:
/// what a body moving now has, the frames after it not yet made. Scratch from `gpa`, freed before the return.
pub fn flowPoseOfRagdoll(
    gpa: Allocator,
    copier: Copier,
    bind_capture: codecs.bvh.Data,
    take_skeleton: character_flow.Skeleton,
    qpos_frames: []const f32,
    coordinate_count: usize,
    frame_seconds: f32,
    preparation: character_flow.Preparation,
    statistics: character_flow.PoseStatistics,
    out_normalised_pose: []f32,
) !void {
    var take: character_flow.Take =
        try takeOfRagdollPoses(gpa, copier, bind_capture, take_skeleton, qpos_frames, coordinate_count, frame_seconds);
    defer take.deinit(gpa);
    var prepared: character_flow.PreparedTake = try character_flow.prepareTake(gpa, take, preparation);
    defer prepared.deinit(gpa);
    const pose: []f32 = try gpa.alloc(f32, statistics.layout.width());
    defer gpa.free(pose);
    character_flow.writePoseVector(prepared, prepared.frame_count - 1, pose);
    statistics.normalise(pose, out_normalised_pose);
}

/// HOW A LIMP FALL IS MADE (`limpFall`). The shove: the root's speed across the floor added to the clip's own, drawn
/// between `least_shove` and `most_shove` metres a second in a direction drawn all round; and a tumble, the root's
/// turning speed about each of its own axes drawn with a spread of `tumble_spread` radians a second. Then the body is
/// left limp for `seconds`, and its last `window_frames` frames are kept - at least the flow's direction window (61)
/// at the takes' frame time, the window a body's frame is prepared over (`flowPoseOfRagdoll`).
pub const LimpFall = struct {
    least_shove: f32 = 0.5,
    most_shove: f32 = 3.0,
    tumble_spread: f32 = 1.5,
    seconds: f32 = 4,
    window_frames: usize = 90,
    /// Where given, the fall KEPT IN THE JOINTS' RANGES: after every step each hinge put back inside its range and each
    /// ball inside its rotation box, the joint so moved stopped there (`keepInRanges`), so the body settles as it can
    /// lie. Left free, a limp Geno's balls turn as they please: a fall twisted 20 to 23 of them out of their boxes, up
    /// to 3.5 rad - a pose no body holds (Dec 20). Null: the joints' own ranges and damping alone.
    boxes: ?[]const ?rbt.RotationBox = null,
};

/// EVERY JOINT KEPT IN ITS RANGE, AND STOPPED THERE (`LimpFall.boxes`): each hinge or slide outside its range put back
/// on it, each ball outside its box turned back into it (`rbt.ballTargetInBox`, as `rbt.clampBalls`), and every joint
/// so moved given no velocity - an inelastic stop. Positions clamped alone left a held joint's outward speed in place,
/// to push on through the steps after and grow under gravity, and a fall to end still moving (Dec 21's review).
fn keepInRanges(
    model: *const rbt.Model,
    data: *rbt.Data,
    boxes: []const ?rbt.RotationBox,
) void {
    for (0..model.joint_count) |joint| {
        const coordinate: usize = model.joint_first_coordinate[joint];
        const dof: usize = model.joint_first_dof[joint];
        switch (model.joint_type[joint]) {
            .hinge, .slide => {
                const range: [2]f32 = model.joint_range[joint] orelse continue;
                const value: f32 = data.joint_positions[coordinate];
                const kept: f32 = clamp(value, range[0], range[1]);
                const moved: bool = kept != value;
                if (moved) {
                    data.joint_positions[coordinate] = kept;
                    data.joint_velocities[dof] = 0;
                }
            },
            .ball => {
                const box: rbt.RotationBox = boxes[joint] orelse continue;
                const rotation: Quat = rbt.readJointCoordinates(model, joint, data.joint_positions).ballOrientation();
                const kept: Quat = rbt.ballTargetInBox(rotation, box);
                const moved: bool = @reduce(.Or, kept != rotation);
                if (moved) {
                    data.joint_positions[coordinate..][0..4].* = kept;
                    @memset(data.joint_velocities[dof..][0..3], 0);
                }
            },
            else => {},
        }
    }
}

/// A LIMP FALL - a lying pose no actor made, the kind a perturbed body ends in. Geno is set at frame `frame` of `clip`
/// with the clip's own velocity there (`robot_track.resetToFrame`), shoved and tumbled by `random` (`LimpFall`), then
/// left with no force of his own - no servo, his joints' ranges and damping alone - on robot.zig's floor, the contacts
/// the device makes (`rbt.pushFloorContacts`) at Geno's floor friction, stepped exactly as a fleet steps a character
/// with its torques zero (`robot_track.Fleet.driveOnce`). His positions are kept every `frame_seconds` (a whole
/// number of the model's steps), the last `fall.window_frames` of them written into `out_window`, oldest first:
/// a body's recent past, what it hands the flow (`flowPoseOfRagdoll`). Limp, a standing body folds where it stands;
/// the shove and the tumble decide which way, so that the falls lie in many poses. `data` is the caller's, left at
/// the fall's end.
pub fn limpFall(
    model: *const rbt.Model,
    data: *rbt.Data,
    clip: *const dance.Clip,
    frame: usize,
    fall: LimpFall,
    random: Random,
    frame_seconds: f32,
    out_window: []f32,
) !void {
    const coordinate_count: usize = model.coordinate_count;
    const timestep: f32 = model.opt.timestep;
    const steps_per_frame: usize = @round(frame_seconds / timestep);
    const total_frames: usize = @round(fall.seconds / frame_seconds);
    const window_frames: usize = fall.window_frames;
    const frames_fit: bool = steps_per_frame >= 1 and total_frames >= window_frames and window_frames >= 1;
    assertf(frames_fit, @src(), "{d} s of frames {d} s apart, {d} steps each, for a window of {d}", .{
        fall.seconds,
        frame_seconds,
        steps_per_frame,
        window_frames,
    });
    assertf(out_window.len == window_frames * coordinate_count, @src(), "{d} numbers for {d} frames of {d}", .{
        out_window.len,
        window_frames,
        coordinate_count,
    });
    robot_track.resetToFrame(model, data, clip, frame);
    // The shove across the floor, the free joint's first two velocities in the world's frame; the tumble about the
    // root's own axes, its last three.
    const shove_speed: f32 = fall.least_shove + (fall.most_shove - fall.least_shove) * random.float(f32);
    const shove_heading: f32 = 2 * pi * random.float(f32);
    data.joint_velocities[0] += shove_speed * @cos(shove_heading);
    data.joint_velocities[1] += shove_speed * @sin(shove_heading);
    for (data.joint_velocities[3..6]) |*turning| {
        turning.* += fall.tumble_spread * random.floatNorm(f32);
    }
    data.stage = .stale;
    const ground: rbt.Floor = .{ .friction = floor_friction };
    const first_kept: usize = total_frames - window_frames;
    for (0..total_frames) |fall_frame| {
        for (0..steps_per_frame) |_| {
            if (!data.stage.atLeast(.velocity)) {
                rbt.forward(model, data);
            }
            data.clearContacts();
            try rbt.pushFloorContacts(model, data, ground);
            @memset(data.applied_joint_forces, 0);
            rbt.step(model, data);
            if (fall.boxes) |boxes| {
                keepInRanges(model, data, boxes);
            }
            rbt.kinematics(model, data);
            rbt.comPos(model, data);
            rbt.crb(model, data);
            rbt.comVel(model, data);
        }
        if (fall_frame < first_kept) {
            continue;
        }
        const kept: usize = fall_frame - first_kept;
        @memcpy(out_window[kept * coordinate_count ..][0..coordinate_count], data.joint_positions);
    }
}

// -------- Mirrored captures --------
//
// A capture mirrored left for right is a second motion of the same body: what the performer would have done turned
// the other way. It is made where the motion is still the capture's - before the copy - so that it is a capture like
// any other, and the copy, the cut and the grounding take it as they take every clip (`copyMirroredClip`).
//
// THE REFLECTION. Across a vertical plane - the capture's x = 0, its y being up: a place (x, y, z) goes to (-x, y, z),
// and a turn R to M R M, with M that reflection. On a quaternion (x, y, z, w) that is (x, -y, -z, w): the turn's axis
// reflected as an axis is - its two components in the plane of reflection change sign - and its angle kept. Any
// vertical plane gives the same motion up to a turn about the vertical, which the tracking's features do not see.
//
// THE PARTNERS. Each joint takes its partner's motion - the `Left...` joint the `Right...` joint's, and the other way;
// a joint on the midline its own. Mirrored, joint j's world turn is its partner p's reflected, W'j = M Wp M, and its
// world place its partner's reflected, P'j = M Pp.
//
// THE CORRECTIONS. A body whose two sides were mirror images would need nothing more. A captured skeleton is not one:
// Geno's left forearm is 4% longer than its right, and its hands lie up to 4.9 degrees off each other's mirror
// image. With W'j = M Wp M alone, a bone b of j - in j's own frame - would point along M Wp M b, where its partner's
// points, once mirrored, along M Wp bp: apart by the angle between b and M bp. So each joint takes one fixed turn Cj
// in its own frame, the shortest arc that takes its rest bone onto its partner's rest bone mirrored, Cj b = M bp (as
// directions):
//
//     W'j = M Wp M Cj       then      W'j b = M Wp M (M bp) = M Wp bp
//
// and the mirrored bone points exactly where its partner's pointed, mirrored. Its LENGTH stays its own: a mirrored
// left forearm is still the left forearm, 4% longer.
//
// IN LOCAL TERMS. Every joint's turn and place are read and written relative to its parent (`captureFrame`), and the
// world's reflection telescopes down the chain into one rule per joint, with p its partner and c the correction of
// its parent's (none at the root):
//
//     L'j = Cparent^-1  (M Lp M)  Cj          l'j = Cparent^-1  (M lp)
//
// - a check: W'j = W'parent L'j = (M Wpp M Cparent) Cparent^-1 (M Lp M) Cj = M Wpp Lp M Cj = M Wp M Cj, the parent's
// partner pp being the partner's parent. The places carry the partner's lengths - a mirrored capture is the mirror
// image of the whole recording, the performer's proportions with it - and the copy, rigid, takes only the turns.
//
// TWICE IS THE ORIGINAL. The correction of a joint and its partner's are each other's mirror image inverted,
// Cj = M Cp^-1 M (each the shortest arc between the same two directions, seen from the other side), so mirroring a
// mirrored capture gives back the original's turns and places exactly - up to the rounding of its numbers.

/// Which side of the body a joint's name puts it on: its first word, `Left` or `Right`, or neither - the midline.
const BodySide = enum {
    left,
    right,
    midline,

    fn of(name: []const u8) BodySide {
        if (startsWith(u8, name, "Left")) {
            return .left;
        }
        if (startsWith(u8, name, "Right")) {
            return .right;
        }
        return .midline;
    }
};

/// Whether `candidate` is `name`'s partner across the body: `Left` and `Right` swapped at the name's start, the rest
/// the same; a name on the midline is its own partner.
fn isPartnerName(name: []const u8, candidate: []const u8) bool {
    const swaps = [2][2][]const u8{ .{ "Left", "Right" }, .{ "Right", "Left" } };
    for (swaps) |swap| {
        if (startsWith(u8, name, swap[0])) {
            const rest_of_name: []const u8 = name[swap[0].len..];
            const swapped: bool = startsWith(u8, candidate, swap[1]);
            return swapped and eql(u8, candidate[swap[1].len..], rest_of_name);
        }
    }
    return eql(u8, name, candidate);
}

/// A place reflected across the capture's x = 0.
fn reflectedPlace(place: Vec) Vec {
    return vec(-place[0], place[1], place[2]);
}

/// A turn reflected across the capture's x = 0, M R M: on its quaternion (x, y, z, w), (x, -y, -z, w).
fn reflectedTurn(turn: Quat) Quat {
    return .{ turn[0], -turn[1], -turn[2], turn[3] };
}

/// A BODY's REST BONE, in its own frame - the direction it points at rest, which the mirror's correction lines up with
/// its partner's (`CaptureMirror`): toward its child body on the midline if it has one (the hips toward the spine, the
/// chest toward the neck), else toward its only child body; and a body with none - a hand, the head, a toe - along its
/// capsule, away from its joint. A body's frame is its capture joint's own (the model is built from the capture's
/// skeleton: a child body sits at its joint's offset, in metres), so the bone is the capture joint's too. Null for a
/// capture joint that is no body, or a body with neither one child nor a capsule.
fn restBone(imported: *const robot_mjcf.Imported, name: []const u8) ?Vec {
    const body: u32 = imported.bodyIndex(name) orelse return null;
    const model: *const rbt.Model = &imported.model;
    var only_child: ?u32 = null;
    var child_count: u32 = 0;
    for (model.body_parent, 0..) |parent, child_index| {
        const child: u32 = @intCast(child_index);
        const is_child: bool = parent == body and child != body;
        if (!is_child) {
            continue;
        }
        if (BodySide.of(imported.names[child]) == .midline) {
            return model.body_rest_position[child];
        }
        child_count += 1;
        only_child = child;
    }
    if (child_count == 1) {
        return model.body_rest_position[only_child.?];
    }
    if (child_count > 1) {
        return null;
    }
    for (model.geom_body, model.geom_shape, 0..) |owner, shape, geom| {
        const is_capsule: bool = owner == body and shape == .capsule;
        if (!is_capsule) {
            continue;
        }
        // zimr's capsules lie along their own y.
        const axis: Vec = rotate(model.geom_local_rotation[geom], vec(0, 1, 0));
        const away_from_joint: bool = dot3(axis, model.geom_local_position[geom]) >= 0;
        return if (away_from_joint) axis else -axis;
    }
    return null;
}

/// How a joint's rotation channels compose its turn, so a mirrored turn can be written back into them: Z, Y, X - the
/// turn qz qy qx, zimrmath's XYZ order - or Y, X, Z - the turn qy qx qz, its ZXY order; or no rotation channel at all.
const TurnChannels = enum {
    none,
    zyx,
    yxz,

    fn of(channels: []const codecs.bvh.Channel) ?TurnChannels {
        var order: [3]codecs.bvh.Channel = undefined;
        var count: usize = 0;
        for (channels) |channel| {
            const is_rotation: bool = channel == .x_rotation or channel == .y_rotation or channel == .z_rotation;
            if (!is_rotation) {
                continue;
            }
            if (count == order.len) {
                return null;
            }
            order[count] = channel;
            count += 1;
        }
        if (count == 0) {
            return .none;
        }
        if (count != order.len) {
            return null;
        }
        const zyx = [3]codecs.bvh.Channel{ .z_rotation, .y_rotation, .x_rotation };
        const yxz = [3]codecs.bvh.Channel{ .y_rotation, .x_rotation, .z_rotation };
        if (eql(codecs.bvh.Channel, &order, &zyx)) {
            return .zyx;
        }
        if (eql(codecs.bvh.Channel, &order, &yxz)) {
            return .yxz;
        }
        return null;
    }

    /// A turn's angles about x, y and z (radians, lanes 0, 1, 2), in this order's composition.
    fn angles(order: TurnChannels, turn: Quat) Vec {
        return switch (order) {
            .none => vec(0, 0, 0),
            .zyx => quatToEulerXYZ(turn),
            .yxz => quatToEulerZXY(turn),
        };
    }
};

/// A CAPTURE MIRRORED, left for right (the section's head says how): every joint's partner, and the fixed turn its
/// mirrored turn takes in its own frame (`restBone`; the identity for a joint with no bone - the capture's helper
/// joints and end sites, which no body carries). Built once per skeleton; `mirrorFrame` mirrors one frame,
/// `mirrorCapture` a whole capture.
pub const CaptureMirror = struct {
    /// For every capture joint, its partner's index.
    partners: []u16,
    /// For every capture joint, its correction, Cj.
    corrections: []Quat,

    /// The mirror of `capture`'s skeleton, its corrections from the model built from it. Refused: a joint with no
    /// partner, a hierarchy or channels that do not mirror themselves (a joint's parent's partner must be its
    /// partner's parent, and partners must have the same channels), rotation channels in an order other than Z, Y, X
    /// or Y, X, Z, and a body whose partner has no bone.
    pub fn init(
        gpa: Allocator,
        capture: codecs.bvh.Data,
        imported: *const robot_mjcf.Imported,
    ) !CaptureMirror {
        const joint_count: usize = capture.joints.len;
        const partners: []u16 = try gpa.alloc(u16, joint_count);
        errdefer gpa.free(partners);
        const corrections: []Quat = try gpa.alloc(Quat, joint_count);
        errdefer gpa.free(corrections);
        for (capture.joints, partners) |joint, *partner| {
            const partner_index: usize = for (capture.joints, 0..) |candidate, index| {
                if (isPartnerName(joint.name, candidate.name)) {
                    break index;
                }
            } else return error.MirrorPartnerMissing;
            partner.* = @intCast(partner_index);
        }
        for (capture.joints, partners) |joint, partner| {
            const partner_joint: codecs.bvh.Joint = capture.joints[partner];
            const parents_partner: i32 = if (joint.parent < 0) -1 else partners[@intCast(joint.parent)];
            if (partner_joint.parent != parents_partner) {
                return error.MirrorHierarchyAsymmetric;
            }
            if (!eql(codecs.bvh.Channel, joint.channels, partner_joint.channels)) {
                return error.MirrorChannelsDiffer;
            }
            _ = TurnChannels.of(joint.channels) orelse return error.MirrorRotationOrder;
        }
        for (capture.joints, partners, corrections) |joint, partner, *correction| {
            correction.* = qidentity();
            const bone: Vec = restBone(imported, joint.name) orelse continue;
            const partner_name: []const u8 = capture.joints[partner].name;
            const partner_bone: Vec = restBone(imported, partner_name) orelse return error.MirrorPartnerWithoutBone;
            correction.* = quatFromTo(bone, reflectedPlace(partner_bone));
        }
        return .{ .partners = partners, .corrections = corrections };
    }

    pub fn deinit(self: *CaptureMirror, gpa: Allocator) void {
        gpa.free(self.partners);
        gpa.free(self.corrections);
        self.* = undefined;
    }

    /// ONE FRAME MIRRORED: every joint's local place and turn, as `captureFrame` reads them, into the mirrored
    /// frame's - L'j = Cparent^-1 (M Lp M) Cj and l'j = Cparent^-1 (M lp), the root's parent correction none.
    pub fn mirrorFrame(
        self: CaptureMirror,
        capture: codecs.bvh.Data,
        places: []const Vec,
        turns: []const Quat,
        mirrored_places: []Vec,
        mirrored_turns: []Quat,
    ) void {
        for (capture.joints, self.partners, self.corrections, 0..) |joint, partner, correction, j| {
            const parent_correction: Quat =
                if (joint.parent < 0) qidentity() else self.corrections[@intCast(joint.parent)];
            const undo_parent_correction: Quat = conjugate(parent_correction);
            const partner_turn_reflected: Quat = reflectedTurn(turns[partner]);
            mirrored_places[j] = rotate(undo_parent_correction, reflectedPlace(places[partner]));
            mirrored_turns[j] = qmul(qmul(undo_parent_correction, partner_turn_reflected), correction);
        }
    }
};

/// A WHOLE CAPTURE MIRRORED (`CaptureMirror`): the same skeleton, its frames mirrored one by one and written back into
/// their channels - places in centimetres, turns as angles in each joint's own channel order. A joint with no
/// position channels keeps its offset, so its bone keeps its own length; the direction is the mirror's either way.
/// The caller owns the result; free it with `deinit`, as a parsed capture.
pub fn mirrorCapture(
    gpa: Allocator,
    capture: codecs.bvh.Data,
    mirror: CaptureMirror,
) !codecs.bvh.Data {
    const arena: *ArenaAllocator = try gpa.create(ArenaAllocator);
    errdefer gpa.destroy(arena);
    arena.* = ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const arena_allocator: Allocator = arena.allocator();
    const joints: []codecs.bvh.Joint = try arena_allocator.alloc(codecs.bvh.Joint, capture.joints.len);
    for (joints, capture.joints) |*joint, original| {
        joint.* = original;
        joint.name = try arena_allocator.dupe(u8, original.name);
        joint.channels = try arena_allocator.dupe(codecs.bvh.Channel, original.channels);
    }
    const motion: []f32 = try arena_allocator.alloc(f32, capture.motion.len);
    const joint_count: usize = capture.joints.len;
    const places: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(places);
    const turns: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(turns);
    const mirrored_places: []Vec = try gpa.alloc(Vec, joint_count);
    defer gpa.free(mirrored_places);
    const mirrored_turns: []Quat = try gpa.alloc(Quat, joint_count);
    defer gpa.free(mirrored_turns);
    for (0..capture.frame_count) |frame| {
        captureFrame(capture, frame, places, turns);
        mirror.mirrorFrame(capture, places, turns, mirrored_places, mirrored_turns);
        const row: []f32 = motion[frame * capture.channel_count ..][0..capture.channel_count];
        var taken: usize = 0;
        for (capture.joints, mirrored_places, mirrored_turns) |joint, place, turn| {
            // Every joint's order was checked when the mirror was built.
            const order: TurnChannels = TurnChannels.of(joint.channels).?;
            const angles: Vec = order.angles(turn);
            for (joint.channels) |channel| {
                row[taken] = switch (channel) {
                    .x_position => place[0] / cm,
                    .y_position => place[1] / cm,
                    .z_position => place[2] / cm,
                    .x_rotation => degFromRad(angles[0]),
                    .y_rotation => degFromRad(angles[1]),
                    .z_rotation => degFromRad(angles[2]),
                };
                taken += 1;
            }
        }
    }
    return .{
        .arena = arena,
        .joints = joints,
        .frame_count = capture.frame_count,
        .channel_count = capture.channel_count,
        .frame_time = capture.frame_time,
        .motion = motion,
    };
}

/// A CAPTURE's MIRROR IMAGE AS A CLIP ON THE ROBOT: mirrored where it is still the capture's (`CaptureMirror`,
/// `mirrorCapture`), then copied as every capture is (`copyClip`) - so the cut and the grounding that follow take it as
/// they take the original's clip, and it is one more clip to the task.
///
/// What it is on the robot: every body turned as its partner was in the original's clip, reflected, then by the
/// body's correction - and on the symmetric model (`writeSymmetricModel`), where each body is its partner's mirror
/// image, every body and every sole where its partner's was, reflected: the original's mirror image, to the rounding.
/// The grounding then rests each frame on its own lowest point, as it rests the original's. The caller owns the clip.
pub fn copyMirroredClip(
    gpa: Allocator,
    imported: *const robot_mjcf.Imported,
    rest: Posed,
    capture: codecs.bvh.Data,
) !dance.Clip {
    var mirror: CaptureMirror = try .init(gpa, capture, imported);
    defer mirror.deinit(gpa);
    var mirrored_capture: codecs.bvh.Data = try mirrorCapture(gpa, capture, mirror);
    defer mirrored_capture.deinit();
    return copyClip(gpa, imported, rest, mirrored_capture);
}

// -------- Geno made symmetric --------
//
// Mirrored on the robot, a body j turns as its partner p did, reflected and corrected: W'j = M Wp M Cj (the mirror's
// rule, above). Its own geometry rides along: a point v of j lands at M Wp (M Cj v), where the partner's point
// u = M Cj v stood, reflected. So the mirrored clip is the original's mirror image on the robot - every sole where
// its partner's sole was - exactly when each body's geometry, read in its own frame, is its partner's read through
// the mirror: v = Cj^-1 M u for every point, Cj^-1 (M G M) for every turn of a shape, Cj^-1 (M I M) Cj for the
// inertia. A captured body is not so - Geno's left foot's box sits 2.0 cm nearer the heel than the right's, mirrored.
//
// SYMMETRIC, BY THE MEAN OF THE TWO. Each pair is made the mean of the two, each read in the other's frame through
// the mirror: a point v of j and its partner's u become (v + Cj^-1 M u) / 2 in j, and its mirror image M Cj of that
// in p; a shape's turn the halfway turn; an inertia, a mass and a shape's sizes the mean; a joint's limit the larger.
// A body's place in its parent's frame is a point of its PARENT, so the parent's correction carries it. A body on the
// midline is its own partner, and is made its own mirror image the same way. Each side moves half the gap, and the
// whole body keeps its mass.
//
// WHAT IS KEPT. The turns of the bodies' rest frames: they are the capture's joints' (a body's frame is its capture
// joint's), which the copy reads. And the bones' directions: a correction takes a body's rest bone onto its
// partner's mirrored, so the two bones are parallel once read through the mirror, and their mean only evens their
// lengths - the mirror read from the symmetric model is the measured model's.

/// Where a point of body j's PARTNER stands in j's own frame, read through the mirror: u to Cj^-1 M u, with
/// `correction` j's Cj.
fn partnerPointSeenFrom(correction: Quat, partner_point: Vec) Vec {
    return rotate(conjugate(correction), reflectedPlace(partner_point));
}

/// The way back: j's point v, where its partner holds it - M Cj v.
fn ownPointForPartner(correction: Quat, own_point: Vec) Vec {
    return reflectedPlace(rotate(correction, own_point));
}

/// A turn of the partner's - a shape's, in the partner's frame - read in j's frame: Cj^-1 (M G M).
fn partnerTurnSeenFrom(correction: Quat, partner_turn: Quat) Quat {
    return qmul(conjugate(correction), reflectedTurn(partner_turn));
}

/// The way back: j's turn G, as its partner holds it - M (Cj G) M.
fn ownTurnForPartner(correction: Quat, own_turn: Quat) Quat {
    return reflectedTurn(qmul(correction, own_turn));
}

/// An inertia tensor turned: R I R^T, with R the turn's matrix - its columns the turned axes.
fn turnedInertia(inertia: [3][3]f32, turn: Quat) [3][3]f32 {
    const units = [3]Vec{ vec(1, 0, 0), vec(0, 1, 0), vec(0, 0, 1) };
    var axes: [3][3]f32 = undefined;
    for (units, &axes) |unit, *axis| {
        const turned_unit: Vec = rotate(turn, unit);
        axis.* = .{ turned_unit[0], turned_unit[1], turned_unit[2] };
    }
    var turned: [3][3]f32 = undefined;
    for (0..3) |row| {
        for (0..3) |column| {
            var sum: f32 = 0;
            for (0..3) |k| {
                for (0..3) |l| {
                    sum += axes[k][row] * inertia[k][l] * axes[l][column];
                }
            }
            turned[row][column] = sum;
        }
    }
    return turned;
}

/// An inertia tensor across the midline: M I M - its x row and its x column change sign, and their corner twice.
fn reflectedInertia(inertia: [3][3]f32) [3][3]f32 {
    const signs = [3]f32{ -1, 1, 1 };
    var reflected: [3][3]f32 = undefined;
    for (0..3) |row| {
        for (0..3) |column| {
            reflected[row][column] = signs[row] * signs[column] * inertia[row][column];
        }
    }
    return reflected;
}

/// The partner's inertia read in j's frame: Cj^-1 (M I M) Cj.
fn partnerInertiaSeenFrom(correction: Quat, partner_inertia: [3][3]f32) [3][3]f32 {
    return turnedInertia(reflectedInertia(partner_inertia), conjugate(correction));
}

/// The way back: j's inertia, as its partner holds it - M (Cj I Cj^-1) M.
fn ownInertiaForPartner(correction: Quat, own_inertia: [3][3]f32) [3][3]f32 {
    return reflectedInertia(turnedInertia(own_inertia, correction));
}

/// The partner's shape read in j's frame: its points and its turn through the mirror, its sizes as they are.
fn partnerShapeSeenFrom(correction: Quat, shape: ShapeRecord) ShapeRecord {
    return switch (shape) {
        .sphere => |sphere| .{ .sphere = .{
            .centre = partnerPointSeenFrom(correction, sphere.centre),
            .radius = sphere.radius,
        } },
        .capsule => |capsule| .{ .capsule = .{
            .from = partnerPointSeenFrom(correction, capsule.from),
            .to = partnerPointSeenFrom(correction, capsule.to),
            .radius = capsule.radius,
        } },
        .box => |box| .{ .box = .{
            .centre = partnerPointSeenFrom(correction, box.centre),
            .facing = partnerTurnSeenFrom(correction, box.facing),
            .half = box.half,
        } },
    };
}

/// The way back: j's shape, as its partner holds it.
fn ownShapeForPartner(correction: Quat, shape: ShapeRecord) ShapeRecord {
    return switch (shape) {
        .sphere => |sphere| .{ .sphere = .{
            .centre = ownPointForPartner(correction, sphere.centre),
            .radius = sphere.radius,
        } },
        .capsule => |capsule| .{ .capsule = .{
            .from = ownPointForPartner(correction, capsule.from),
            .to = ownPointForPartner(correction, capsule.to),
            .radius = capsule.radius,
        } },
        .box => |box| .{ .box = .{
            .centre = ownPointForPartner(correction, box.centre),
            .facing = ownTurnForPartner(correction, box.facing),
            .half = box.half,
        } },
    };
}

fn meanPoint(a: Vec, b: Vec) Vec {
    return (a + b) * splat(0.5);
}

/// The turn halfway between two: their normalised sum, the second taken on the first's side of the sphere so that
/// the two are each other's nearest. Meant for turns a few degrees apart, as a body's and its partner's read through
/// the mirror are.
fn meanTurn(a: Quat, b: Quat) Quat {
    const same_side: bool = dot4(a, b) >= 0;
    const b_near: Quat = if (same_side) b else -b;
    return normalize4(a + b_near);
}

fn meanInertia(a: [3][3]f32, b: [3][3]f32) [3][3]f32 {
    var mean: [3][3]f32 = undefined;
    for (0..3) |row| {
        for (0..3) |column| {
            mean[row][column] = 0.5 * (a[row][column] + b[row][column]);
        }
    }
    return mean;
}

pub const SymmetryError = error{
    SymmetryJointMissing,
    SymmetryPartnerMissing,
    SymmetryParentsNotPartners,
    SymmetryShapesDiffer,
    SymmetryBoxesTurnedApart,
};

/// The mean of a body's shape and its partner's read in its frame (`partnerShapeSeenFrom`). A capsule's ends are
/// paired nearest with nearest, whichever way each fit wrote them. Refused: two shapes of different kinds, and two
/// boxes turned more than 30 degrees apart.
fn meanShape(own: ShapeRecord, seen: ShapeRecord) SymmetryError!ShapeRecord {
    switch (own) {
        .sphere => |sphere| {
            const other: ShapeRecord.Sphere = switch (seen) {
                .sphere => |seen_sphere| seen_sphere,
                else => return error.SymmetryShapesDiffer,
            };
            return .{ .sphere = .{
                .centre = meanPoint(sphere.centre, other.centre),
                .radius = 0.5 * (sphere.radius + other.radius),
            } };
        },
        .capsule => |capsule| {
            const other: ShapeRecord.Capsule = switch (seen) {
                .capsule => |seen_capsule| seen_capsule,
                else => return error.SymmetryShapesDiffer,
            };
            const paired_as_written: f32 = length3(capsule.from - other.from) + length3(capsule.to - other.to);
            const paired_crossed: f32 = length3(capsule.from - other.to) + length3(capsule.to - other.from);
            const other_from: Vec = if (paired_as_written <= paired_crossed) other.from else other.to;
            const other_to: Vec = if (paired_as_written <= paired_crossed) other.to else other.from;
            return .{ .capsule = .{
                .from = meanPoint(capsule.from, other_from),
                .to = meanPoint(capsule.to, other_to),
                .radius = 0.5 * (capsule.radius + other.radius),
            } };
        },
        .box => |box| {
            const other: ShapeRecord.Box = switch (seen) {
                .box => |seen_box| seen_box,
                else => return error.SymmetryShapesDiffer,
            };
            // Two readings of one box lie a few degrees apart. A box's axes may be numbered differently in two fits,
            // and the halfway turn between two such readings would be neither box: past 30 degrees, refused.
            const most_apart_cos_half_angle: f32 = 0.9659258; // cos 15 degrees
            const turns_alike: f32 = @abs(dot4(box.facing, other.facing));
            if (turns_alike < most_apart_cos_half_angle) {
                return error.SymmetryBoxesTurnedApart;
            }
            return .{ .box = .{
                .centre = meanPoint(box.centre, other.centre),
                .facing = meanTurn(box.facing, other.facing),
                .half = meanPoint(box.half, other.half),
            } };
        },
    }
}

/// The joint of `capture` named `name`.
fn captureJointNamed(capture: codecs.bvh.Data, name: []const u8) ?usize {
    for (capture.joints, 0..) |joint, index| {
        if (eql(u8, joint.name, name)) {
            return index;
        }
    }
    return null;
}

/// The record of the body named `name`.
fn recordNamed(records: []const BodyRecord, name: []const u8) ?usize {
    for (records, 0..) |record, index| {
        if (eql(u8, record.name, name)) {
            return index;
        }
    }
    return null;
}

/// GENO MADE SYMMETRIC (the section's head says how): every pair of bodies the mean of the two read through the
/// mirror, every body on the midline its own mirror image - in place. `capture` is any capture on the bodies'
/// skeleton, and `mirror` its mirror (`CaptureMirror`), built from the model these records write.
pub fn symmetrizeRecords(
    records: []BodyRecord,
    capture: codecs.bvh.Data,
    mirror: CaptureMirror,
) SymmetryError!void {
    for (records, 0..) |own, index| {
        const side: BodySide = .of(own.name);
        // A body on the right is made with its partner on the left.
        if (side == .right) {
            continue;
        }
        const joint: usize = captureJointNamed(capture, own.name) orelse return error.SymmetryJointMissing;
        const correction: Quat = mirror.corrections[joint];
        const partner_name: []const u8 = capture.joints[mirror.partners[joint]].name;
        const partner_index: usize = recordNamed(records, partner_name) orelse return error.SymmetryPartnerMissing;
        const partner: BodyRecord = records[partner_index];
        // The place is a point of the parent's frame: the parent's correction carries it across, and the two parents
        // must be partners for the two places to be each other's.
        var parent_correction: Quat = qidentity();
        if (own.parent) |up| {
            const parent_name: []const u8 = records[up].name;
            const parent_joint: usize =
                captureJointNamed(capture, parent_name) orelse return error.SymmetryJointMissing;
            const partner_parent_name: []const u8 = capture.joints[mirror.partners[parent_joint]].name;
            const partner_up: usize = partner.parent orelse return error.SymmetryParentsNotPartners;
            if (!eql(u8, records[partner_up].name, partner_parent_name)) {
                return error.SymmetryParentsNotPartners;
            }
            parent_correction = mirror.corrections[parent_joint];
        }

        var made: BodyRecord = own;
        // The root's place is in the world, where the reflection has no correction to be read through, and it is
        // only where the model stands at rest: kept.
        if (own.parent != null) {
            made.place = meanPoint(own.place, partnerPointSeenFrom(parent_correction, partner.place));
        }
        made.mass = 0.5 * (own.mass + partner.mass);
        made.centre = meanPoint(own.centre, partnerPointSeenFrom(correction, partner.centre));
        made.inertia = meanInertia(own.inertia, partnerInertiaSeenFrom(correction, partner.inertia));
        if (own.range_degrees) |own_range| {
            const partner_range: f32 = partner.range_degrees orelse own_range;
            made.range_degrees = @max(own_range, partner_range);
        }
        if (own.shape) |own_shape| {
            const partner_shape: ShapeRecord = partner.shape orelse return error.SymmetryShapesDiffer;
            made.shape = try meanShape(own_shape, partnerShapeSeenFrom(correction, partner_shape));
        } else if (partner.shape != null) {
            return error.SymmetryShapesDiffer;
        }
        records[index] = made;
        if (side == .midline) {
            continue;
        }

        // The partner: the mirror image of what this body became.
        var partner_made: BodyRecord = partner;
        partner_made.place = ownPointForPartner(parent_correction, made.place);
        partner_made.mass = made.mass;
        partner_made.centre = ownPointForPartner(correction, made.centre);
        partner_made.inertia = ownInertiaForPartner(correction, made.inertia);
        partner_made.range_degrees = made.range_degrees;
        if (made.shape) |made_shape| {
            partner_made.shape = ownShapeForPartner(correction, made_shape);
        }
        records[partner_index] = partner_made;
    }
}

/// GENO's MODEL, SYMMETRIC - the model every run uses (`model_fixture_path`): the measured model's records
/// (`modelRecords`) made symmetric (`symmetrizeRecords`) through the mirror of the measured model itself and of
/// `bind_capture`, any capture on Geno's skeleton. The symmetry keeps the bones' directions, so the mirror read from
/// the symmetric model is this one. The caller owns the text.
pub fn writeSymmetricModel(
    gpa: Allocator,
    rest: Posed,
    mesh: Mesh,
    masses: BodyVolume,
    ranges: []const Range,
    bind_capture: codecs.bvh.Data,
) ![]u8 {
    const records: []BodyRecord = try modelRecords(gpa, rest, mesh, masses, ranges);
    defer gpa.free(records);
    const measured: []u8 = try writeRecords(gpa, records);
    defer gpa.free(measured);
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, measured, null);
    defer document.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{});
    defer imported.deinit();
    var mirror: CaptureMirror = try .init(gpa, bind_capture, &imported);
    defer mirror.deinit(gpa);
    try symmetrizeRecords(records, bind_capture, mirror);
    return writeRecords(gpa, records);
}

const zimrphysics = @import("zimrphysics.zig");

const robot_physics = @import("robot_physics.zig");

/// Geno's TERMINATION: the reference lost by tracking error as before, and by HEIGHT - the bodies' mean height off
/// the reference's (relative, so lying is fine while the reference lies too). The limit is set by what it must
/// tell apart, not by any clip (Sep 26): lying while the reference stands is a ~0.8 m gap; a dancer dropping to
/// recover balance, 0.2-0.3 m. At 0.2 m (first try) it cut those recoveries - the servo's failures crossed it at
/// 0.17-0.19 m mean with the pose itself near perfect (0.01 m, 0.05 rad), and the teacher's dance fell from
/// 3.43 s to 1.24 s. At 0.4 m a crouch survives and staying down fails once the reference is halfway up.
///
/// And NOT by drifting or turning (Sep 26). With the root's world limits in (0.6 m, 1.5 rad) the teacher's dance
/// collapsed to 1.0-1.6 s: at every "loss" its hips were 0.44-0.58 m off ACROSS THE FLOOR and its heading
/// 5-144 degrees off, while its pose, seen from its own root, was 55-120 mm off - it had wandered, not fallen.
/// On flat ground SuperTrack terminates on the head's height only (root limits only for rough terrain, where the
/// reference's place matters). So the rule is "fallen, or lost the pose": the pose limits, the height relative to
/// the reference's, and the TILT against gravity (~47 degrees) - no root position, no heading. The reward keeps
/// its root terms: staying on the reference's path is encouraged, just not fatal.
///
/// CORRECTED ("we want the robot to follow the reference root motion, or else it can never
/// learn to really turn on the spot and go somewhere reliably"). MimicKit's DeepMimic humanoid DOES hold the
/// root to the reference's - `track_root` with `global_obs`: the reward's root term is the GLOBAL position and
/// rotation, its observation places the targets relative to the character, and its termination fails once the
/// root is 1 m from the reference's (it was SuperTrack's FLAT-ground rule that ignores drift - its rough-terrain
/// one adds 1 m / 90 degrees). The teacher's wandering was the teacher's to fix (its cost barely weighs drift), not
/// the task's to forgive. So: 1 m for the root's place, 90 degrees for its rotation (relative to the reference's,
/// so lying is fine while the reference lies) - and the observation now SHOWS the policy where the reference is.
///
/// And the WORST BODY: the pose limits are means over the bodies, which forgive one limb far off -
/// an arm pinned under the body barely moves the mean. MimicKit fails on the worst body instead; here it is 0.8 m,
/// measured: the servo alone never bends a limb over 0.16 m from the reference's shape (it fails whole), the
/// teacher - the best tracker - swings limbs out to 0.69 m WHILE SUCCEEDING, and nothing either of them does is cut
/// from 0.7 m up. 0.8 leaves 11 cm over that largest good swing and still catches a limb that is truly lost.
///
/// And UNEXPECTED CONTACT: a body on the floor that the reference holds higher than 0.3 m - chosen
/// on the geometry, not measured: Geno's knee end stands at ~0.45 m and its hands and hips at 0.7-0.9 m, so each
/// touching down while the reference stands reads well over 0.3; a get-up's hands and knees read 0 (the
/// reference's are down too); and a hand lagging the reference's lift off the floor (~0.5-1 m/s) is tolerated for
/// ~0.3-0.6 s. The feet are exempt (`tracking_task.contact_exempt`). A crouch deeper than a 0.3 m knee is its
/// blind spot - nearly kneeling anyway. If it ever ends good runs, the overnight rehearsal (ON) shows it.
///
/// BOTH EVENT LIMITS ARE OFF FOR NOW (Sep 27, T3 revisit) - the worst body and unexpected contact above are kept as
/// mechanism, not used. Judged silently, they would have ended ALL THREE of the teacher's good rises from the floor
/// within 0.8 s (head reaching 0.77 / 0.90 / 1.12 m): from 509 the worst body (0.83 > 0.8), from 530 the chest down
/// while the reference's is 0.30 m up, from 554 the right arm still pushing the floor while the reference's has
/// lifted 0.6 m. A rise that LAGS the reference - as every learner's first rises will - is ended before it can
/// succeed, so the night could never learn to get up. T3's own bar was "no false failures, or rejected with the
/// numbers recorded": rejected, in this frame-by-frame form. A lag-tolerant form (unexpected only if the reference
/// has not had that body down within the last ~0.5 s) is in the plan for later.
///
/// SUPERTRACK'S RULE, ADOPTED: the HEAD's height more than 25 cm off the reference head's, plus the
/// root held within 1 m / 90 degrees (the paper's drift variant, and the root-motion requirement) - every other
/// limit OFF, our old pose defaults (mean 0.35 m / 1.2 rad) included. Judged side by side the two were equally
/// strict: servo alone on the 10-second dance MTTF 1.53 s (ours 1.61), on the get-up 2.75 s (ours 2.89); the teacher
/// on the dance 1.66 s (ours 1.56). The servo and the teacher fail by FALLING, and the head's height says so as soon
/// as five limits did. So the simpler rule - one clip-agnostic limit plus the root, the one SuperTrack's published
/// results were measured under - wins. (The paper's minimum episode length, 48 frames, is our training grace -
/// a learner's aid, set where the learner's windows are; the judge keeps none.)
pub const task_termination: robot_track.Termination = .{
    .pose_position = 1.0e30,
    .pose_rotation = 1.0e30,
    .root_position = 1.0,
    .root_rotation = 1.57,
    .head_height = 0.25,
};

/// Geno's REWARD: DReCon's terms, GATED by gravity - the body's heights and its tilt against gravity must match
/// the reference's, or the whole reward sinks. Ungated, a body lying on the floor with the right joint angles
/// scored 0.80 while its reference stood (robot_track's "gravity gate" test); the teacher, whose cost had the
/// same blind spot, never rose from the floor until gravity was in it (ON.2.1d). 5 cm of mean height error keeps
/// 78% of the reward, lying 0.8 m low keeps 2%; an 11-degree tilt keeps 67%, lying flat 6%.
pub const task_weights: robot_track.RewardWeights = .{ .height_scale = 0.2, .up_scale = 0.5 };

/// The bodies Geno stands on - never an UNEXPECTED floor contact: a foot is down through every stance while the
/// reference lifts it into each swing, and a character a few frames behind still has it down. Everything else
/// that touches while the reference holds it up is a fall starting: a knee (the thigh's lowest point is its knee
/// end), a hand, the hips. (The shins need no exemption: their lowest point is the ankle end, a few centimetres up
/// even standing, so they can never be "held up" by the reference.)
pub const foot_bodies = [_][]const u8{ "LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase" };

/// Geno's task. What every fleet and trainer that trains or judges Geno must see.
pub const tracking_task: robot_track.Task = .{
    .gains = servo_gains,
    .floor_friction = floor_friction,
    .rest_on_floor = true,
    .weights = task_weights,
    .termination = task_termination,
    .contact_exempt = &foot_bodies,
    // The head, for the head-height term (SuperTrack's failure rule).
    .head_body = "Head",
    // The way he faces at rest: -y in the engine's z-up world (the capture-point reflex leans him the same way).
    .rest_facing = vec(0, -1, 0),
    // The contact term's feet, in imagination: each foot's own body, its origin at the ankle.
    .contact_feet = .{ "LeftFoot", "RightFoot" },
};

/// ONE FAILURE CRITERION (ON.0b, Sep 26) - used by the teacher's fall penalty, every survival loop, the recorder,
/// every test and the page: has a character lost the clean reference at clip frame `f`? The task's own rule -
/// `robot_track.terminated` with `termination` (Geno's `task_termination`: tracking error, and the bodies' height
/// RELATIVE to the reference's, so lying is no failure while the reference lies) - through the very functions
/// training and judging use. It replaced a hips-35-cm rule that the teacher, the tests and the page each applied
/// their own way: with ~100 clips and get-ups hidden in some, a teacher avoiding one kind of failure while the
/// learner is punished for another is exactly where a night would go wrong.
pub const FailureCheck = struct {
    termination: robot_track.Termination = task_termination,
    /// The clean reference, posed at the frame asked about.
    judge: rbt.Data,
    /// Both characters as the task sees them, and the root they are measured from.
    sim_state: robot_track.State,
    ref_state: robot_track.State,
    root: usize,
    /// The error behind the latest verdict - which limit it crossed, for anyone asking why.
    last: robot_track.TrackingError = undefined,
    /// Per body: exempt from unexpected contact - the task's feet (`tracking_task.contact_exempt`), resolved by
    /// name exactly as the fleet resolves them, so the two judge contact identically.
    contact_exempt: []bool,
    /// The head (`tracking_task.head_body`), resolved the same way - for the head-height term.
    head: ?usize,
    /// The root's up axis (`rbt.rootUpAxis`), as the fleet reads SuperMimic's tilt along it.
    root_up: Vec,

    pub fn init(
        gpa: Allocator,
        m: *const rbt.Model,
        model_body_names: []const []const u8,
    ) !FailureCheck {
        var judge: rbt.Data = try .init(gpa, m);
        errdefer judge.deinit();
        var sim_state: robot_track.State = try .init(gpa, m.body_count);
        errdefer sim_state.deinit(gpa);
        var ref_state: robot_track.State = try .init(gpa, m.body_count);
        errdefer ref_state.deinit(gpa);
        const exempt_names: []const []const u8 = tracking_task.contact_exempt;
        const exempt: []bool = try robot_track.contactExemptMask(gpa, m.body_count, exempt_names, model_body_names);
        errdefer gpa.free(exempt);
        const head: ?usize = try robot_track.headBody(tracking_task.head_body, model_body_names);
        return .{
            .judge = judge,
            .sim_state = sim_state,
            .ref_state = ref_state,
            .root = robot_track.rootBody(m),
            .contact_exempt = exempt,
            .head = head,
            .root_up = rbt.rootUpAxis(m.body_rest_rotation[robot_track.rootBody(m)]),
        };
    }

    pub fn deinit(self: *FailureCheck, gpa: Allocator) void {
        gpa.free(self.contact_exempt);
        self.ref_state.deinit(gpa);
        self.sim_state.deinit(gpa);
        self.judge.deinit();
    }

    pub fn lost(
        self: *FailureCheck,
        m: *const rbt.Model,
        data: *const rbt.Data,
        clip: *const dance.Clip,
        f: usize,
    ) bool {
        return self.within(m, data, clip, f, 1.0);
    }

    /// The same criterion with every limit scaled by `fraction` - an EARLY WARNING for anyone who must steer
    /// away before the end: the one rule, with a margin.
    pub fn within(
        self: *FailureCheck,
        m: *const rbt.Model,
        data: *const rbt.Data,
        clip: *const dance.Clip,
        f: usize,
        fraction: f32,
    ) bool {
        return self.withinLimits(m, data, clip, f, self.termination.scaled(fraction));
    }

    /// The criterion against `limits` instead of the check's own - for an early warning built from the task's rule
    /// with some limits left out (`teacher_warning`). The error is measured exactly as always; only the
    /// verdict's limits change.
    pub fn withinLimits(
        self: *FailureCheck,
        m: *const rbt.Model,
        data: *const rbt.Data,
        clip: *const dance.Clip,
        f: usize,
        limits: robot_track.Termination,
    ) bool {
        // Posed EXACTLY as the fleet poses its reference (`Fleet.referenceStateInto`) - positions, and velocities
        // by differencing from the frame before - so the error is the task's to the last field. (Until Sep 26 only
        // positions were posed: the velocity terms read whatever the judge last held.)
        const at: usize = @min(f, clip.frame_count - 1);
        const previous: usize = if (at == 0) 0 else at - 1;
        const skip: usize = clip.nq - m.coordinate_count;
        @memcpy(self.judge.joint_positions, clip.pose(at)[skip..]);
        rbt.differentiatePos(
            m,
            self.judge.joint_velocities,
            clip.pose(previous)[skip..],
            clip.pose(at)[skip..],
            clip.frame_time,
        );
        self.judge.stage = .stale;
        rbt.forward(m, &self.judge);
        robot_track.stateOf(m, data, &self.sim_state);
        robot_track.exemptFromContact(&self.sim_state, self.contact_exempt);
        robot_track.stateOf(m, &self.judge, &self.ref_state);
        self.last =
            robot_track.trackingErrorWithHead(self.sim_state, self.ref_state, self.root, self.head, self.root_up);
        return robot_track.terminated(self.last, limits);
    }
};

/// Geno on a floor, driven through a clip by the tracking task's servo alone - the loop the `geno_track`
/// page runs, here where a test can run it headless. It owns the collision world, the bridge and the
/// servo's working space; the bridge keeps pointers into it, so a `ServoRun` is initialised in place and
/// never moved.
pub const ServoRun = struct {
    /// Where a step's contacts come from - the tracker's own choice (`robot_track.ContactSource`).
    pub const ContactSource = robot_track.ContactSource;

    /// How the servo's accelerations become torques. Both laws ask the same stable spring for the same
    /// accelerations; they differ in one thing only - whether the torques know about the floor.
    pub const Law = enum {
        /// The task's `pdTorques`: floating-base inverse dynamics, the torques of a body in free flight.
        /// Weight costs nothing in flight, so a STANDING body gets no help holding it up.
        floating,
        /// Inverse dynamics WITH the contacts (`robot_dance.contactConsistentTorques`): the torques a body
        /// standing on those feet actually needs, its root moving however the feet can carry it.
        consistent,
    };
    /// How strongly the consistent law asks the root to follow the reference - the existing code's value.
    pub const root_weight: f32 = 100.0;

    law: Law = .floating,
    /// The servo's spring: its frequency, damping ratio and acceleration cap (`servo_gains` by default).
    gains: robot_track.Gains = servo_gains,
    gpa: Allocator,
    model: *const rbt.Model,
    data: rbt.Data,
    reference: rbt.Data,
    world: zimrphysics.World,
    bridge: robot_physics.Bridge,
    hips: u32,
    accel: []f32,
    scratch: []f32,
    dense: []f32,
    full: []f32,
    torque: []f32,
    wrench: []f32,
    contact: dance.ContactScratch,
    /// The floor's friction, kept so the collision world can be rebuilt as it was.
    friction: f32,
    /// CAPTURE-POINT BALANCE THROUGH THE ANKLES (S2c): radians of lean per metre the capture point sits
    /// ahead of the feet, given to both ankles' targets. Zero is the servo alone.
    balance_gain: f32 = 0.0,
    /// The target the servo is actually given, when balance edits it.
    goal: []f32,
    /// Lift every start onto the floor (`rbt.restOnFloor`, 1 mm clear) - off only to measure what it prevents.
    rest_on_floor: bool = true,
    /// The reference's velocity over a step, for the servo's feedforward (`Gains.velocity_feedforward`, in
    /// `gains` - honoured only through `step`, which knows the clip).
    reference_velocity: []f32,
    /// Collide with the floor and itself - off ONLY to measure what contacts do to a step.
    collide: bool = true,
    /// Where a step's contacts come from (`ContactSource`): robot.zig's floor, as the tracker's fleet takes them.
    contacts: ContactSource = .robot_floor,
    /// The start's lift onto the floor - how far the copied pose had to rise to stand on it, not in it.
    lift: f32 = 0.0,
    /// The capture-point reflex - its memory forgotten by every clean start.
    reflex: Reflex,
    /// ONE failure criterion (ON.0b): `lost` asks it.
    check: FailureCheck,

    pub fn init(
        self: *ServoRun,
        gpa: Allocator,
        imported: *const robot_mjcf.Imported,
        friction: f32,
    ) !void {
        const m: *const rbt.Model = &imported.model;
        const nv: usize = m.dof_count;
        // whole-init-first: the whole struct first - defaults applied, every field named.
        self.* = .{
            .gpa = undefined,
            .model = undefined,
            .data = undefined,
            .reference = undefined,
            .world = undefined,
            .bridge = undefined,
            .hips = undefined,
            .accel = undefined,
            .scratch = undefined,
            .dense = undefined,
            .full = undefined,
            .torque = undefined,
            .wrench = undefined,
            .contact = undefined,
            .friction = undefined,
            .goal = undefined,
            .reference_velocity = undefined,
            .reflex = undefined,
            .check = undefined,
        };
        self.gpa = gpa;
        self.model = m;
        self.hips = imported.bodyIndex("Hips") orelse return error.NoHips;
        self.reflex = try Reflex.init(imported, self.hips);
        self.data = try rbt.Data.init(gpa, m);
        self.reference = try rbt.Data.init(gpa, m);
        self.check = try FailureCheck.init(gpa, m, imported.names);
        @memcpy(self.data.joint_positions, m.reference_joint_positions);
        @memset(self.data.joint_velocities, 0);
        self.data.stage = .stale;
        rbt.forward(m, &self.data);
        self.accel = try gpa.alloc(f32, nv);
        self.scratch = try gpa.alloc(f32, nv);
        self.dense = try gpa.alloc(f32, nv * nv);
        self.full = try gpa.alloc(f32, nv);
        self.torque = try gpa.alloc(f32, nv);
        self.wrench = try gpa.alloc(f32, nv);
        self.contact = try dance.ContactScratch.init(gpa, nv);
        self.law = .floating;
        self.gains = servo_gains;
        self.friction = friction;
        self.balance_gain = 0.0;
        self.rest_on_floor = true;
        self.collide = true;
        self.lift = 0.0;
        self.reference_velocity = try gpa.alloc(f32, m.dof_count);
        self.goal = try gpa.alloc(f32, m.coordinate_count);
        try self.buildWorld();
    }

    /// The collision world - a floor, a static box whose top face is the engine's z = 0 - and the bridge
    /// that joins it to the robot. Built once; `start` only makes it forget.
    fn buildWorld(self: *ServoRun) !void {
        self.world = try zimrphysics.World.init(self.gpa, 64);
        const floor_shape: zimrphysics.ShapeId = try self.world.shapes.add(self.gpa, .{
            .box = .{ .half_extent = vec(50, 50, 0.5), .convex_radius = 0.001 },
        });
        _ = try self.world.createBody(.{
            .shape = floor_shape,
            .position = vec(0, 0, -0.5),
            .rotation = qidentity(),
            .motion_type = .static,
            .friction = self.friction,
        });
        self.bridge = try robot_physics.Bridge.init(self.gpa, &self.world, self.model, &self.data, 256);
        self.bridge.listen(&self.world);
    }

    pub fn deinit(self: *ServoRun) void {
        self.bridge.deinit(&self.world);
        self.world.deinit(self.gpa);
        self.contact.deinit();
        self.gpa.free(self.goal);
        self.gpa.free(self.reference_velocity);
        self.gpa.free(self.wrench);
        self.gpa.free(self.torque);
        self.gpa.free(self.full);
        self.gpa.free(self.dense);
        self.gpa.free(self.scratch);
        self.gpa.free(self.accel);
        self.check.deinit(self.gpa);
        self.reference.deinit();
        self.data.deinit();
    }

    /// Has the robot lost the clean reference at clip frame `f`? The one failure criterion (`FailureCheck`).
    pub fn lost(self: *ServoRun, clip: *const dance.Clip, f: usize) bool {
        return self.check.lost(self.model, &self.data, clip, f);
    }

    /// Place the robot exactly on frame `f` of the clip - a copy - and still, as if nothing had run before.
    ///
    /// A CLEAN start, not just a teleport. Every layer keeps something from its last step to speed up the
    /// next - the dynamics solver its warm-start forces, the collision world its contact impulses, the bridge
    /// its sense of how far each body moved - and teleported with those in place, the robot's first steps
    /// are pushed by the previous run's floor: the same start falls differently each time. So exactly that
    /// memory is forgotten, and nothing else is rebuilt: no allocation, and still bit-for-bit repeatable.
    pub fn start(self: *ServoRun, clip: *const dance.Clip, f: usize) !void {
        self.data.reset(self.model);
        self.data.forgetWarmStart();
        forgetContacts(&self.world);
        // The task's own reset (`robot_track.resetToFrame`, the fleet's too): the frame's pose, and the
        // velocity the discrete trajectory has there - the backward difference INTO the frame, since
        // semi-implicit Euler reaches frame f as x_f = x_(f-1) + dt * v_f. One reset for tests, the page and
        // training: a second copy is a second place to get a free joint wrong.
        robot_track.resetToFrame(self.model, &self.data, clip, f);
        // Then rested ON the floor, 1 mm clear: a copied pose sinks its feet into it (up to 48 mm on the dance),
        // and the contact solver would throw that overlap out in one step - a jump and a spin.
        self.lift = if (self.rest_on_floor) rbt.restOnFloor(self.model, &self.data, 0.001) else 0.0;
        // The jump to the new pose is a teleport, not a motion: nothing must be swept along it.
        self.bridge.teleported();
        self.reflex.forget();
    }

    /// A saved moment of the simulation: what the next step reads (positions, velocities) and the balance
    /// reflex's memory. Solver warm starts and cached contacts are NOT saved - `restore` forgets them, exactly
    /// as a clean start does - so every rollout from one snapshot starts identically (the sampling planner's
    /// candidates must be compared fairly), at the price of a small difference from the run that never
    /// stopped (measured by the test).
    pub const Snapshot = struct {
        pos: []f32,
        vel: []f32,
        com_before: Vec = .{ 0, 0, 0, 0 },
        have_com: bool = false,

        pub fn init(gpa: Allocator, m: *const rbt.Model) !Snapshot {
            const pos: []f32 = try gpa.alloc(f32, m.coordinate_count);
            errdefer gpa.free(pos);
            return .{ .pos = pos, .vel = try gpa.alloc(f32, m.dof_count) };
        }

        pub fn deinit(self: *Snapshot, gpa: Allocator) void {
            gpa.free(self.pos);
            gpa.free(self.vel);
        }
    };

    pub fn save(self: *const ServoRun, into: *Snapshot) void {
        @memcpy(into.pos, self.data.joint_positions);
        @memcpy(into.vel, self.data.joint_velocities);
        into.com_before = self.reflex.com_before;
        into.have_com = self.reflex.have_com;
    }

    pub fn restore(self: *ServoRun, from: *const Snapshot) void {
        self.data.reset(self.model);
        self.data.forgetWarmStart();
        forgetContacts(&self.world);
        @memcpy(self.data.joint_positions, from.pos);
        @memcpy(self.data.joint_velocities, from.vel);
        self.data.stage = .stale;
        rbt.forward(self.model, &self.data);
        self.bridge.teleported();
        self.reflex.com_before = from.com_before;
        self.reflex.have_com = from.have_com;
    }

    /// Everything a collision world remembers from past steps that can push on the next one: the manifold
    /// cache's warm-start impulses, and the contact sets it tells beginnings and endings apart with. Emptied,
    /// with their memory kept for reuse. (The world has no reset of its own.)
    pub fn forgetContacts(world: *zimrphysics.World) void {
        world.cache.normal_now.clearRetainingCapacity();
        world.cache.normal_prev.clearRetainingCapacity();
        world.cache.friction_now.clearRetainingCapacity();
        world.cache.friction_prev.clearRetainingCapacity();
        world.contacts_prev.clearRetainingCapacity();
        world.contacts_curr.clearRetainingCapacity();
    }

    /// One control step toward frame `f`, exactly as the task takes it - collide, the servo's torques,
    /// the dynamics - and how far the hips then are from where the clip has them.
    pub fn step(self: *ServoRun, clip: *const dance.Clip, f: usize) !f32 {
        const target: []const f32 = clip.targets[f * clip.nq ..][0..clip.nq];
        if (!self.gains.velocity_feedforward) {
            return self.stepMoving(target, null, clip.frame_time);
        }
        // The velocity the body should END this step with. Semi-implicit Euler moves a body by its NEW
        // velocity, `x_end = x + dt * v_end`, so the end velocity that lands exactly on frame f is the
        // difference f-1 -> f - consistent with the position target. (Onward from f, f -> f+1, is a frame
        // ahead: the spring then trades position for velocity, and misses both.)
        robot_track.referenceVelocity(self.model, clip, if (f > 0) f - 1 else 0, self.reference_velocity);
        return self.stepMoving(target, self.reference_velocity, clip.frame_time);
    }

    /// One control step toward any target pose - a clip's frame, or a pose held still.
    pub fn stepToward(self: *ServoRun, requested: []const f32, frame_time: f32) !f32 {
        return self.stepMoving(requested, null, frame_time);
    }

    /// One control step toward a pose, and - when `velocity` is given - toward that velocity too.
    fn stepMoving(
        self: *ServoRun,
        requested: []const f32,
        velocity: ?[]const f32,
        frame_time: f32,
    ) !f32 {
        const target: []const f32 = if (self.balance_gain != 0.0) blk: {
            self.reflex.apply(&self.data, self.balance_gain, frame_time, requested, self.goal);
            break :blk self.goal;
        } else requested;
        if (self.collide) {
            switch (self.contacts) {
                .robot_floor => {
                    // The bodies are posed: the last step ended with `forward`, and a start with its own.
                    self.data.clearContacts();
                    const ground: rbt.Floor = .{ .friction = self.friction };
                    try rbt.pushFloorContacts(self.model, &self.data, ground);
                },
                .physics_engine => {
                    try self.bridge.sync(&self.world, self.model, &self.data);
                    try zimrphysics.step(&self.world, frame_time);
                    self.bridge.harvest(&self.data);
                },
            }
        }
        rbt.biasForce(self.model, &self.data);
        switch (self.law) {
            .floating => robot_track.pdTorquesToward(
                self.model,
                &self.data,
                target,
                velocity,
                self.gains,
                null,
                frame_time,
                self.accel,
                self.scratch,
                self.dense,
                self.full,
                self.torque,
            ),
            .consistent => self.consistentTorques(target, frame_time),
        }
        @memcpy(self.data.applied_joint_forces, self.torque);
        rbt.step(self.model, &self.data);
        rbt.forward(self.model, &self.data);
        @memcpy(self.reference.joint_positions, requested);
        self.reference.stage = .stale;
        rbt.kinematics(self.model, &self.reference);
        return length3(self.data.body_positions[self.hips] - self.reference.body_positions[self.hips]);
    }

    /// The consistent law: the same spring's accelerations - the root's included, as a wish toward the
    /// reference - turned into the whole body's wanted forces by plain inverse dynamics, then into joint
    /// torques the contacts can actually support.
    fn consistentTorques(self: *ServoRun, target: []const f32, frame_time: f32) void {
        const gains: robot_track.Gains = self.gains;
        rbt.differentiatePos(self.model, self.scratch, self.data.joint_positions, target, 1.0);
        for (self.accel, self.scratch, self.data.joint_velocities) |*wanted, error_now, velocity| {
            const spring: f32 = robot_maximal.stableSpringAccel(
                error_now,
                velocity,
                gains.frequency,
                gains.damping,
                frame_time,
            );
            wanted.* = clamp(spring, -gains.max_acceleration, gains.max_acceleration);
        }
        rbt.inverseDynamics(self.model, &self.data, self.accel, self.wrench);
        rbt.massMatrixDense(self.model, &self.data, self.dense);
        _ = dance.contactConsistentTorques(
            self.model,
            &self.data,
            self.wrench,
            self.dense,
            root_weight,
            &self.contact,
            self.torque,
        );
    }

    /// From frame `from`, how many frames the robot stays with the clip: until it loses the reference (`lost`),
    /// or the clip ends.
    pub fn survive(self: *ServoRun, clip: *const dance.Clip, from: usize) !usize {
        try self.start(clip, from);
        var f: usize = from + 1;
        while (f < clip.frame_count) : (f += 1) {
            _ = try self.step(clip, f);
            if (self.lost(clip, f)) {
                return f - from;
            }
        }
        // Frames stepped: from + 1 .. frame_count - 1 (a loss at f returns f - from, the same count).
        return clip.frame_count - from - 1;
    }
};

/// D1 - PREDICTIVE SAMPLING over the TRUE simulator: MuJoCo MPC's simplest planner, and a teacher that cannot
/// exploit a model, because it has none - every candidate is played out in the real physics.
///
/// The plan is a few KNOTS of pose offsets for DReCon's actuated joints (a rotation vector each - the very
/// action space a policy will act in), spread over a horizon and joined by straight lines. Every control step:
///   1. perturb the current plan `samples` ways (candidate 0 is the plan itself, unperturbed);
///   2. play each one `horizon` steps ahead from the SAVED moment - `ServoRun.save` / `restore`, bit-identical
///      starts - and score it: how far every body strays from where the clip has it, plus a penalty for each
///      step left after a fall;
///   3. step for real with the winner's first offsets, and shift the winner one step on in time: the next plan.
/// The step taken for real IS the winner's first rollout step (same restored moment, same physics), so what
/// was scored is exactly what happens. Costs `samples x horizon` physics steps per frame.
pub const Planner = struct {
    gpa: Allocator,
    run: *ServoRun,
    /// Where DReCon's actuated joints keep their quaternions, and where their three degrees of freedom sit
    /// in the task's action (every joint's freedoms but the free root's six).
    joint_adr: []usize,
    joint_dof: []usize,
    options: Options,
    /// Plans: `knots` rows, 3 numbers (a rotation vector, radians) per actuated joint.
    nominal: []f32,
    /// DReCon's ACTION FILTER: the offsets a joint actually receives, `applied += beta *
    /// (raw - applied)` each step - and a copy saved with the moment, so every candidate starts alike.
    applied: []f32 = &.{},
    applied_saved: []f32 = &.{},
    /// `Options.height_bodies`, resolved to body indices (empty: every body).
    height_set: []u32 = &.{},
    /// The posture gate's body, and the robot's standing height of it (the bind pose's, above its lowest point).
    posture_body: u32 = 0,
    stand_height: f32 = 0.0,
    /// Physics steps since the start - which of them are decisions.
    phase: u64 = 0,
    /// The raw and applied offsets at every decision taken for real, per freedom (radians): their sums and
    /// the raw's largest, and how many raw offsets passed 0.2, 0.6 and 1.0 rad - what a student's action
    /// scale must be able to express.
    raw_sum: f64 = 0.0,
    applied_sum: f64 = 0.0,
    raw_largest: f32 = 0.0,
    raw_past: [3]u64 = .{ 0, 0, 0 },
    offsets_counted: u64 = 0,
    candidate: []f32,
    best: []f32,
    /// MPPI's memory of a control step: every candidate played, and what each cost.
    pool: []f32 = &.{},
    costs: []f32 = &.{},
    /// The pose the servo is given, and a body placed on the clip's frame to measure against.
    target: []f32,
    probe: rbt.Data,
    moment: ServoRun.Snapshot,
    rng: Random.DefaultPrng,
    /// CANDIDATE RECORDING (D3): when set, every step of every candidate rollout - the rejected ones too - is
    /// appended to `candidates` (environment `candidate_env`, one segment per rollout), every
    /// `candidate_every`-th control step. The teacher's CHOSEN actions are a function of its state, so a world
    /// model learns little about what actions do from them; its candidates are diverse actions around them,
    /// played out in the true simulator exactly where balance is decided.
    candidates: ?*robot_track.Replay = null,
    candidate_env: usize = 0,
    candidate_scale: f32 = 1.0,
    candidate_every: usize = 5,
    candidate_segment: u32 = 1_000_000,
    control_steps: usize = 0,
    recording_candidates: bool = false,
    candidate_action: []f32 = &.{},
    candidate_scratch: []f32 = &.{},
    /// DART-style jitter on recorded candidate steps, in action units: each step executes - and records - its
    /// plan's action plus independent noise, so the data holds action variation that is NOT a function of the
    /// state (what teaches a world model what actions do), around the teacher's own states.
    candidate_jitter: f32 = 0.0,

    pub const Options = struct {
        samples: usize = 16,
        horizon: usize = 15,
        knots: usize = 3,
        /// The perturbation, in radians per offset.
        sigma: f32 = 0.1,
        /// DReCon's filter on the plan's offsets: each step a joint receives `beta` of the new offset and keeps
        /// the rest of what it had (DReCon's 0.2). A plan is then RAW actions - what a DReCon policy outputs, so
        /// what a student would be taught - and the body sees them smoothed. 1 is no filter (bit for bit).
        filter: f32 = 1.0,
        /// DReCon's clock: a DECISION every `decimation` physics steps - the filter takes one new raw action and
        /// the joints hold what it gives until the next. The planner re-plans only at decisions; a student
        /// that is DReCon's policy acts on the same clock. 1 is a decision every step.
        decimation: u32 = 1,
        /// The joints the plan moves (body names; each body's joint gets a rotation-vector offset). DReCon's
        /// ten by default - its locomotion set: no elbows, shoulders, upper spine or neck. A get-up pushes off
        /// the floor with exactly those (ON.2.1c), and SuperTrack's policy offsets every joint.
        actuated: []const []const u8 = &drecon_actuated,
        /// A MEMORYLESS teacher (D5, Sep 25): each decision plans from what a student can SEE - the filter's
        /// state, the offsets the joints currently receive, held at every knot ("keep doing what you're
        /// doing") - instead of the plan carried from the last decision. Measured: with the carried plan,
        /// half of every label was that memory (warm vs cold, same seed, differed by more than the signal
        /// between states), and a clone could only memorise. `iterations` then refines within a decision.
        markov: bool = false,
        /// MPPI iterations a decision: each re-centres on the last one's average and samples afresh.
        iterations: u32 = 1,
        /// GRAVITY in the cost (ON.2.1d, Sep 26). The shape is measured with every body seen from the root's own
        /// position AND rotation - so the body's height and its tilt against gravity both drop out, and lying on
        /// the floor with the right joint angles costs what kneeling upright with them costs. For the dance that
        /// never mattered (standing keeps the root up); for the get-up the rise IS that vertical motion. So,
        /// as SuperTrack's own loss does (its L_hei and L_up): every body's HEIGHT against the reference's
        /// (metres, the mean over bodies) and the UP vector in the root's frame against the reference's. Zero
        /// is the old cost, bit for bit.
        height_weight: f32 = 0.0,
        up_weight: f32 = 0.0,
        /// ...counted only BEYOND these tolerances (a hinge; Sep 26). At full weight the gravity terms halved the
        /// dance (3.65 -> 1.87 s): a dance's height errors are small but everywhere - a swing foot a few cm off -
        /// and the height term double-counted what the shape already asks, pulling limbs toward their heights
        /// when balance wanted a foot planted. The get-up's gaps are the other kind, 0.3-1 m. Metres (each body's
        /// height) and the up vectors' distance (0.2 is ~11 degrees).
        height_tolerance: f32 = 0.0,
        up_tolerance: f32 = 0.0,
        /// GRAVITY WHERE THE SHAPE IS BLIND, and nowhere else (Sep 26). The shape measures every body RELATIVE TO
        /// THE ROOT, so the limbs' heights are already in it - counting them again (`height_weight`) pulled a
        /// dancer's swing foot toward its height and halved the dance; hinging it (`height_tolerance`) kept the
        /// dance but cost the get-up its rise. What the shape drops is exactly two things: the ROOT's own height,
        /// and its tilt against gravity (`up_weight`). This term adds back the first - the hips' height gap,
        /// metres - with no hinge.
        root_height_weight: f32 = 0.0,
        /// The bodies the height term (`height_weight`) counts - empty is every body. For ONE cost across every
        /// clip (the set will be ~100 clips, get-ups hidden in some): the body's AXIS (`axis_bodies`) -
        /// what leads a rise from the floor, and what a dance's swinging limbs leave alone.
        height_bodies: []const []const u8 = &.{},
        /// POSTURE-GATED gravity (Sep 26): the height and up terms weighted by how low the REFERENCE is -
        /// nothing while its head is at or above `posture_high` of the robot's standing head height (a standing
        /// dance: its dips to recover balance stay free - any height term taxed them, halving the dance), all
        /// of it at or below `posture_low` (lying, kneeling, rising), a straight line between. A property of each
        /// frame's reference pose, not of any clip: a get-up hidden anywhere turns it on by going low.
        posture_gate: bool = false,
        posture_body: []const u8 = "Head",
        posture_low: f32 = 0.5,
        posture_high: f32 = 0.9,
        /// How much a metre of the root's wandering across the floor counts against a metre of shape. Shape first,
        /// as tracking rewards weigh it: scored in the world, a body that has drifted gets bent toward where the
        /// dance IS on the floor, and loses the dance itself. But the task holds the root to the reference's again
        /// (1 m / 90 degrees), so a teacher that barely weighs drift ends its runs by drifting.
        across_weight: f32 = 0.3,
        /// The limits the early warning (`danger`) scales - null is the check's own, the task's whole rule.
        /// `d5_teacher` sets `teacher_warning`: the task's rule without its EVENT limits.
        warning: ?robot_track.Termination = null,
        /// The fall penalty's EARLY WARNING: a rollout pays it once it comes within this fraction of the task's
        /// own limits (`FailureCheck.within`) - the one failure criterion, with a margin. At the full limits the
        /// search only learned of a fall once it was under way (the root 60 cm off or tilted 86 degrees) and the
        /// dance fell from 3.43 s to 1.3 s; 0.6 puts the root's limit at 0.36 m, where the old warning was.
        danger: f32 = 0.6,
        /// The largest offset per degree of freedom, radians - a squashed policy's reach, `[-1, 1]` times its
        /// action scale. Unlimited, a plan random-walks: every step shifts the winner and perturbs it again,
        /// and offsets past 3 rad appear - actions no policy could take, and no teacher for one.
        limit: f32 = 1.0e30,
        /// MPPI (model predictive path integral) instead of predictive sampling: the plan becomes the
        /// candidates' COST-WEIGHTED AVERAGE, weights exp(-(cost - best) / lambda), rather than the single best.
        /// One argmax of perturbed plans is mostly perturbation - fine as a trajectory re-planned every step,
        /// noise as one decision (a student regressing on it learned jitter). The average keeps what the good
        /// candidates agree on. `temperature` sets lambda relative to the costs' own spread (mean - best), so
        /// it needs no knowledge of the cost's scale: small is sharp (near the argmax), large is a plain mean.
        mppi: bool = false,
        temperature: f32 = 0.1,
        seed: u64 = 1,
    };

    /// What a fall costs, per step left in the horizon - far more than any upright step's error.
    const fall_penalty: f32 = 10.0;

    pub fn init(
        gpa: Allocator,
        run: *ServoRun,
        imported: *const robot_mjcf.Imported,
        options: Options,
    ) !Planner {
        const m: *const rbt.Model = run.model;
        const joint_adr: []usize = try gpa.alloc(usize, options.actuated.len);
        errdefer gpa.free(joint_adr);
        const joint_dof: []usize = try gpa.alloc(usize, options.actuated.len);
        errdefer gpa.free(joint_dof);
        for (options.actuated, joint_adr, joint_dof) |name, *adr, *dof| {
            const body: u32 = imported.bodyIndex(name) orelse return error.NoBody;
            const joint: usize = for (m.joint_body, 0..) |owner, j| {
                if (owner == body) {
                    break j;
                }
            } else return error.NoJoint;
            adr.* = m.joint_first_coordinate[joint];
            dof.* = m.joint_first_dof[joint] - robot_track.rootDofs(m);
        }
        // The height term's bodies: the names this robot has (a skeleton's name may be merged into a neighbour).
        var height_set: ArrayList(u32) = .empty;
        errdefer height_set.deinit(gpa);
        for (options.height_bodies) |name| {
            if (imported.bodyIndex(name)) |body| {
                try height_set.append(gpa, body);
            }
        }
        if (options.height_bodies.len > 0 and height_set.items.len == 0) {
            return error.NoBody;
        }
        const size: usize = options.knots * joint_adr.len * 3;
        const nominal: []f32 = try gpa.alloc(f32, size);
        errdefer gpa.free(nominal);
        @memset(nominal, 0.0);
        const applied: []f32 = try gpa.alloc(f32, options.actuated.len * 3);
        errdefer gpa.free(applied);
        @memset(applied, 0.0);
        const applied_saved: []f32 = try gpa.alloc(f32, options.actuated.len * 3);
        errdefer gpa.free(applied_saved);
        const candidate: []f32 = try gpa.alloc(f32, size);
        errdefer gpa.free(candidate);
        const best: []f32 = try gpa.alloc(f32, size);
        errdefer gpa.free(best);
        const target: []f32 = try gpa.alloc(f32, m.coordinate_count);
        errdefer gpa.free(target);
        var probe: rbt.Data = try .init(gpa, m);
        errdefer probe.deinit();
        // The posture gate's body, and its standing height: the bind pose's, above the bind pose's own lowest point.
        var posture_body: u32 = 0;
        var stand_height: f32 = 0.0;
        if (options.posture_gate) {
            posture_body = imported.bodyIndex(options.posture_body) orelse return error.NoBody;
            @memcpy(probe.joint_positions, m.reference_joint_positions);
            probe.stage = .stale;
            rbt.kinematics(m, &probe);
            stand_height = probe.body_positions[posture_body][2] - rbt.lowestPoint(m, &probe);
        }
        return .{
            .gpa = gpa,
            .run = run,
            .joint_adr = joint_adr,
            .joint_dof = joint_dof,
            .options = options,
            .nominal = nominal,
            .applied = applied,
            .applied_saved = applied_saved,
            .candidate = candidate,
            .best = best,
            .target = target,
            .probe = probe,
            .moment = try ServoRun.Snapshot.init(gpa, m),
            .rng = Random.DefaultPrng.init(options.seed),
            .height_set = try height_set.toOwnedSlice(gpa),
            .posture_body = posture_body,
            .stand_height = stand_height,
        };
    }

    pub fn deinit(self: *Planner) void {
        if (self.height_set.len > 0) {
            self.gpa.free(self.height_set);
        }
        if (self.pool.len > 0) {
            self.gpa.free(self.pool);
            self.gpa.free(self.costs);
        }
        if (self.candidate_action.len > 0) {
            self.gpa.free(self.candidate_action);
            self.gpa.free(self.candidate_scratch);
        }
        self.moment.deinit(self.gpa);
        self.probe.deinit();
        self.gpa.free(self.target);
        self.gpa.free(self.best);
        self.gpa.free(self.candidate);
        self.gpa.free(self.applied_saved);
        self.gpa.free(self.applied);
        self.gpa.free(self.nominal);
        self.gpa.free(self.joint_dof);
        self.gpa.free(self.joint_adr);
    }

    /// One joint's offset at `t` steps into the horizon: straight lines between knots spread evenly over it.
    fn offsetAt(self: *const Planner, plan: []const f32, t: f32, joint: usize) Vec {
        const span: f32 = _f32(self.options.horizon - 1) / _f32(self.options.knots - 1);
        const along: f32 = clamp(t / span, 0.0, _f32(self.options.knots - 1));
        const k: usize = @min(trunci(usize, along), self.options.knots - 2);
        const w: f32 = along - _f32(k);
        const stride: usize = self.joint_adr.len * 3;
        const a: []const f32 = plan[k * stride + joint * 3 ..][0..3];
        const b: []const f32 = plan[(k + 1) * stride + joint * 3 ..][0..3];
        return vec(a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2]));
    }

    /// The clip's frame `g` with the plan's offsets at step `h`, each turning its joint in the joint's own
    /// frame (w last: R7).
    fn offsetTarget(
        self: *Planner,
        clip: *const dance.Clip,
        g: usize,
        plan: []const f32,
        h: usize,
        decide: bool,
    ) []const f32 {
        const nq: usize = self.run.model.coordinate_count;
        @memcpy(self.target, clip.targets[g * nq ..][0..nq]);
        // Through the filter and on DReCon's clock - or, with neither, the plan's offsets straight (bit for bit).
        const through: bool = self.options.filter != 1.0 or self.options.decimation > 1;
        for (self.joint_adr, 0..) |adr, j| {
            var r: Vec = self.offsetAt(plan, _f32(h), j);
            if (through) {
                const held: []f32 = self.applied[j * 3 ..][0..3];
                if (decide) {
                    const beta: f32 = self.options.filter;
                    held[0] += beta * (r[0] - held[0]);
                    held[1] += beta * (r[1] - held[1]);
                    held[2] += beta * (r[2] - held[2]);
                }
                r = vec(held[0], held[1], held[2]);
            }
            const angle: f32 = length3(r);
            if (angle < 1.0e-6) {
                continue;
            }
            const turn: Quat = quatFromAxisAngle(r / splat(angle), angle);
            const q: []f32 = self.target[adr..][0..4];
            const turned: Quat = qmul(.{ q[0], q[1], q[2], q[3] }, turn);
            q[0] = turned[0];
            q[1] = turned[1];
            q[2] = turned[2];
            q[3] = turned[3];
        }
        return self.target;
    }

    /// How far the simulated body is from the clip's frame: the SHAPE (every body's mean distance with both
    /// bodies seen from their own root - heading and wandering removed), the root's miss across the floor, and
    /// the hips' plain distance (the fall rule's).
    const Stray = struct {
        shape: f32,
        across: f32,
        hips: f32,
        height: f32,
        up: f32,
        root_height: f32,
        /// How much gravity counts at this frame: 1 without the posture gate.
        gravity: f32,
    };

    fn strayFrom(
        self: *Planner,
        clip: *const dance.Clip,
        g: usize,
    ) Stray {
        const m: *const rbt.Model = self.run.model;
        @memcpy(self.probe.joint_positions, clip.targets[g * m.coordinate_count ..][0..m.coordinate_count]);
        self.probe.stage = .stale;
        rbt.kinematics(m, &self.probe);
        const hips: u32 = self.run.hips;
        const sim_root: Quat = conjugate(self.run.data.body_orientations[hips]);
        const ref_root: Quat = conjugate(self.probe.body_orientations[hips]);
        var sum: f32 = 0.0;
        var heights: f32 = 0.0;
        for (1..m.body_count) |b| {
            const here: Vec = rotate(sim_root, self.run.data.body_positions[b] - self.run.data.body_positions[hips]);
            const there: Vec = rotate(ref_root, self.probe.body_positions[b] - self.probe.body_positions[hips]);
            sum += length3(here - there);
            if (self.height_set.len == 0) {
                heights += self.heightGap(b);
            }
        }
        if (self.height_set.len > 0) {
            for (self.height_set) |b| {
                heights += self.heightGap(b);
            }
        }
        const counted: usize = if (self.height_set.len > 0) self.height_set.len else m.body_count - 1;
        // Gravity's direction as each root sees it: world up (z), turned into the root's frame.
        const world_up: Vec = vec(0.0, 0.0, 1.0);
        const tilt: f32 = length3(rotate(sim_root, world_up) - rotate(ref_root, world_up));
        const up_apart: f32 = @max(0.0, tilt - self.options.up_tolerance);
        const off: Vec = self.run.data.body_positions[hips] - self.probe.body_positions[hips];
        return .{
            .shape = sum / _f32(m.body_count - 1),
            .across = length3(vec(off[0], off[1], 0.0)),
            .hips = length3(off),
            .height = heights / _f32(counted),
            .up = up_apart,
            .root_height = @abs(off[2]),
            .gravity = self.gravityAt(),
        };
    }

    /// The posture gate's weight at the frame the probe is posed at: 1 when the reference's gate body is at or
    /// below `posture_low` of its standing height, 0 at or above `posture_high`, a straight line between.
    fn gravityAt(self: *const Planner) f32 {
        if (!self.options.posture_gate) {
            return 1.0;
        }
        const height: f32 = self.probe.body_positions[self.posture_body][2] / self.stand_height;
        const span: f32 = self.options.posture_high - self.options.posture_low;
        return clamp((self.options.posture_high - height) / span, 0.0, 1.0);
    }

    /// One body's height off the reference's (metres), beyond the tolerance - read after `strayFrom` has posed
    /// the probe at the reference.
    fn heightGap(self: *const Planner, b: usize) f32 {
        const gap: f32 = @abs(self.run.data.body_positions[b][2] - self.probe.body_positions[b][2]);
        return @max(0.0, gap - self.options.height_tolerance);
    }

    /// A candidate played out from the saved moment at frame `f`: its summed stray, and the fall penalty.
    fn rollout(
        self: *Planner,
        clip: *const dance.Clip,
        f: usize,
        plan: []const f32,
    ) !f32 {
        var total: f32 = 0.0;
        const segment: u32 = self.candidate_segment;
        if (self.recording_candidates) {
            self.candidate_segment += 1;
        }
        for (0..self.options.horizon) |h| {
            const g: usize = @min(f + h, clip.frame_count - 1);
            if (self.recording_candidates) {
                // The state this rollout step starts from and the action applied there, as the fleet records
                // its own steps (the frame it is AT: g - 1, stepping toward g) - the plan's action plus the
                // jitter, within the planner's reach, and EXACTLY that action executed (`applyAction`).
                const action: []f32 = self.candidate_action;
                _ = self.actionFor(plan, _f32(h), self.candidate_scale, action);
                if (self.candidate_jitter > 0.0) {
                    const reach: f32 = self.options.limit / self.candidate_scale;
                    const random: Random = self.rng.random();
                    for (self.joint_dof) |dof| {
                        for (action[dof..][0..3]) |*a| {
                            a.* = clamp(a.* + self.candidate_jitter * random.floatNorm(f32), -reach, reach);
                        }
                    }
                }
                self.candidates.?.append(
                    self.candidate_env,
                    self.run.data.joint_positions,
                    self.run.data.joint_velocities,
                    action,
                    @intCast(@max(g, 1) - 1),
                    0,
                    segment,
                );
                const m: *const rbt.Model = self.run.model;
                robot_track.applyAction(
                    m,
                    clip.targets[g * m.coordinate_count ..][0..m.coordinate_count],
                    action,
                    self.candidate_scale,
                    self.candidate_scratch,
                    self.target,
                );
                _ = try self.run.stepToward(self.target, clip.frame_time);
            } else {
                const decide: bool = (self.phase + h) % @max(self.options.decimation, 1) == 0;
                _ = try self.run.stepToward(self.offsetTarget(clip, g, plan, h, decide), clip.frame_time);
            }
            const stray: Stray = self.strayFrom(clip, g);
            const gravity: f32 = self.options.height_weight * stray.height + self.options.up_weight * stray.up +
                self.options.root_height_weight * stray.root_height;
            total += stray.shape + self.options.across_weight * stray.across + stray.gravity * gravity;
            const warning_rule: robot_track.Termination = self.options.warning orelse self.run.check.termination;
            const warning: robot_track.Termination = warning_rule.scaled(self.options.danger);
            if (self.run.check.withinLimits(self.run.model, &self.run.data, clip, g, warning)) {
                total += fall_penalty * _f32(self.options.horizon - h);
                break;
            }
        }
        return total;
    }

    /// Choose the step toward clip frame `f`: sample, play out, keep the winner in `best`. Leaves the run
    /// restored at the moment it planned from - the state the real step starts from.
    pub fn choose(self: *Planner, clip: *const dance.Clip, f: usize) !void {
        self.control_steps += 1;
        self.recording_candidates = self.candidates != null and self.control_steps % self.candidate_every == 0;
        if (self.recording_candidates and self.candidate_action.len == 0) {
            self.candidate_action = try self.gpa.alloc(f32, robot_track.actionSize(self.run.model));
            self.candidate_scratch = try self.gpa.alloc(f32, self.run.model.dof_count);
        }
        self.run.save(&self.moment);
        @memcpy(self.applied_saved, self.applied);
        if (self.options.mppi and self.pool.len == 0) {
            self.pool = try self.gpa.alloc(f32, self.options.samples * self.candidate.len);
            self.costs = try self.gpa.alloc(f32, self.options.samples);
        }
        if (self.options.markov) {
            const joints: usize = self.joint_adr.len;
            for (0..self.options.knots) |knot| {
                @memcpy(self.nominal[knot * joints * 3 ..][0 .. joints * 3], self.applied[0 .. joints * 3]);
            }
        }
        var best_cost: f32 = 1.0e30;
        const random: Random = self.rng.random();
        var iteration: u32 = 0;
        while (iteration < @max(self.options.iterations, 1)) : (iteration += 1) {
            if (iteration > 0) {
                // Re-centre on what the last iteration chose, and search around it afresh.
                @memcpy(self.nominal, self.best);
                best_cost = 1.0e30;
            }
            try self.sampleOnce(clip, f, random, &best_cost);
        }
        self.run.restore(&self.moment);
        @memcpy(self.applied, self.applied_saved);
    }

    /// One round of the search: the nominal and `samples - 1` perturbations of it, each played out from the
    /// saved moment; the winner (or MPPI's average) in `best`.
    fn sampleOnce(
        self: *Planner,
        clip: *const dance.Clip,
        f: usize,
        random: Random,
        best_cost: *f32,
    ) !void {
        for (0..self.options.samples) |k| {
            const limit: f32 = self.options.limit;
            for (self.candidate, self.nominal) |*c, n| {
                const tried: f32 = if (k == 0) n else n + self.options.sigma * random.floatNorm(f32);
                c.* = clamp(tried, -limit, limit);
            }
            self.run.restore(&self.moment);
            @memcpy(self.applied, self.applied_saved);
            const cost: f32 = try self.rollout(clip, f, self.candidate);
            if (cost < best_cost.*) {
                best_cost.* = cost;
                @memcpy(self.best, self.candidate);
            }
            if (self.options.mppi) {
                @memcpy(self.pool[k * self.candidate.len ..][0..self.candidate.len], self.candidate);
                self.costs[k] = cost;
            }
        }
        if (self.options.mppi) {
            self.average(best_cost.*);
        }
    }

    /// MPPI's plan: the candidates averaged, each weighted exp(-(cost - best) / lambda), lambda the temperature
    /// times the costs' spread (their mean above the best) - scale-free. Written over `best`.
    fn average(self: *Planner, best_cost: f32) void {
        const n: usize = self.options.samples;
        var mean: f32 = 0.0;
        for (self.costs) |c| {
            mean += c;
        }
        mean /= _f32(n);
        const lambda: f32 = self.options.temperature * @max(mean - best_cost, 1.0e-6);
        var total: f32 = 0.0;
        @memset(self.best, 0.0);
        for (0..n) |k| {
            const weight: f32 = @exp(-(self.costs[k] - best_cost) / lambda);
            total += weight;
            for (self.best, self.pool[k * self.best.len ..][0..self.best.len]) |*b, c| {
                b.* += weight * c;
            }
        }
        for (self.best) |*b| {
            b.* /= total;
        }
    }

    /// Take the chosen step for real - the winner's first offsets, from the moment `choose` restored - and shift
    /// the winner one step on in time: the next plan. Returns how far the hips are from the clip's.
    pub fn act(self: *Planner, clip: *const dance.Clip, f: usize) !f32 {
        const every: u64 = @max(self.options.decimation, 1);
        const decide: bool = self.phase % every == 0;
        _ = try self.run.stepToward(self.offsetTarget(clip, f, self.best, 0, decide), clip.frame_time);
        self.phase += 1;
        if (!decide) {
            // Held: the plan is not consulted, and not shifted - that happens once a decision.
            return self.strayFrom(clip, f).hips;
        }
        for (0..self.joint_adr.len) |j| {
            const raw: Vec = self.offsetAt(self.best, 0.0, j);
            const raws = [3]f32{ raw[0], raw[1], raw[2] };
            for (raws, 0..) |value, axis| {
                const size: f32 = @abs(value);
                self.raw_sum += size;
                self.raw_largest = @max(self.raw_largest, size);
                for ([_]f32{ 0.2, 0.6, 1.0 }, 0..) |edge, b| {
                    if (size > edge) {
                        self.raw_past[b] += 1;
                    }
                }
                self.applied_sum += @abs(self.applied[j * 3 + axis]);
                self.offsets_counted += 1;
            }
        }
        const stride: usize = self.joint_adr.len * 3;
        const span: f32 = _f32(self.options.horizon - 1) / _f32(self.options.knots - 1);
        for (0..self.options.knots) |k| {
            for (0..self.joint_adr.len) |j| {
                const shifted: Vec = self.offsetAt(self.best, _f32(k) * span + _f32(every), j);
                self.nominal[k * stride + j * 3 ..][0..3].* = .{ shifted[0], shifted[1], shifted[2] };
            }
        }
        return self.strayFrom(clip, f).hips;
    }

    /// One real control step at clip frame `f`: plan, then act.
    pub fn step(self: *Planner, clip: *const dance.Clip, f: usize) !f32 {
        if (self.phase % @max(self.options.decimation, 1) == 0) {
            try self.choose(clip, f);
        }
        return self.act(clip, f);
    }

    /// The winner's first offsets as the TASK's action: its layout (every joint's freedoms but the root's),
    /// divided by the action scale - `robot_track.applyAction` turns them back into the same turns. Returns
    /// the largest offset, in radians.
    pub fn actionOf(self: *const Planner, scale: f32, out: []f32) f32 {
        return self.actionFor(self.best, 0.0, scale, out);
    }

    /// Any plan's offsets at `t` steps into the horizon, as the task's action (see `actionOf`).
    pub fn actionFor(
        self: *const Planner,
        plan: []const f32,
        t: f32,
        scale: f32,
        out: []f32,
    ) f32 {
        @memset(out, 0.0);
        var largest: f32 = 0.0;
        for (self.joint_dof, 0..) |dof, j| {
            const r: Vec = self.offsetAt(plan, t, j);
            largest = @max(largest, length3(r));
            out[dof + 0] = r[0] / scale;
            out[dof + 1] = r[1] / scale;
            out[dof + 2] = r[2] / scale;
        }
        return largest;
    }

    /// What a recording made: how many steps, and the largest offset the planner used, in radians.
    pub const Recording = struct { frames: usize, largest_offset: f32 };

    /// `survive`, RECORDED in the task's own format - each real step's state (the one it is taken FROM), its
    /// action, the frame it is at and the segment, exactly as `robot_track.Fleet.step` appends them - into
    /// `replay`'s environment `env`. The data a world model must see: deliberate actions where balance is
    /// decided, from a planner with nothing to exploit.
    pub fn record(
        self: *Planner,
        clip: *const dance.Clip,
        from: usize,
        cap: usize,
        replay: *robot_track.Replay,
        env: usize,
        segment: u32,
        scale: f32,
        action: []f32,
    ) !Recording {
        try self.run.start(clip, from);
        // A new start: nothing held in the filter, and the clock at a decision.
        @memset(self.applied, 0.0);
        self.phase = 0;
        @memset(self.nominal, 0.0);
        var largest: f32 = 0.0;
        const last: usize = @min(clip.frame_count, from + 1 + cap);
        var f: usize = from + 1;
        while (f < last) : (f += 1) {
            if (self.phase % @max(self.options.decimation, 1) == 0) {
                try self.choose(clip, f);
                largest = @max(largest, self.actionOf(scale, action));
                replay.append(
                    env,
                    self.run.data.joint_positions,
                    self.run.data.joint_velocities,
                    action,
                    @intCast(f - 1),
                    0,
                    segment,
                );
            }
            _ = try self.act(clip, f);
            if (self.run.lost(clip, f)) {
                return .{ .frames = f - from, .largest_offset = largest };
            }
        }
        return .{ .frames = last - from, .largest_offset = largest };
    }

    /// From frame `from`, how many frames the PLANNED robot stays with the clip (the servo's rule), at most `cap`.
    pub fn survive(
        self: *Planner,
        clip: *const dance.Clip,
        from: usize,
        cap: usize,
    ) !usize {
        try self.run.start(clip, from);
        // A new start: nothing held in the filter, and the clock at a decision.
        @memset(self.applied, 0.0);
        self.phase = 0;
        @memset(self.nominal, 0.0);
        const last: usize = @min(clip.frame_count, from + 1 + cap);
        var f: usize = from + 1;
        while (f < last) : (f += 1) {
            _ = try self.step(clip, f);
            if (self.run.lost(clip, f)) {
                return f - from;
            }
        }
        // Frames stepped (from + 1 .. last - 1) - a loss at f returns f - from, the same count.
        return last - from - 1;
    }
};

/// THE CLIP'S PER-FRAME LIFT (R8a part 5): every frame whose lowest collision point pierces the floor gets its
/// root raised just enough to sit `clearance` above it - never lowered, since a clip's flight phases are real.
/// A pose copied from a capture does not know where the simulated floor is: the walk's feet sink up to 17 mm
/// into it on many frames, and a servo pulled toward those poses fights the floor all the time. Applied AFTER
/// the copy (the copy itself stays exact to the recording). `probe` is any data for `m`. Returns how many
/// frames it raised, and the largest raise.
pub const Raise = struct { frames: usize, most: f32 };

pub fn restClipOnFloor(
    m: *const rbt.Model,
    probe: *rbt.Data,
    clip: *dance.Clip,
    clearance: f32,
) Raise {
    var raised: usize = 0;
    var most: f32 = 0.0;
    for (0..clip.frame_count) |f| {
        const frame: []f32 = clip.targets[f * clip.nq ..][0..clip.nq];
        @memcpy(probe.joint_positions, frame);
        probe.stage = .stale;
        rbt.kinematics(m, probe);
        const lift: f32 = clearance - rbt.lowestPoint(m, probe);
        if (lift > 0.0) {
            frame[2] += lift;
            raised += 1;
            most = @max(most, lift);
        }
    }
    return .{ .frames = raised, .most = most };
}

/// A pose HELD: one frame of a capture, copied onto the robot and repeated for `seconds` at `frame_time` -
/// a clip the task can run like any other, whose reference simply never moves. The root is lifted 5 mm,
/// as Geno's soles sit 4.5 mm below the floor at rest. The caller owns the clip.
pub fn heldClip(
    gpa: Allocator,
    imported: *const robot_mjcf.Imported,
    rest: Posed,
    pose: codecs.bvh.Data,
    seconds: f32,
    frame_time: f32,
) !dance.Clip {
    var once: dance.Clip = try copyClip(gpa, imported, rest, pose);
    defer once.deinit();
    const frames: usize = @trunc(seconds / frame_time);
    const nq: usize = once.nq;
    const targets: []f32 = try gpa.alloc(f32, frames * nq);
    errdefer gpa.free(targets);
    const residual: []f32 = try gpa.alloc(f32, frames);
    errdefer gpa.free(residual);
    const residual_body: []u32 = try gpa.alloc(u32, frames);
    for (0..frames) |f| {
        const frame: []f32 = targets[f * nq ..][0..nq];
        @memcpy(frame, once.targets[0..nq]);
        frame[2] += 0.005;
    }
    @memset(residual, once.residual[0]);
    @memset(residual_body, once.residual_body[0]);
    return .{
        .gpa = gpa,
        .frame_count = frames,
        .frame_time = frame_time,
        .nq = nq,
        .targets = targets,
        .residual = residual,
        .residual_body = residual_body,
    };
}

// -------- Tests --------

const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqual = std.testing.expectEqual;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqualSlices = std.testing.expectEqualSlices;
/// Geno's bind pose as a capture (`readPose`): the rest every capture is copied onto him from (`copyClip`). The asset
/// table's `geno_bind`, which build.zig gives the engine and its tests by that name (`shared_file_rows`).
pub const bind_bvh: []const u8 = @embedFile("geno_bind");
/// Geno's stance on his own skeleton (the asset table's `geno_stance`): the T-pose the tests and `trackTrial` start
/// from.
const stance_bvh: assets.Asset = assets.geno_stance;

/// How far apart two rotations are, in degrees (0 = the same rotation, whichever sign each carries).
///
/// Measured on the rotation BETWEEN them, as 2 atan2(|its axis part|, |its angle part|) - not as acos
/// of the two quaternions' dot product. Near zero, which is exactly where a test lives, acos is
/// ill-conditioned: a dot product one float step below 1 reads as 0.04 degrees of error that is not
/// there. atan2 of the small part over the large one has no such cliff.
fn degreesApart(a: Quat, b: Quat) f32 {
    const between: Quat = qmul(conjugate(a), b);
    return degFromRad(2.0 * atan2Rad(length3(between), @abs(between[3])));
}

test "robot_geno: R1 - Geno's measurements, as our own code reads them" {
    // The skeleton the robot will be built from, checked against what the character actually is. These
    // are the numbers every later step depends on, so they are asserted here rather than trusted:
    // a silent change in the parser, the codec or the file would otherwise show up much later as a
    // robot that no longer matches its captures.
    const gpa: Allocator = testing_allocator;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var stance: Posed = try readPose(gpa, stance_bvh.bytes());
    defer stance.deinit(gpa);

    // The leg chain, which is what the foot problem lives in.
    const hips: Vec = bind.at("Hips") orelse return error.NoHips;
    const knee: Vec = bind.at("LeftLeg") orelse return error.NoKnee;
    const ankle: Vec = bind.at("LeftFoot") orelse return error.NoAnkle;
    const toe: Vec = bind.at("LeftToeBase") orelse return error.NoToe;
    const thigh: f32 = length3(knee - (bind.at("LeftUpLeg") orelse return error.NoHip));
    const shin: f32 = length3(ankle - knee);
    const foot: f32 = length3(toe - ankle);

    // The anatomy constant: in the rest pose, with the foot flat on the floor, the line from ankle to
    // toe DESCENDS - because the toe joint sits below the ankle, and there is no heel bone at all.
    const drop: Vec = toe - ankle;
    const descent: f32 = @abs(degFromRad(asinRad(clamp(drop[1] / length3(drop), -1.0, 1.0))));
    const stance_ankle: Vec = stance.at("LeftFoot") orelse return error.NoAnkle;
    const stance_toe: Vec = stance.at("LeftToeBase") orelse return error.NoToe;
    const stance_drop: Vec = stance_toe - stance_ankle;
    const stance_descent: f32 =
        @abs(degFromRad(asinRad(clamp(stance_drop[1] / length3(stance_drop), -1.0, 1.0))));

    report.print("\n  Geno, in metres: hips {d:.3} m up, thigh {d:.3}, shin {d:.3}, ankle-to-toe {d:.3}\n", .{
        hips[1],
        thigh,
        shin,
        foot,
    });
    report.print("  the ankle sits {d:.3} m up, its toe {d:.3} m up: the rest sole descends " ++
        "{d:.1} deg (bind), {d:.1} deg (stance)\n", .{ ankle[1], toe[1], descent, stance_descent });

    // Geno is a human-sized character: hips a little under a metre, a thigh and a shin of about
    // forty centimetres each.
    try expect(hips[1] > 0.7 and hips[1] < 1.0);
    try expect(thigh > 0.3 and thigh < 0.45);
    try expect(shin > 0.3 and shin < 0.45);
    // The ankle rides well above the floor, which is why a foot with no depth ends up hovering.
    try expect(ankle[1] > 0.06 and ankle[1] < 0.10);
    // And the anatomy this whole phase turns on, in both poses.
    try expect(descent > 15.0 and descent < 30.0);
    try expect(stance_descent > 15.0 and stance_descent < 30.0);

    // Both files describe the SAME skeleton: same bones, same offsets. Only the rotations differ - one
    // is the A-pose the mesh is bound in, the other a T-pose.
    try expect(bind.bones.len == stance.bones.len);
    var worst: f32 = 0.0;
    for (bind.bones, stance.bones) |a, b| {
        try expect(eql(u8, a.name, b.name));
        try expect(a.parent == b.parent);
        if (a.parent >= 0) {
            worst = @max(worst, length3(a.offset - b.offset));
        }
    }
    report.print("  bind and stance: {d} bones, identical hierarchy, offsets differ by at most {d:.4} m\n", .{
        bind.bones.len,
        worst,
    });
    try expect(worst < 0.002);
}

test "robot_geno: R2 - the robot's zero pose is Geno's bind pose, and a pose is a copy" {
    const gpa: Allocator = testing_allocator;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var stance: Posed = try readPose(gpa, stance_bvh.bytes());
    defer stance.deinit(gpa);
    const n: usize = bind.bones.len;

    const identity: []Quat = try gpa.alloc(Quat, n);
    defer gpa.free(identity);
    @memset(identity, qidentity());
    const positions: []Vec = try gpa.alloc(Vec, n);
    defer gpa.free(positions);
    const rotations: []Quat = try gpa.alloc(Quat, n);
    defer gpa.free(rotations);

    // 1. WHY NOT THE FILE'S OWN ZERO. Identity rest rotations and identity joints are exactly "every
    //    rotation at zero, every offset kept" - what a robot built from the bare offsets would call rest.
    //    Measured: both arms point straight up, and the foot is level (its tilt is the ankle's rotation).
    restForward(bind.bones, identity, bind.positions[0], identity, positions, rotations);
    const shoulder: usize = bind.find("LeftArm") orelse return error.NoShoulder;
    const elbow: usize = bind.find("LeftForeArm") orelse return error.NoElbow;
    const upper_arm: Vec = positions[elbow] - positions[shoulder];
    const arm_up: f32 = degFromRad(asinRad(clamp(upper_arm[1] / length3(upper_arm), -1.0, 1.0)));
    const zero_ankle: usize = bind.find("LeftFoot") orelse return error.NoAnkle;
    const zero_ball: usize = bind.find("LeftToeBase") orelse return error.NoBall;
    const zero_foot: Vec = positions[zero_ball] - positions[zero_ankle];
    const zero_slope: f32 = clamp(zero_foot[1] / length3(zero_foot), -1.0, 1.0);
    const zero_descent: f32 = @abs(degFromRad(asinRad(zero_slope)));

    // 2. THE DECLARATION HOLDS: on the bind pose's own rotations, identity joints ARE the bind pose,
    //    bone for bone. q = 0 is the pose the mesh is skinned in.
    restForward(bind.bones, bind.locals, bind.positions[0], identity, positions, rotations);
    var rest_place: f32 = 0.0;
    var rest_turn: f32 = 0.0;
    for (0..n) |i| {
        rest_place = @max(rest_place, length3(positions[i] - bind.positions[i]));
        rest_turn = @max(rest_turn, degreesApart(rotations[i], bind.rotations[i]));
    }

    // 3. A POSE IS A COPY: the stance, as joint rotations away from rest, rebuilt by the robot's own
    //    kinematics, lands on the stance - every bone, to float noise. This is R7's whole method, checked
    //    before any capture is copied with it.
    const joints: []Quat = try gpa.alloc(Quat, n);
    defer gpa.free(joints);
    for (joints, 0..) |*j, i| {
        j.* = jointFromLocal(bind.locals[i], stance.locals[i]);
    }
    restForward(bind.bones, bind.locals, stance.positions[0], joints, positions, rotations);
    var copy_place: f32 = 0.0;
    var copy_turn: f32 = 0.0;
    for (0..n) |i| {
        copy_place = @max(copy_place, length3(positions[i] - stance.positions[i]));
        copy_turn = @max(copy_turn, degreesApart(rotations[i], stance.rotations[i]));
    }

    // 4. THE ANATOMY CONSTANT, held to the measurement in the declared rest pose.
    const ankle: Vec = bind.at("LeftFoot") orelse return error.NoAnkle;
    const ball: Vec = bind.at("LeftToeBase") orelse return error.NoBall;
    const drop: Vec = ball - ankle;
    const descent: f32 = @abs(degFromRad(asinRad(clamp(drop[1] / length3(drop), -1.0, 1.0))));

    // The numbers first, so that a failure below always shows the evidence it failed on.
    report.print("\n  R2: at the file's zero the upper arm points {d:.0} deg above level and the foot descends " ++
        "{d:.1} deg;\n  identity joints = bind to {e:.1} m / {e:.1} deg; " ++
        "the stance copied = the stance to {e:.1} m / " ++
        "{e:.1} deg;\n  rest sole descent {d:.2} deg (constant {d:.1})\n", .{
        arm_up,
        zero_descent,
        rest_place,
        rest_turn,
        copy_place,
        copy_turn,
        descent,
        rest_sole_descent_deg,
    });
    // The file's zero: arms overhead, foot level - a poor middle, and the anatomy is in the rotations.
    try expect(arm_up > 80.0);
    try expect(zero_descent < 1.0);
    try expect(rest_place < 1.0e-6);
    try expect(rest_turn < 1.0e-2);
    try expect(copy_place < 1.0e-5);
    try expect(copy_turn < 1.0e-2);
    try expect(@abs(descent - rest_sole_descent_deg) < 0.05);
}

test "robot_geno: R3 - the sole plane, derived from Geno's own mesh" {
    const gpa: Allocator = testing_allocator;
    var mesh: Mesh = try readMesh(gpa, assets.geno_bin.bytes());
    defer mesh.deinit(gpa);
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);

    // The file, understood whole - `readMesh` has already asserted that every byte was accounted for.
    try expect(mesh.positions.len == 10_329);
    try expect(mesh.triangles.len == 18_660);
    try expect(mesh.joint_names.len == 75);

    // ONE FRAME FOR BOTH. Every joint the mesh names is a bone of our skeleton, and sits where our own
    // kinematics of the bind file put it. Without this, a sole measured on the mesh and an ankle
    // measured on the skeleton could disagree by an offset nobody would see.
    var worst: f32 = 0.0;
    for (mesh.joint_names, 0..) |name, j| {
        const ours: Vec = bind.at(name) orelse return error.MeshJointNotInSkeleton;
        worst = @max(worst, length3(ours - mesh.joint_bind_positions[j]));
    }
    try expect(worst < 1.0e-3);

    for ([_]Side{ .left, .right }) |side| {
        const sole: Sole = try solePlane(mesh, bind, side);
        report.print("  R3 {s}: sole at {d:.4} m, ankle {d:.4} m above it; {d} vertices touch, from {d:.3} m " ++
            "(heel) to {d:.3} m (toes) along the foot, the ball at {d:.3}\n", .{
            side.prefix(),
            sole.height,
            sole.ankle_height,
            sole.touching,
            sole.heel,
            sole.toe,
            sole.ball,
        });
        // The known answer: posed at bind, the lowest point is on the floor to 5 mm...
        try expect(@abs(sole.height) <= 0.005);
        // ...the HEEL touches (contact behind the ankle)...
        try expect(sole.heel < 0.0);
        // ...and so do the TOES (contact past the ball of the foot): the sole is flat, heel to toe.
        try expect(sole.toe > sole.ball);
        // The foot's depth: the ankle rides 8-9.5 cm above the sole, as a human's does.
        try expect(sole.ankle_height > 0.08 and sole.ankle_height < 0.095);
    }
    report.print("  mesh and skeleton share one frame: 75 joints, worst {e:.1} m apart\n", .{worst});
}

test "robot_geno: R5 - the volume sampler, on a box whose answer is known" {
    // THE METHOD FIRST, on something with an exact answer: a 0.3 x 0.5 x 0.2 m box, deliberately NOT at
    // the origin, so that a mistake in moving the moments to the centre cannot hide. Uniform density:
    // volume abc, mass density * abc, and about its centre I_xx = m (b^2 + c^2) / 12 and so on.
    const gpa: Allocator = testing_allocator;
    const size: [3]f32 = .{ 0.3, 0.5, 0.2 };
    const middle: Vec = vec(0.1, 0.4, -0.05);
    var corners: [8]Vec = undefined;
    for (0..8) |k| {
        const sx: f32 = if (k & 1 == 0) -0.5 else 0.5;
        const sy: f32 = if (k & 2 == 0) -0.5 else 0.5;
        const sz: f32 = if (k & 4 == 0) -0.5 else 0.5;
        corners[k] = middle + vec(sx * size[0], sy * size[1], sz * size[2]);
    }
    // Twelve triangles, two to a face; their winding is irrelevant to the sampler, so it is not fussed.
    var triangles: [12][3]u16 = .{
        .{ 0, 1, 3 }, .{ 0, 3, 2 }, .{ 4, 5, 7 }, .{ 4, 7, 6 }, // z = -c/2, z = +c/2
        .{ 0, 1, 5 }, .{ 0, 5, 4 }, .{ 2, 3, 7 }, .{ 2, 7, 6 }, // y = -b/2 (bottom), y = +b/2 (top)
        .{ 0, 2, 6 }, .{ 0, 6, 4 }, .{ 1, 3, 7 }, .{ 1, 7, 5 }, // x = -a/2, x = +a/2
    };
    var joints: [8][4]u8 = @splat(.{ 0, 0, 0, 0 });
    var weights: [8][4]f32 = @splat(.{ 1, 0, 0, 0 });
    var name: [3]u8 = "Box".*;
    var names: [1][]u8 = .{&name};
    var parents: [1]i32 = .{-1};
    var bind_positions: [1]Vec = .{middle};
    const box: Mesh = .{
        .positions = &corners,
        .joints = &joints,
        .weights = &weights,
        .triangles = &triangles,
        .joint_names = &names,
        .joint_parents = &parents,
        .joint_bind_positions = &bind_positions,
    };
    var sampled: BodyVolume = try measureVolume(gpa, box, volume_step, .skin_weights);
    defer sampled.deinit(gpa);
    const share: Share = sampled.whole();
    const m: f32 = density * size[0] * size[1] * size[2];
    const expected: [3]f32 = .{
        m * (size[1] * size[1] + size[2] * size[2]) / 12.0,
        m * (size[0] * size[0] + size[2] * size[2]) / 12.0,
        m * (size[0] * size[0] + size[1] * size[1]) / 12.0,
    };
    const got: [3][3]f32 = share.inertia();
    report.print("\n  R5 box: mass {d:.3} kg (exact {d:.3}), centre off by {e:.1} m, " ++
        "inertia {d:.4} {d:.4} {d:.4} " ++
        "(exact {d:.4} {d:.4} {d:.4}), odd columns {d}\n", .{
        share.mass(),
        m,
        length3(share.centre() - middle),
        got[0][0],
        got[1][1],
        got[2][2],
        expected[0],
        expected[1],
        expected[2],
        sampled.odd_columns,
    });
    try expect(sampled.odd_columns == 0);
    try expect(@abs(share.mass() / m - 1.0) < 0.01);
    try expect(length3(share.centre() - middle) < 1.0e-3);
    for (0..3) |i| {
        try expect(@abs(got[i][i] / expected[i] - 1.0) < 0.02);
        for (0..3) |j| {
            if (i != j) {
                // A box on its axes has no products of inertia.
                try expect(@abs(got[i][j]) < 1.0e-3 * expected[0]);
            }
        }
    }
}

/// A body segment as the anthropometry tables cut it, and what fraction of the body's mass two of the
/// most used tables give it: de Leva (1996, adult male) and Dempster (1955, as tabulated by Winter).
/// They disagree by more than 20 % on the thigh and the trunk - they cut the hip in different places -
/// so a segment is judged against the nearer of the two.
const Segment = struct {
    name: []const u8,
    /// Where the segment starts, by bone name: every mesh joint belongs to the first of these found
    /// walking up its parents, so fingers join the hand and helper joints the limb they sit on.
    roots: []const []const u8,
    de_leva: f32,
    dempster: f32,
};

const anthropometry = [_]Segment{
    .{ .name = "head and neck", .roots = &.{ "Head", "Neck" }, .de_leva = 0.0694, .dempster = 0.081 },
    .{
        .name = "trunk",
        .roots = &.{ "Hips", "Spine", "Spine1", "Spine2", "Spine3", "LeftShoulder", "RightShoulder" },
        .de_leva = 0.4346,
        .dempster = 0.497,
    },
    .{ .name = "upper arm", .roots = &.{"LeftArm"}, .de_leva = 0.0271, .dempster = 0.028 },
    .{ .name = "forearm", .roots = &.{"LeftForeArm"}, .de_leva = 0.0162, .dempster = 0.016 },
    .{ .name = "hand", .roots = &.{"LeftHand"}, .de_leva = 0.0061, .dempster = 0.006 },
    .{ .name = "thigh", .roots = &.{"LeftUpLeg"}, .de_leva = 0.1416, .dempster = 0.100 },
    .{ .name = "shank", .roots = &.{"LeftLeg"}, .de_leva = 0.0433, .dempster = 0.0465 },
    .{ .name = "foot", .roots = &.{ "LeftFoot", "LeftToeBase" }, .de_leva = 0.0137, .dempster = 0.0145 },
};

/// The right side's segment roots: named so that walking up from a right-hand finger stops at the
/// right hand rather than running on into the trunk.
const right_roots = [_][]const u8{
    "RightArm", "RightForeArm", "RightHand", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
};

/// The first bone at or above mesh joint `j` that starts a segment, by name - or null for none.
fn segmentRoot(mesh: Mesh, j: usize) ?[]const u8 {
    var at: i32 = @intCast(j);
    while (at >= 0) : (at = mesh.joint_parents[@intCast(at)]) {
        const name: []const u8 = mesh.joint_names[@intCast(at)];
        for (anthropometry) |segment| {
            for (segment.roots) |root| {
                if (eql(u8, name, root)) {
                    return root;
                }
            }
        }
        for (right_roots) |root| {
            if (eql(u8, name, root)) {
                return root;
            }
        }
    }
    return null;
}

/// One of the tables' segments, as a measured body weighs it: every share whose segment root is one of
/// the segment's roots, merged.
fn segmentShare(mesh: Mesh, body: BodyVolume, segment: Segment) Share {
    var share: Share = .{};
    for (body.shares, 0..) |joint_share, j| {
        const root: []const u8 = segmentRoot(mesh, j) orelse continue;
        for (segment.roots) |wanted| {
            if (eql(u8, root, wanted)) {
                share.merge(joint_share);
            }
        }
    }
    return share;
}

/// Group a measured body's shares into the tables' segments and compare: prints each segment's share of
/// the mass against de Leva and Dempster, checks that every segment's inertia is physically possible, and
/// says which segments land beyond 20 % of BOTH tables.
fn compareWithTables(mesh: Mesh, body: BodyVolume, total: f32) ![anthropometry.len]bool {
    var beyond: [anthropometry.len]bool = @splat(false);
    for (anthropometry, 0..) |segment, index| {
        var share: Share = .{};
        for (body.shares, 0..) |joint_share, j| {
            const root: []const u8 = segmentRoot(mesh, j) orelse continue;
            for (segment.roots) |wanted| {
                if (eql(u8, root, wanted)) {
                    share.merge(joint_share);
                }
            }
        }
        const fraction: f32 = share.mass() / total;
        const off_de_leva: f32 = fraction / segment.de_leva - 1.0;
        const off_dempster: f32 = fraction / segment.dempster - 1.0;
        const near: bool = @abs(off_de_leva) <= 0.2 or @abs(off_dempster) <= 0.2;
        const inertia: [3][3]f32 = share.inertia();
        // Any real body's inertia obeys the triangle inequality on its diagonal, in any axes:
        // I_xx + I_yy - I_zz is twice the integral of z^2 dm, which cannot be negative.
        const realisable: bool = inertia[0][0] + inertia[1][1] >= inertia[2][2] and
            inertia[1][1] + inertia[2][2] >= inertia[0][0] and inertia[2][2] + inertia[0][0] >= inertia[1][1] and
            inertia[0][0] > 0.0 and inertia[1][1] > 0.0 and inertia[2][2] > 0.0;
        report.print("  {s:<14} {d:6.2} kg = {d:5.2} % (de Leva {d:5.2}, {d:4.0} %; " ++
            "Dempster {d:5.2}, {d:4.0} %){s}\n", .{
            segment.name,
            share.mass(),
            fraction * 100.0,
            segment.de_leva * 100.0,
            off_de_leva * 100.0,
            segment.dempster * 100.0,
            off_dempster * 100.0,
            if (near) "" else "   <-- beyond 20 % of both",
        });
        beyond[index] = !near;
        try expect(realisable);
    }
    return beyond;
}

test "robot_geno: R5 - Geno's mass and inertia, from its own volume" {
    const gpa: Allocator = testing_allocator;
    var mesh: Mesh = try readMesh(gpa, assets.geno_bin.bytes());
    defer mesh.deinit(gpa);
    var body: BodyVolume = try measureVolume(gpa, mesh, volume_step, .skin_weights);
    defer body.deinit(gpa);

    const whole: Share = body.whole();
    var low: f32 = 1.0e9;
    var high: f32 = -1.0e9;
    for (mesh.positions) |p| {
        low = @min(low, p[1]);
        high = @max(high, p[1]);
    }
    const height: f32 = high - low;
    const total: f32 = whole.mass();
    report.print("\n  R5 Geno: {d:.3} m tall, {d:.1} litres, {d:.1} kg at {d:.0} kg/m^3 (BMI {d:.1}); " ++
        "{d} columns, {d} odd\n", .{
        height,
        whole.volume * 1000.0,
        total,
        density,
        total / (height * height),
        body.columns_hit,
        body.odd_columns,
    });

    const beyond: [anthropometry.len]bool = try compareWithTables(mesh, body, total);
    // THE KNOWN ANSWER, as far as it holds: about 70 kg at Geno's height (60 - a lean build), and the
    // skin closed well enough that almost no column had to drop a crossing (none did).
    try expect(total > 56.0 and total < 84.0);
    try expect(_f32(body.odd_columns) < 0.02 * _f32(body.columns_hit));
    // Six of the eight segments land within 20 % of a published table. The UPPER ARM and the FOOT come
    // out 30-45 % heavier than both - and the R5b test shows it is not the partition: cut at the joints
    // the tables' own way, they weigh the same. It is Geno's build. Pinned here exactly, so a NEW
    // deviation fails this test.
    for (anthropometry, beyond) |segment, off| {
        const expected_off: bool = eql(u8, segment.name, "upper arm") or eql(u8, segment.name, "foot");
        try expect(off == expected_off);
    }
}

test "robot_geno: R5b - cut the tables' way, and what it shows about Geno's build" {
    const gpa: Allocator = testing_allocator;
    var mesh: Mesh = try readMesh(gpa, assets.geno_bin.bytes());
    defer mesh.deinit(gpa);
    var by_skin: BodyVolume = try measureVolume(gpa, mesh, volume_step, .skin_weights);
    defer by_skin.deinit(gpa);
    var by_planes: BodyVolume = try measureVolume(gpa, mesh, volume_step, .joint_planes);
    defer by_planes.deinit(gpa);

    // The planes only move flesh from one body to its neighbour: the body as a whole cannot change.
    const total: f32 = by_planes.whole().mass();
    try expect(@abs(by_planes.whole().volume - by_skin.whole().volume) < 1.0e-9);
    // Every sample now sits on a BODY - no finger or helper joint keeps a share of its own.
    for (by_planes.shares, 0..) |share, j| {
        if (!isBody(mesh.joint_names[j])) {
            try expect(share.volume == 0.0);
        }
    }

    report.print("\n  R5b, cut at the joints ({d:.1} kg):\n", .{total});
    const beyond: [anthropometry.len]bool = try compareWithTables(mesh, by_planes, total);
    // THE FINDING. Cut the tables' own way, six of the eight segments land within 20 % of a table - and
    // the two that do not are the SAME two as with the skin weights, at nearly the same weight. However
    // the body is cut at the joints, then, those two stay heavy: the partition is not the cause. Geno's
    // upper arms and feet ARE heavier, as a share of the body, than the adults the tables measured - a
    // stylised character's build - and the robot keeps Geno's body, because the robot is meant to BE Geno.
    for (anthropometry, beyond) |segment, off| {
        const expected_off: bool = eql(u8, segment.name, "upper arm") or eql(u8, segment.name, "foot");
        try expect(off == expected_off);
    }
    for (anthropometry) |segment| {
        const heavy: bool = eql(u8, segment.name, "upper arm") or eql(u8, segment.name, "foot");
        if (!heavy) {
            continue;
        }
        const by_weights: f32 = segmentShare(mesh, by_skin, segment).mass();
        const by_cuts: f32 = segmentShare(mesh, by_planes, segment).mass();
        report.print("  {s}: {d:.2} kg by the skin weights, {d:.2} kg cut at the joints\n", .{
            segment.name,
            by_weights,
            by_cuts,
        });
        try expect(@abs(by_cuts / by_weights - 1.0) < 0.05);
    }
}

/// The angle between two turns, in radians - from the turn between them, whose half-angle's sine is its axis part's
/// length: accurate where the angle is small, as an arccosine of their dot product is not.
fn angleBetweenTurns(a: Quat, b: Quat) f32 {
    const between: Quat = qmul(conjugate(a), b);
    const axis_length: f32 = length3(between);
    return 2.0 * atan2Rad(axis_length, @abs(between[3]));
}

/// The angle between two directions, in radians - from their cross and dot products, accurate at every angle.
fn angleBetweenDirections(a: Vec, b: Vec) f32 {
    return atan2Rad(length3(cross(a, b)), dot3(a, b));
}

/// Every joint's world turn and place, from its local ones (`captureFrame`): the root's its own; a child's turn its
/// parent's composed with its own, and its place its parent's plus its own turned by its parent's world turn.
fn captureWorldPose(
    capture: codecs.bvh.Data,
    places: []const Vec,
    turns: []const Quat,
    world_places: []Vec,
    world_turns: []Quat,
) void {
    for (capture.joints, places, turns, 0..) |joint, place, turn, j| {
        if (joint.parent < 0) {
            world_places[j] = place;
            world_turns[j] = turn;
            continue;
        }
        const parent: usize = @intCast(joint.parent);
        world_places[j] = world_places[parent] + rotate(world_turns[parent], place);
        world_turns[j] = qmul(world_turns[parent], turn);
    }
}

test "robot_geno: a capture mirrored - twice the original, and every bone where its partner's pointed, mirrored" {
    // The four clips on Geno's own skeleton, each mirrored (`mirrorCapture`) and mirrored again, against Geno's model
    // as the task loads it, whose bodies give the bones (`restBone`). Over every frame and joint, within bars set
    // from this measurement - the worst found: turns 1.2e-5 rad and places 6e-8 m twice; places 5e-6 m and bones
    // 6.8e-6 rad once, the world's places rounded through a chain of turns:
    //   - mirrored twice, each turn and local place the original's;
    //   - mirrored once, each joint's world place its partner's mirrored, and each body's rest bone - in the mirrored
    //     world - where its partner's pointed, mirrored.
    // The corrections are what makes the bones so: left out, each the identity, they point degrees off - the hands
    // most, by the 4.9 degrees their capsules lie off each other's mirror image.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer document.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{});
    defer imported.deinit();
    const asset_rows = [_]assets.Asset{
        assets.walk,
        assets.run,
        assets.dance1,
        assets.fall_and_get_up,
    };
    var worst_twice_turn: f32 = 0;
    var worst_twice_place: f32 = 0;
    var worst_place: f32 = 0;
    var worst_bone: f32 = 0;
    var worst_bone_uncorrected: f32 = 0;
    var worst_bone_uncorrected_joint: []const u8 = "";
    for (asset_rows) |asset_row| {
        const bytes: []const u8 = asset_row.bytes();
        var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, bytes);
        defer capture.deinit();
        var mirror: CaptureMirror = try .init(gpa, capture, &imported);
        defer mirror.deinit(gpa);
        var mirrored: codecs.bvh.Data = try mirrorCapture(gpa, capture, mirror);
        defer mirrored.deinit();
        var twice: codecs.bvh.Data = try mirrorCapture(gpa, mirrored, mirror);
        defer twice.deinit();
        var uncorrected_mirror: CaptureMirror = try .init(gpa, capture, &imported);
        defer uncorrected_mirror.deinit(gpa);
        @memset(uncorrected_mirror.corrections, qidentity());
        var uncorrected: codecs.bvh.Data = try mirrorCapture(gpa, capture, uncorrected_mirror);
        defer uncorrected.deinit();

        const joint_count: usize = capture.joints.len;
        const bones: []?Vec = try gpa.alloc(?Vec, joint_count);
        defer gpa.free(bones);
        for (capture.joints, bones) |joint, *bone| {
            bone.* = restBone(&imported, joint.name);
        }
        // Per frame: the original, mirrored, twice, uncorrected - local places and turns, then world ones.
        const Frame = struct { places: []Vec, turns: []Quat, world_places: []Vec, world_turns: []Quat };
        var frames: [4]Frame = undefined;
        for (&frames) |*frame| {
            frame.places = try gpa.alloc(Vec, joint_count);
            frame.turns = try gpa.alloc(Quat, joint_count);
            frame.world_places = try gpa.alloc(Vec, joint_count);
            frame.world_turns = try gpa.alloc(Quat, joint_count);
        }
        defer for (frames) |frame| {
            gpa.free(frame.places);
            gpa.free(frame.turns);
            gpa.free(frame.world_places);
            gpa.free(frame.world_turns);
        };
        const captures = [4]codecs.bvh.Data{ capture, mirrored, twice, uncorrected };
        for (0..capture.frame_count) |frame_index| {
            for (captures, &frames) |source, frame| {
                captureFrame(source, frame_index, frame.places, frame.turns);
                captureWorldPose(source, frame.places, frame.turns, frame.world_places, frame.world_turns);
            }
            const original: Frame = frames[0];
            for (0..joint_count) |j| {
                // Twice: the original.
                worst_twice_turn = @max(worst_twice_turn, angleBetweenTurns(original.turns[j], frames[2].turns[j]));
                worst_twice_place = @max(worst_twice_place, length3(original.places[j] - frames[2].places[j]));
                // Once: each joint where its partner was, mirrored.
                const partner_place: Vec = original.world_places[mirror.partners[j]];
                worst_place = @max(worst_place, length3(frames[1].world_places[j] - reflectedPlace(partner_place)));
                // Once: each bone where its partner's pointed, mirrored.
                const bone: Vec = bones[j] orelse continue;
                const partner: usize = mirror.partners[j];
                const partner_bone: Vec = bones[partner].?;
                const partner_pointed: Vec = reflectedPlace(rotate(original.world_turns[partner], partner_bone));
                const pointed: Vec = rotate(frames[1].world_turns[j], bone);
                const pointed_uncorrected: Vec = rotate(frames[3].world_turns[j], bone);
                worst_bone = @max(worst_bone, angleBetweenDirections(pointed, partner_pointed));
                const uncorrected_angle: f32 = angleBetweenDirections(pointed_uncorrected, partner_pointed);
                if (uncorrected_angle > worst_bone_uncorrected) {
                    worst_bone_uncorrected = uncorrected_angle;
                    worst_bone_uncorrected_joint = imported.names[imported.bodyIndex(capture.joints[j].name).?];
                }
            }
        }
    }
    report.print("\n  mirrored twice against the original: turns within {e:.2} rad, places within {e:.2} m\n", .{
        worst_twice_turn,
        worst_twice_place,
    });
    report.print("  mirrored once, against the partners mirrored: places within {e:.2} m, bones within {e:.2} rad; " ++
        "uncorrected, bones {d:.2} degrees off ({s})\n", .{
        worst_place,
        worst_bone,
        degFromRad(worst_bone_uncorrected),
        worst_bone_uncorrected_joint,
    });
    const twice_turn_bar: f32 = 5.0e-5;
    const twice_place_bar: f32 = 1.0e-6;
    const world_place_bar: f32 = 5.0e-5;
    const bone_bar: f32 = 5.0e-5;
    try expect(worst_twice_turn < twice_turn_bar);
    try expect(worst_twice_place < twice_place_bar);
    try expect(worst_place < world_place_bar);
    try expect(worst_bone < bone_bar);
    try expect(degFromRad(worst_bone_uncorrected) > 4.0);
}

/// A small skeleton for the mirror's known answers: a torso with a paw on each side, ten centimetres out along x,
/// each with a tip ten centimetres further. One frame: the torso at (30, 100, 5) cm, unturned; the left paw turned
/// 60 degrees about y, the right paw at rest. Each paw's rotation channels, and the right paw's parent, let a test
/// spoil its symmetry.
fn pawsCapture(
    gpa: Allocator,
    left_paw_channels: []const u8,
    right_paw_channels: []const u8,
    right_paw_parent: []const u8,
) !codecs.bvh.Data {
    const right_paw_under_left: bool = eql(u8, right_paw_parent, "LeftPaw");
    var right_paw_text: ArrayList(u8) = .empty;
    defer right_paw_text.deinit(gpa);
    try right_paw_text.print(gpa,
        \\  JOINT RightPaw
        \\  {{
        \\    OFFSET -10 0 0
        \\    CHANNELS 3 {s}
        \\    End Site
        \\    {{
        \\      OFFSET -10 0 0
        \\    }}
        \\  }}
        \\
    , .{right_paw_channels});
    const right_paw: []const u8 = right_paw_text.items;
    var text: ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    try text.appendSlice(gpa,
        \\HIERARCHY
        \\ROOT Torso
        \\{
        \\  OFFSET 0 0 0
        \\  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
        \\  JOINT LeftPaw
        \\  {
        \\    OFFSET 10 0 0
        \\
    );
    try text.print(gpa, "    CHANNELS 3 {s}\n", .{left_paw_channels});
    try text.appendSlice(gpa,
        \\    End Site
        \\    {
        \\      OFFSET 10 0 0
        \\    }
        \\
    );
    if (right_paw_under_left) {
        try text.appendSlice(gpa, right_paw);
    }
    try text.appendSlice(gpa, "  }\n");
    if (!right_paw_under_left) {
        try text.appendSlice(gpa, right_paw);
    }
    try text.appendSlice(gpa,
        \\}
        \\MOTION
        \\Frames: 1
        \\Frame Time: 0.0333333
        \\30 100 5 0 0 0 0 60 0 0 0 0
        \\
    );
    return codecs.bvh.parse(gpa, text.items, null);
}

test "robot_geno: the mirror's known answer - a paw turned back, mirrored; and the skeletons it refuses" {
    // A torso with two paws (`pawsCapture`), the left turned 60 degrees about the vertical, so it points back and out.
    // Mirrored, worked by hand: the torso at (-30, 100, 5) cm; the left paw takes the right's rest; the right paw takes
    // the left's turn reflected - the same angle about the vertical, the other way, -60 degrees - so it points back and
    // out on its own side. No correction: no body of Geno's is named so, and the paws are mirror images. Then four
    // skeletons spoilt one way each, refused by name: a paw with no partner, partners with different channels, a
    // rotation order the mirror cannot write back, and a hierarchy that does not mirror itself.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer document.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{});
    defer imported.deinit();
    const zyx: []const u8 = "Zrotation Yrotation Xrotation";

    var paws: codecs.bvh.Data = try pawsCapture(gpa, zyx, zyx, "Torso");
    defer paws.deinit();
    var mirror: CaptureMirror = try .init(gpa, paws, &imported);
    defer mirror.deinit(gpa);
    for (mirror.corrections) |correction| {
        try expect(eql(f32, &@as([4]f32, correction), &@as([4]f32, qidentity())));
    }
    var mirrored: codecs.bvh.Data = try mirrorCapture(gpa, paws, mirror);
    defer mirrored.deinit();
    const expected_row = [_]f32{ -30, 100, 5, 0, 0, 0, 0, 0, 0, 0, -60, 0 };
    for (expected_row, mirrored.frame(0)) |expected, found| {
        try expectApproxEqAbs(expected, found, 1.0e-4);
    }

    // Refused.
    var unpaired_text: ArrayList(u8) = .empty;
    defer unpaired_text.deinit(gpa);
    try unpaired_text.appendSlice(gpa,
        \\HIERARCHY
        \\ROOT Torso
        \\{
        \\  OFFSET 0 0 0
        \\  CHANNELS 3 Zrotation Yrotation Xrotation
        \\  JOINT LeftPaw
        \\  {
        \\    OFFSET 10 0 0
        \\    CHANNELS 3 Zrotation Yrotation Xrotation
        \\    End Site
        \\    {
        \\      OFFSET 10 0 0
        \\    }
        \\  }
        \\}
        \\MOTION
        \\Frames: 1
        \\Frame Time: 0.0333333
        \\0 0 0 0 0 0
        \\
    );
    var unpaired: codecs.bvh.Data = try codecs.bvh.parse(gpa, unpaired_text.items, null);
    defer unpaired.deinit();
    try expectError(error.MirrorPartnerMissing, CaptureMirror.init(gpa, unpaired, &imported));
    const xyz: []const u8 = "Xrotation Yrotation Zrotation";
    const yxz: []const u8 = "Yrotation Xrotation Zrotation";
    const Spoilt = struct { left: []const u8, right: []const u8, right_paw_parent: []const u8, refusal: anyerror };
    const spoilt_skeletons = [_]Spoilt{
        .{ .left = yxz, .right = zyx, .right_paw_parent = "Torso", .refusal = error.MirrorChannelsDiffer },
        .{ .left = xyz, .right = xyz, .right_paw_parent = "Torso", .refusal = error.MirrorRotationOrder },
        .{ .left = zyx, .right = zyx, .right_paw_parent = "LeftPaw", .refusal = error.MirrorHierarchyAsymmetric },
    };
    for (spoilt_skeletons) |spoilt| {
        var spoilt_capture: codecs.bvh.Data =
            try pawsCapture(gpa, spoilt.left, spoilt.right, spoilt.right_paw_parent);
        defer spoilt_capture.deinit();
        try expectError(spoilt.refusal, CaptureMirror.init(gpa, spoilt_capture, &imported));
    }
}

/// An angle in degrees from its cosine, for a report.
fn acosDegrees(cosine: f32) f32 {
    const bounded: f32 = clamp(cosine, -1.0, 1.0);
    return acosRad(bounded) * 180.0 / pi;
}

test "robot_geno: Geno's action has a mirror - twice is nothing, M a moves him as his image, a code reads a side" {
    // THE ACTION's MIRROR ON GENO (`rbt.ActionMirror`), whose joints are balls and who faces -y at rest: his
    // left-right axis is the world's x. With a stiffness per limb after the joints' numbers, as a night's tracker
    // acts. What must hold, for a way's code to read a side from his noise:
    //   - the mirror builds. His pose at rest is a capture's and no mirror image of itself; with every ball turned
    //     back to its parent's frame he is one, and there every body has its partner and every ball's three axes
    //     are read whole on its partner's;
    //   - M M a = a, and M keeps an action's length;
    //   - under M a each body's frame is the mirror image of its partner's under a, exactly, and his bodies stand
    //     within his bones' own asymmetry of their images; under a itself the frames are far from it;
    //   - the code's four directions build on it (`robot_track.WayCodeDirections`), the mirror image of a noise
    //     reads the opposite side, the same kind, frame and speed, and a noise with no part along the limbs'
    //     stiffnesses reads the same code: the directions lie in the joints' offsets alone.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer document.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, physicsOptions());
    defer imported.deinit();
    const m: *const rbt.Model = &imported.model;
    const rest_facing: Vec = tracking_task.rest_facing;
    var mirror: rbt.ActionMirror = try .init(gpa, m, .{ .rest_facing = rest_facing, .limb_stiffness = true });
    defer mirror.deinit(gpa);
    const joint_actions: usize = rbt.actionSize(m);
    const width: usize = joint_actions + m.limb_count;
    try expectEqual(width, mirror.width);
    var generator: Random.DefaultPrng = .init(31);
    const random: Random = generator.random();
    const action: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(action);
    const image: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(image);
    const image_of_image: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(image_of_image);
    for (action) |*number| {
        number.* = 0.5 * random.floatNorm(f32);
    }
    mirror.apply(action, image);
    mirror.apply(image, image_of_image);
    var length_squared: f32 = 0;
    var image_length_squared: f32 = 0;
    var worst_return: f32 = 0;
    for (action, image, image_of_image) |number, image_number, returned| {
        worst_return = @max(worst_return, @abs(returned - number));
        length_squared += number * number;
        image_length_squared += image_number * image_number;
    }
    const action_scale: f32 = 0.6;
    const joints: []const f32 = action[0..joint_actions];
    const image_joints: []const f32 = image[0..joint_actions];
    const mirrored_gap: rbt.ActionMirror.ImageGap = try mirror.imageGap(gpa, m, joints, image_joints, action_scale);
    const unmirrored_gap: rbt.ActionMirror.ImageGap = try mirror.imageGap(gpa, m, joints, joints, action_scale);
    report.print("\n  Geno's action mirror: {d} numbers; twice, off by {e:.2} at worst; lengths {d:.4} and {d:.4}; " ++
        "under M a his frames {e:.2} from their images (the sine of the angle) and his bodies {d:.4} m; under a " ++
        "itself {d:.3} and {d:.3} m\n", .{
        width,
        worst_return,
        @sqrt(length_squared),
        @sqrt(image_length_squared),
        mirrored_gap.turn,
        mirrored_gap.place,
        unmirrored_gap.turn,
        unmirrored_gap.place,
    });
    try expect(worst_return < 1.0e-4);
    try expectApproxEqAbs(@sqrt(length_squared), @sqrt(image_length_squared), 1.0e-3 * @sqrt(length_squared));
    // His joints mirror exactly; his places as far as his measured bones differ from side to side, a few centimetres
    // at a hand.
    try expect(mirrored_gap.turn < 1.0e-3);
    try expect(mirrored_gap.place < 0.05);
    try expect(unmirrored_gap.turn > 0.05);
    // A way's code on his noise: the image of a noise reads the other side, and the rest alike.
    const coded: robot_track.CodedWays = .{};
    var directions: robot_track.WayCodeDirections = try .init(gpa, mirror, coded.directions_seed);
    defer directions.deinit(gpa);
    const code: robot_track.WayCode = directions.read(action);
    const image_code: robot_track.WayCode = directions.read(image);
    try expectApproxEqAbs(-code.side, image_code.side, 1.0e-3);
    try expectApproxEqAbs(code.kind, image_code.kind, 1.0e-3);
    try expectApproxEqAbs(code.frame, image_code.frame, 1.0e-3);
    try expectApproxEqAbs(code.speed, image_code.speed, 1.0e-3);
    // The directions lie in the joints' offsets alone: the same noise with nothing along the limbs' stiffnesses - as
    // a planner's candidates are drawn - reads the same code.
    const offsets_alone: []f32 = try gpa.dupe(f32, action);
    defer gpa.free(offsets_alone);
    @memset(offsets_alone[joint_actions..], 0);
    const offsets_code: robot_track.WayCode = directions.read(offsets_alone);
    try expectApproxEqAbs(code.side, offsets_code.side, 1.0e-6);
    try expectApproxEqAbs(code.kind, offsets_code.kind, 1.0e-6);
    try expectApproxEqAbs(code.frame, offsets_code.frame, 1.0e-6);
    try expectApproxEqAbs(code.speed, offsets_code.speed, 1.0e-6);
}

test "robot_geno: each kind of feature's own pace on the minute - the decisions its change takes to cover its spread" {
    // A MEASUREMENT: its table, printed under `-Dtest-report`, is its product. Over every frame of the minute's four
    // clips, posed as the fleet poses a reference, each of the features a world model reads (`robot_track.local`)
    // has a SPREAD - its standard deviation over the motion - and a spread of its CHANGE over one decision, two
    // frames at 30 decisions a second. Their ratio is the feature's OWN PACE in decisions,
    //
    //     K = spread / change's spread            how many decisions of its typical change cover its spread
    //
    // the K at which a projection of that feature - where it is heading, K decisions on - has its two parts, the
    // state and K times its change, of one size (`robot_track_resident.WorldOutput.projected_at_own_pace`). The
    // table is by kind of feature: the quartiles of K over that kind's features, those that never move left out.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer document.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, physicsOptions());
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    const asset_rows = [_]assets.Asset{
        assets.geno_dance,
        assets.geno_getup,
        assets.geno_walk,
        assets.geno_run,
    };
    const feature_count: usize = robot_track.localSize(m.body_count);
    const root: usize = robot_track.rootBody(m);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    var state: robot_track.State = try .init(gpa, m.body_count);
    defer state.deinit(gpa);
    const now: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(now);
    const a_decision_on: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(a_decision_on);
    // Each feature's sums over the frames: of itself and its square, of its change and its square.
    const FeatureSums = struct { value: f64 = 0, value_squared: f64 = 0, change: f64 = 0, change_squared: f64 = 0 };
    const sums: []FeatureSums = try gpa.alloc(FeatureSums, feature_count);
    defer gpa.free(sums);
    @memset(sums, .{});
    const frames_a_decision: usize = 2;
    var frame_pairs: f64 = 0;
    for (asset_rows) |asset_row| {
        const bytes: []const u8 = asset_row.bytes();
        var clip: dance.Clip = try .fromBytes(gpa, bytes);
        defer clip.deinit();
        // Frame 0 has no frame before it to take its velocities from.
        for (1..clip.frame_count - frames_a_decision) |frame| {
            robot_track.resetToFrame(m, &data, &clip, frame);
            robot_track.stateOf(m, &data, &state);
            robot_track.local(state, root, now);
            robot_track.resetToFrame(m, &data, &clip, frame + frames_a_decision);
            robot_track.stateOf(m, &data, &state);
            robot_track.local(state, root, a_decision_on);
            for (sums, now, a_decision_on) |*feature_sums, value, next_value| {
                const change: f64 = @as(f64, next_value) - @as(f64, value);
                feature_sums.value += value;
                feature_sums.value_squared += @as(f64, value) * @as(f64, value);
                feature_sums.change += change;
                feature_sums.change_squared += change * change;
            }
            frame_pairs += 1;
        }
    }
    // Each kind's features' own paces, sorted for their quartiles.
    const kind_count: usize = @typeInfo(rbt.LocalFeatureKind).@"enum".field_names.len;
    var paces_by_kind: [kind_count]ArrayList(f32) = @splat(.empty);
    defer for (&paces_by_kind) |*paces| {
        paces.deinit(gpa);
    };
    const local_layout: rbt.LocalLayout = .of(@intCast(m.body_count));
    const least_spread: f64 = 1.0e-6;
    for (sums, 0..) |feature_sums, feature| {
        const mean: f64 = feature_sums.value / frame_pairs;
        const variance: f64 = @max(feature_sums.value_squared / frame_pairs - mean * mean, 0);
        const change_mean: f64 = feature_sums.change / frame_pairs;
        const change_variance: f64 = @max(feature_sums.change_squared / frame_pairs - change_mean * change_mean, 0);
        const spread: f64 = @sqrt(variance);
        const change_spread: f64 = @sqrt(change_variance);
        const never_moves: bool = spread < least_spread or change_spread < least_spread;
        if (never_moves) {
            continue;
        }
        const place: rbt.LocalFeaturePlace = local_layout.placeOf(@intCast(feature));
        const own_pace: f32 = @floatCast(spread / change_spread);
        try paces_by_kind[@backingInt(place.kind)].append(gpa, own_pace);
    }
    report.print("\n  each kind of feature's own pace on the minute, in decisions (K = spread / change's spread), " ++
        "over {d:.0} pairs of frames:\n    kind                features   quartile   median   quartile\n", .{
        frame_pairs,
    });
    for (&paces_by_kind, 0..) |*paces, kind_index| {
        const kind: rbt.LocalFeatureKind = @fromBackingInt(@intCast(kind_index));
        const sorted: []f32 = paces.items;
        if (sorted.len == 0) {
            continue;
        }
        sortSlice(f32, sorted, {}, std.sort.asc(f32));
        const lower: f32 = sorted[sorted.len / 4];
        const median: f32 = sorted[sorted.len / 2];
        const upper: f32 = sorted[(3 * sorted.len) / 4];
        report.print("    {s:<18}  {d:>8}   {d:>8.1}   {d:>6.1}   {d:>8.1}\n", .{
            @tagName(kind),
            sorted.len,
            lower,
            median,
            upper,
        });
    }
}

test "robot_geno: Geno stands up along his hips' y, his metres are 1.1 of the G1's, and the training falls in them" {
    // SuperMimic reads its fall's tilt along its G1 pelvis's z, the pelvis's up. Geno's hips have the capture's frame,
    // up along their y: the fleet's root up axis (`rbt.rootUpAxis`, from the hips' rest rotation) is the hips' y within
    // 3 degrees, and Geno standing reads upright along it - the reference's uprightness at the dance's first frame
    // over 0.95. His metres (`rbt.metresScale`): the hips' median height over the minute's four clips, about 0.85 m,
    // over the G1's 0.76 m - so SuperMimic's 0.25 m fall is about 0.28 m of Geno's. His facing, -y at rest: the run
    // travels along his heading. And the fleets' terminations: his own task's limits kept as written, and a training
    // task's SuperMimic's fall in his metres (`robot_track.taskTermination`) - on the CPU and in the device's settings
    // alike - with the fall watched beside either rule.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer document.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, physicsOptions());
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    const asset_rows = [_]assets.Asset{
        assets.geno_dance,
        assets.geno_getup,
        assets.geno_walk,
        assets.geno_run,
    };
    var clips: [asset_rows.len]dance.Clip = undefined;
    var loaded: usize = 0;
    defer {
        for (clips[0..loaded]) |*clip| {
            clip.deinit();
        }
    }
    for (asset_rows, &clips) |asset_row, *clip| {
        const bytes: []const u8 = asset_row.bytes();
        clip.* = try .fromBytes(gpa, bytes);
        loaded += 1;
    }
    var clip_pointers: [asset_rows.len]*const dance.Clip = undefined;
    for (&clips, &clip_pointers) |*clip, *pointer| {
        pointer.* = clip;
    }
    const fleet: *robot_track.Fleet = try .init(gpa, m, &clip_pointers, .{
        .envs = 1,
        .capacity = 8,
        .task = tracking_task,
        .body_names = imported.names,
    });
    defer fleet.deinit();
    // The root's up axis: the hips' own y, within 3 degrees.
    const hips_y: Vec = vec(0, 1, 0);
    const along_y: f32 = dot3(fleet.root_up, hips_y);
    const three_degrees_in_turns: f32 = 3.0 / 360.0;
    try expect(along_y > cosTurns(three_degrees_in_turns));
    // Standing at the dance's first frame, upright along it.
    var state: robot_track.State = try .init(gpa, m.body_count);
    defer state.deinit(gpa);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    fleet.referenceStateInto(&clips[0], 0, &data, &state);
    const standing: f32 = rbt.uprightness(state.rotations[fleet.root], fleet.root_up);
    try expect(standing > 0.95);
    // His metres, and SuperMimic's fall in them.
    const scales: rbt.SuperMimicScales = tracking_task.super_mimic;
    const fall_height: f32 = scales.fall_height * fleet.metres_scale;
    report.print("\n  Geno's root up axis {any} (the hips' y within {d:.2} degrees), upright {d:.4} at the dance's " ++
        "first frame; his metres {d:.4} of the G1's - SuperMimic's fall {d:.3} m, its sigmoid {d:.4} m wide\n", .{
        fleet.root_up,
        acosDegrees(along_y),
        standing,
        fleet.metres_scale,
        fall_height,
        scales.fall_height_width * fleet.metres_scale,
    });
    try expect(fleet.metres_scale > 1.0 and fleet.metres_scale < 1.25);
    // HIS FACING (`robot_track.Task.rest_facing`, -y): the run's root travels where he faces. Over the frames where
    // the root moves faster than half a metre a second, the turn from his heading (`rootHeadingRad`) to the root's
    // horizontal travel over a sixth of a second, as a unit vector; their mean points along the typical turn - near 0
    // for a facing read right, near a quarter or a half turn for a facing read along another axis - and its length
    // is 1 where every frame turns alike. The walk, which steps back and aside as much as ahead, is reported beside.
    const travel_frames: usize = 10;
    const travel_clips = [2]*const dance.Clip{ &clips[2], &clips[3] };
    var mean_turns_rad: [2]f32 = undefined;
    var turn_agreements: [2]f32 = undefined;
    var later_state: robot_track.State = try .init(gpa, m.body_count);
    defer later_state.deinit(gpa);
    for (travel_clips, &mean_turns_rad, &turn_agreements) |travel_clip, *mean_turn_rad, *agreement| {
        var turn_cosine_sum: f32 = 0;
        var turn_sine_sum: f32 = 0;
        var moving_frames: usize = 0;
        for (0..travel_clip.frame_count - travel_frames) |frame_index| {
            const frame: u32 = @intCast(frame_index);
            const later_frame: u32 = @intCast(frame_index + travel_frames);
            fleet.referenceStateInto(travel_clip, frame, &data, &state);
            fleet.referenceStateInto(travel_clip, later_frame, &data, &later_state);
            const travel: Vec = later_state.positions[fleet.root] - state.positions[fleet.root];
            const flat_travel: Vec = vec(travel[0], travel[1], 0);
            const travel_seconds: f32 = _f32(travel_frames) * travel_clip.frame_time;
            const flat_speed: f32 = length3(flat_travel) / travel_seconds;
            if (flat_speed < 0.5) {
                continue;
            }
            const heading_rad: f32 = robot_track.rootHeadingRad(state.rotations[fleet.root], fleet.root_facing);
            const travel_rad: f32 = atan2Rad(flat_travel[1], flat_travel[0]);
            const turn_rad: f32 = travel_rad - heading_rad;
            turn_cosine_sum += @cos(turn_rad);
            turn_sine_sum += @sin(turn_rad);
            moving_frames += 1;
        }
        const frames_counted: f32 = _f32(@max(moving_frames, 1));
        const mean_cosine: f32 = turn_cosine_sum / frames_counted;
        const mean_sine: f32 = turn_sine_sum / frames_counted;
        mean_turn_rad.* = atan2Rad(mean_sine, mean_cosine);
        agreement.* = @sqrt(mean_cosine * mean_cosine + mean_sine * mean_sine);
    }
    const degrees_per_rad: f32 = 180.0 / pi;
    report.print("  his facing: the run travels {d:.1} degrees from his heading (agreement {d:.3}), the walk " ++
        "{d:.1} degrees (agreement {d:.3})\n", .{
        mean_turns_rad[1] * degrees_per_rad,
        turn_agreements[1],
        mean_turns_rad[0] * degrees_per_rad,
        turn_agreements[0],
    });
    const fifteen_degrees_rad: f32 = 15.0 / degrees_per_rad;
    try expect(@abs(mean_turns_rad[1]) < fifteen_degrees_rad);
    try expect(turn_agreements[1] > 0.7);
    // Geno's own task keeps its limits - losing the reference - on the CPU and in the device's settings alike, with
    // SuperMimic's fall in his metres watched beside them (`robot_track.Fleet.fall_limits`).
    const own_settings: rbt.TrackingSettings = fleet.trackingSettings(.{});
    try expect(std.meta.eql(fleet.options.task.termination, task_termination));
    try expect(std.meta.eql(own_settings.judgement.termination, task_termination));
    var watched_fall: rbt.Termination = rbt.superMimicTermination(scales, fleet.metres_scale);
    watched_fall.grace_steps = task_termination.grace_steps;
    try expect(std.meta.eql(fleet.fall_limits, watched_fall));
    // THE TRAINING's TERMINATION (`robot_track.TerminationRule.super_mimic_fall`): a fleet on the same clips whose
    // task ends its episodes at SuperMimic's fall puts SuperMimic's two limits in its task's place, the hips' height
    // in his metres, every other limit off - its grace kept - and the device's settings carry the same limits.
    var falling_task: robot_track.Task = tracking_task;
    falling_task.termination_rule = .super_mimic_fall;
    falling_task.termination.grace_steps = 12;
    const falling_fleet: *robot_track.Fleet = try .init(gpa, m, &clip_pointers, .{
        .envs = 1,
        .capacity = 8,
        .task = falling_task,
        .body_names = imported.names,
    });
    defer falling_fleet.deinit();
    var expected_fall: rbt.Termination = rbt.superMimicTermination(scales, falling_fleet.metres_scale);
    expected_fall.grace_steps = 12;
    const falling: rbt.Termination = falling_fleet.options.task.termination;
    try expect(std.meta.eql(falling, expected_fall));
    try expect(std.meta.eql(falling_fleet.fall_limits, expected_fall));
    try expectEqual(fall_height, falling.root_height);
    try expectEqual(scales.fall_tilt, falling.up_vertical);
    try expectEqual(@as(f32, 1.0e30), falling.head_height);
    try expectEqual(@as(f32, 1.0e30), falling.root_position);
    const falling_settings: rbt.TrackingSettings = falling_fleet.trackingSettings(.{});
    try expect(std.meta.eql(falling_settings.judgement.termination, expected_fall));
    try expectEqual(@as(u32, 12), falling_settings.episode.grace_steps);
}

test "robot_geno: the feet's floors in the minute's clips - each clip's and foot's, and what one height costs" {
    // The contact term reads a reference foot against its own clip's floor - BlinkMimic's rule: the foot's 5% quantile
    // of heights over the clip, plus 1.5 cm (`rbt.referenceFootContacts`) - and the imagined foot against ONE height
    // for every clip: the floors' median plus the same margin (`ResidentData.uploadTables`). For the minute's eight
    // baked clips (at any speed a reference keeps its clip's floors): each foot's floor and share of frames down; the
    // floors' median and spread, in the contact sigmoid's widths; and what the one height costs a character that
    // tracks the reference exactly - the term's agreement part, 1 - (c - c_ref)^2, averaged over every frame and foot,
    // and the share of planted frames that read up and of swing frames that read down, with the one height and with
    // each clip's own. A MEASUREMENT: printed with -Dtest-report.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer document.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    // Geno as the runs build him: the clips' 60 Hz a whole number of the model's steps, as the fleet asks.
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, physicsOptions());
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    const asset_rows = [_]assets.Asset{
        assets.geno_dance,
        assets.geno_getup,
        assets.geno_walk,
        assets.geno_run,
        assets.geno_dance_mirrored,
        assets.geno_getup_mirrored,
        assets.geno_walk_mirrored,
        assets.geno_run_mirrored,
    };
    var clips: [asset_rows.len]dance.Clip = undefined;
    var loaded: usize = 0;
    defer {
        for (clips[0..loaded]) |*clip| {
            clip.deinit();
        }
    }
    for (asset_rows, &clips) |asset_row, *clip| {
        const bytes: []const u8 = asset_row.bytes();
        clip.* = try .fromBytes(gpa, bytes);
        loaded += 1;
    }
    var clip_pointers: [asset_rows.len]*const dance.Clip = undefined;
    for (&clips, &clip_pointers) |*clip, *pointer| {
        pointer.* = clip;
    }
    const fleet: *robot_track.Fleet = try .init(gpa, m, &clip_pointers, .{
        .envs = 1,
        .capacity = 8,
        .task = tracking_task,
        .body_names = imported.names,
    });
    defer fleet.deinit();
    const feet: [2]usize = fleet.contact_feet orelse return error.NoContactFeet;
    const rule: rbt.ReferenceContactRule = tracking_task.reference_contacts;
    const width: f32 = tracking_task.super_mimic.contact_width;
    // Every clip's frames end to end, a foot's after the other's: heights and the rule's contacts.
    var clip_starts: [asset_rows.len]usize = undefined;
    var total_frames: usize = 0;
    var longest_clip: usize = 0;
    for (clips, &clip_starts) |clip, *start| {
        start.* = total_frames;
        total_frames += clip.frame_count;
        longest_clip = @max(longest_clip, clip.frame_count);
    }
    const heights: []f32 = try gpa.alloc(f32, 2 * total_frames);
    defer gpa.free(heights);
    const contacts: []f32 = try gpa.alloc(f32, 2 * total_frames);
    defer gpa.free(contacts);
    const speeds: []f32 = try gpa.alloc(f32, 2 * longest_clip);
    defer gpa.free(speeds);
    const sorted: []f32 = try gpa.alloc(f32, longest_clip);
    defer gpa.free(sorted);
    var state: robot_track.State = try .init(gpa, m.body_count);
    defer state.deinit(gpa);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    var floors: [2 * asset_rows.len]f32 = undefined;
    var down_shares: [2 * asset_rows.len]f32 = undefined;
    for (fleet.clips, clip_starts, 0..) |clip, start, clip_index| {
        const frames: usize = clip.frame_count;
        for (0..frames) |frame| {
            fleet.referenceStateInto(clip, @intCast(frame), &data, &state);
            for (feet, 0..) |foot, side| {
                const velocity: Vec = state.velocities[foot];
                heights[side * total_frames + start + frame] = state.positions[foot][2];
                speeds[side * longest_clip + frame] = @sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1]);
            }
        }
        for (0..2) |side| {
            const foot_heights: []const f32 = heights[side * total_frames + start ..][0..frames];
            const foot_speeds: []const f32 = speeds[side * longest_clip ..][0..frames];
            const foot_contacts: []f32 = contacts[side * total_frames + start ..][0..frames];
            const scratch: []f32 = sorted[0..frames];
            const clip_floor: f32 = rbt.referenceFootContacts(foot_heights, foot_speeds, rule, scratch, foot_contacts);
            var down_count: f32 = 0;
            for (foot_contacts) |contact| {
                down_count += contact;
            }
            floors[2 * clip_index + side] = clip_floor;
            down_shares[2 * clip_index + side] = down_count / _f32(frames);
        }
    }
    var sorted_floors: [2 * asset_rows.len]f32 = undefined;
    const floor_median: f32 = rbt.quantileOf(&floors, 0.5, &sorted_floors);
    const one_height: f32 = floor_median + rule.margin;
    const lowest_floor: f32 = sorted_floors[0];
    const highest_floor: f32 = sorted_floors[sorted_floors.len - 1];
    // A character on the reference exactly, read against the one height and against its clip's own.
    var one_agreement: f64 = 0;
    var own_agreement: f64 = 0;
    var planted_frames: usize = 0;
    var swing_frames: usize = 0;
    var planted_up: [2]usize = .{ 0, 0 };
    var swing_down: [2]usize = .{ 0, 0 };
    for (clips, clip_starts, 0..) |clip, start, clip_index| {
        for (0..2) |side| {
            const own_height: f32 = floors[2 * clip_index + side] + rule.margin;
            for (0..clip.frame_count) |frame| {
                const at: usize = side * total_frames + start + frame;
                const reference_contact: f32 = contacts[at];
                const readings: [2]f32 = .{
                    rbt.footContact(heights[at], one_height, width),
                    rbt.footContact(heights[at], own_height, width),
                };
                const planted: bool = reference_contact == 1;
                planted_frames += @intFromBool(planted);
                swing_frames += @intFromBool(!planted);
                for (readings, 0..) |reading, which| {
                    const miss: f32 = reading - reference_contact;
                    const agreement: f64 = 1 - miss * miss;
                    if (which == 0) {
                        one_agreement += agreement;
                    } else {
                        own_agreement += agreement;
                    }
                    planted_up[which] += @intFromBool(planted and reading < 0.5);
                    swing_down[which] += @intFromBool(!planted and reading > 0.5);
                }
            }
        }
    }
    const foot_frames: f64 = _f32(2 * total_frames);
    report.print("\n  the feet's floors, the minute's eight clips (the left foot's, then the right's):\n", .{});
    for (asset_rows, 0..) |asset_row, clip_index| {
        report.print("    {s:<42} {d:.4} m, down {d:5.1}%   {d:.4} m, down {d:5.1}%\n", .{
            asset_row.name,
            floors[2 * clip_index],
            100 * down_shares[2 * clip_index],
            floors[2 * clip_index + 1],
            100 * down_shares[2 * clip_index + 1],
        });
    }
    report.print("  the floors' median {d:.4} m, from {d:.4} to {d:.4} m: a spread of {d:.4} m, {d:.1} sigmoid " ++
        "widths; the one height {d:.4} m\n", .{
        floor_median,
        lowest_floor,
        highest_floor,
        highest_floor - lowest_floor,
        (highest_floor - lowest_floor) / width,
        one_height,
    });
    report.print("  on the reference exactly, the agreement part a foot and frame: {d:.4} with the one height, " ++
        "{d:.4} with each clip's own; planted frames reading up {d:.2}% and {d:.2}%; swing frames reading down " ++
        "{d:.2}% and {d:.2}%\n", .{
        one_agreement / foot_frames,
        own_agreement / foot_frames,
        100 * _f32(planted_up[0]) / _f32(planted_frames),
        100 * _f32(planted_up[1]) / _f32(planted_frames),
        100 * _f32(swing_down[0]) / _f32(swing_frames),
        100 * _f32(swing_down[1]) / _f32(swing_frames),
    });
    try expect(planted_frames + swing_frames == 2 * total_frames);
}

test "robot_geno: a body's rest bone - its midline child before the others, a leaf along its capsule outward" {
    // A small model (`restBone`'s rules, each where it decides): a torso whose children are a paw on each side and a
    // neck on the midline - listed last, so the midline rule, not the order, picks it; the paws leaves whose capsules
    // are written from the far end back toward the joint, so the axis must be turned outward; the neck a leaf along
    // its capsule. The torso's bone is toward the neck, each paw's out along its own side, the neck's up.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 =
        \\<mujoco>
        \\  <worldbody>
        \\    <body name="Torso" pos="0 0 1">
        \\      <freejoint/>
        \\      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
        \\      <body name="LeftPaw" pos="0.1 0 0">
        \\        <joint name="LeftPaw" type="ball"/>
        \\        <geom type="capsule" fromto="0.2 0 0 0.05 0 0" size="0.02" mass="0.1"/>
        \\      </body>
        \\      <body name="RightPaw" pos="-0.1 0 0">
        \\        <joint name="RightPaw" type="ball"/>
        \\        <geom type="capsule" fromto="-0.2 0 0 -0.05 0 0" size="0.02" mass="0.1"/>
        \\      </body>
        \\      <body name="Neck" pos="0 0 0.1">
        \\        <joint name="Neck" type="ball"/>
        \\        <geom type="capsule" fromto="0 0 0.02 0 0 0.1" size="0.02" mass="0.1"/>
        \\      </body>
        \\    </body>
        \\  </worldbody>
        \\</mujoco>
    ;
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer document.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{});
    defer imported.deinit();
    const Expected = struct { name: []const u8, direction: Vec };
    const expected_bones = [_]Expected{
        .{ .name = "Torso", .direction = vec(0, 0, 1) },
        .{ .name = "LeftPaw", .direction = vec(1, 0, 0) },
        .{ .name = "RightPaw", .direction = vec(-1, 0, 0) },
        .{ .name = "Neck", .direction = vec(0, 0, 1) },
    };
    for (expected_bones) |expected| {
        const bone: Vec = restBone(&imported, expected.name) orelse return error.NoBone;
        try expect(angleBetweenDirections(bone, expected.direction) < 1.0e-5);
    }
    try expectEqual(@as(?Vec, null), restBone(&imported, "Tail"));
}

test "robot_geno: R6 - joint ranges, from the tracking set's four clips" {
    const gpa: Allocator = testing_allocator;
    // The library: every capture we have on Geno's own skeleton. (The stumble exists only on LaFAN's
    // ORIGINAL 22-joint skeleton, whose rotations mean something else, so it cannot join.)
    const files = [_][]const u8{
        assets.walk_bvh.bytes(),
        assets.run_bvh.bytes(),
        assets.dance1_bvh.bytes(),
        assets.fall_and_get_up_bvh.bytes(),
    };
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    const ranges: []Range = try measureRanges(gpa, bind, &files);
    defer gpa.free(ranges);

    report.print("\n  R6 over {d} frames: joint, total and swing (limit / max), twist band [limits] (extremes)\n", .{
        ranges[0].frames,
    });
    for (ranges) |range| {
        report.print("  {s:<13} total {d:5.1} / {d:5.1}  swing {d:5.1} / {d:5.1}  twist [{d:6.1}, {d:6.1}] " ++
            "({d:6.1}, {d:6.1}){s}\n", .{
            range.name,
            range.total_limit,
            range.total_max,
            range.swing_limit,
            range.swing_max,
            range.twist_low,
            range.twist_high,
            range.twist_min,
            range.twist_max,
            if (range.excess() > 2.0) "   <-- a tail past 2 deg" else "",
        });
    }

    // Every joint was measured on every frame of the library.
    for (ranges) |range| {
        try expect(range.frames == 1200 + 1200 + 1800 + 1080);
    }
    // THE KNOWN ANSWER, from anatomy: a knee bends well past a right angle in a get-up (kneeling,
    // squatting) and no human knee folds past about 165 degrees; an elbow bends past 60 degrees in a
    // dance and a run, and stops short of 165 too. If the swing were not the bend, these would say so.
    for (ranges) |range| {
        const knee: bool = eql(u8, range.name, "LeftLeg") or eql(u8, range.name, "RightLeg");
        const elbow: bool = eql(u8, range.name, "LeftForeArm") or eql(u8, range.name, "RightForeArm");
        if (knee) {
            try expect(range.swing_max > 90.0 and range.swing_max < 165.0);
        }
        if (elbow) {
            try expect(range.swing_max > 60.0 and range.swing_max < 165.0);
        }
    }
}

test "robot_geno: R6b, R6c, R7 - the model: assembled in the bind pose, standing on a floor, copying a capture" {
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var threaded: Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const files = [_][]const u8{
        assets.walk_bvh.bytes(),
        assets.run_bvh.bytes(),
        assets.dance1_bvh.bytes(),
        assets.fall_and_get_up_bvh.bytes(),
    };
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var mesh: Mesh = try readMesh(gpa, assets.geno_bin.bytes());
    defer mesh.deinit(gpa);
    var masses: BodyVolume = try measureVolume(gpa, mesh, volume_step, .joint_planes);
    defer masses.deinit(gpa);
    const ranges: []Range = try measureRanges(gpa, bind, &files);
    defer gpa.free(ranges);

    // Two models: the MEASURED one - every body, mass and shape where the bind pose and the fit put them - and the
    // model every run uses, the same made symmetric (`writeSymmetricModel`) through the bind pose's own mirror.
    const measured_xml: []u8 = try writeModel(gpa, bind, mesh, masses, ranges);
    defer gpa.free(measured_xml);
    var bind_capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, bind_bvh, null);
    defer bind_capture.deinit();
    const xml: []u8 = try writeSymmetricModel(gpa, bind, mesh, masses, ranges, bind_capture);
    defer gpa.free(xml);

    // R8a, PART 1: THE MODEL AS A FIXTURE. The stored model must be this one, byte for byte. If it is missing
    // or stale, it is rewritten here and the test fails once - so a changed model always arrives as a diff.
    const stored: []const u8 = assets.geno_xml.bytes();
    const current: bool = eql(u8, stored, xml);
    if (!current) {
        const file: Io.File = try Io.Dir.cwd().createFile(threaded.io(), model_fixture_path, .{});
        defer file.close(threaded.io());
        try file.writeStreamingAll(threaded.io(), xml);
        report.print("\n  R8a: {s} was stale - rewritten from writeSymmetricModel; review the diff and run again\n", .{
            model_fixture_path,
        });
    }
    try expect(current);

    // THE MEASURED MODEL, through the engine's whole import path, exactly as a page would load a robot.
    var measured_doc: codecs.xml.Document = try codecs.xml.parse(gpa, measured_xml, null);
    defer measured_doc.deinit();
    var measured_robot: mjcf.Robot = try mjcf.readRobot(gpa, &measured_doc);
    defer measured_robot.deinit();
    var measured_imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &measured_robot, .{
        .gravity = vec(0, 0, -9.81),
        .max_contacts = 256,
    });
    defer measured_imported.deinit();
    var measured_data: rbt.Data = try .init(gpa, &measured_imported.model);
    defer measured_data.deinit();
    @memcpy(measured_data.joint_positions, measured_imported.model.reference_joint_positions);
    @memset(measured_data.joint_velocities, 0);
    measured_data.stage = .stale;
    rbt.kinematics(&measured_imported.model, &measured_data);

    // THE KNOWN ANSWER: at rest, every body stands where Geno's bind pose puts its joint (turned z-up).
    var worst: f32 = 0.0;
    for (body_names) |name| {
        const b: u32 = measured_imported.bodyIndex(name) orelse return error.BodyMissingFromModel;
        const expected: Vec = rotate(y_up_to_z_up, bind.at(name) orelse return error.BodyMissingFromPose);
        worst = @max(worst, length3(measured_data.body_positions[b] - expected));
    }
    report.print("\n  R6b: {d} bytes of MJCF, {d} bodies; measured, at rest every body within {e:.1} m " ++
        "of the bind pose\n", .{
        measured_xml.len,
        body_names.len,
        worst,
    });
    try expect(worst < 1.0e-3);

    // EVERY SHAPE WHERE THE FITTER PUT IT. The engine places a shape from its body's pose and the shape's
    // own place in that body; at rest that must land on the fitted shape itself (turned z-up) - its
    // centre, and for a capsule its radius. Found by name in both the parsed robot and the built model.
    var shape_worst: f32 = 0.0;
    var placed: usize = 0;
    for (shapes.geoms) |fitted| {
        const carrier: []const u8 = carrierOf(fitted.bone);
        const b: u32 = measured_imported.bodyIndex(carrier) orelse return error.ShapeBodyMissing;
        const parsed: mjcf.Body = for (measured_robot.bodies) |candidate| {
            if (eql(u8, candidate.name, carrier)) {
                break candidate;
            }
        } else return error.ShapeBodyNotParsed;
        const geom: mjcf.Geom = measured_robot.geoms[parsed.geom_start];
        const body_turn: Quat = measured_data.body_orientations[b];
        const at: Vec = measured_data.body_positions[b] + rotate(body_turn, geom.pos);
        const centre: Vec = switch (fitted.shape) {
            .capsule => vec(
                0.5 * (fitted.a[0] + fitted.b[0]),
                0.5 * (fitted.a[1] + fitted.b[1]),
                0.5 * (fitted.a[2] + fitted.b[2]),
            ),
            .box => vec(fitted.a[0], fitted.a[1], fitted.a[2]),
        };
        shape_worst = @max(shape_worst, length3(at - rotate(y_up_to_z_up, centre)));
        if (fitted.shape == .capsule) {
            try expect(@abs(geom.size[0] - fitted.radius) < 1.0e-5);
        }
        placed += 1;
    }
    report.print("  R6b: {d} shapes placed by the engine, every centre within {e:.1} m of the fit\n", .{
        placed,
        shape_worst,
    });
    try expect(placed == shapes.geoms.len);
    try expect(shape_worst < 1.0e-3);

    // THE MODEL EVERY RUN USES - the symmetric one, the fixture - as a page loads it. Room for a whole body's
    // contacts and joint limits at once, as the engine's other humanoid tests give.
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, xml, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .max_contacts = 256,
    });
    defer imported.deinit();
    var data: rbt.Data = try .init(gpa, &imported.model);
    defer data.deinit();
    @memcpy(data.joint_positions, imported.model.reference_joint_positions);
    @memset(data.joint_velocities, 0);
    data.stage = .stale;
    rbt.kinematics(&imported.model, &data);

    // SYMMETRIC, AT A COST MEASURED: how far the evening moved each body at rest from the bind pose, and each shape
    // from its fit - half the gap between the two sides, read through the mirror. The body's whole mass arrived,
    // spread over the bodies, and the evening kept it.
    var symmetric_worst: f32 = 0.0;
    var symmetric_worst_body: []const u8 = "";
    for (body_names) |name| {
        const b: u32 = imported.bodyIndex(name) orelse return error.BodyMissingFromModel;
        const expected: Vec = rotate(y_up_to_z_up, bind.at(name) orelse return error.BodyMissingFromPose);
        const moved: f32 = length3(data.body_positions[b] - expected);
        if (moved > symmetric_worst) {
            symmetric_worst = moved;
            symmetric_worst_body = name;
        }
    }
    var symmetric_shape_worst: f32 = 0.0;
    var symmetric_shape_worst_body: []const u8 = "";
    for (imported.model.geom_body, 0..) |body, geom| {
        if (body == 0) {
            continue;
        }
        const name: []const u8 = imported.names[body];
        const measured_body: u32 = measured_imported.bodyIndex(name) orelse return error.ShapeBodyMissing;
        const measured_geom: usize = for (measured_imported.model.geom_body, 0..) |owner, index| {
            if (owner == measured_body) {
                break index;
            }
        } else return error.ShapeBodyNotParsed;
        const turn: Quat = data.body_orientations[body];
        const measured_turn: Quat = measured_data.body_orientations[measured_body];
        const at: Vec = data.body_positions[body] + rotate(turn, imported.model.geom_local_position[geom]);
        const measured_local: Vec = measured_imported.model.geom_local_position[measured_geom];
        const measured_at: Vec = measured_data.body_positions[measured_body] + rotate(measured_turn, measured_local);
        const moved: f32 = length3(at - measured_at);
        if (moved > symmetric_shape_worst) {
            symmetric_shape_worst = moved;
            symmetric_shape_worst_body = name;
        }
    }
    var total: f32 = 0.0;
    for (imported.model.body_mass) |mass| {
        total += mass;
    }
    report.print("  R6b symmetric: {d} bytes; at rest every body within {d:.4} m of the bind pose (most: {s}), " ++
        "every shape within {d:.4} m of its fit (most: {s}); {d:.2} kg (the body: {d:.2})\n", .{
        xml.len,
        symmetric_worst,
        symmetric_worst_body,
        symmetric_shape_worst,
        symmetric_shape_worst_body,
        total,
        masses.whole().mass(),
    });
    // Measured: the bodies within 5.4 mm (the left hand, at the end of two evened arm bones), the shapes within
    // 1.21 cm (the left toe's box, its two fits the furthest apart).
    try expect(symmetric_worst < 6.0e-3);
    try expect(symmetric_shape_worst < 1.3e-2);
    // Every pair of shapes that overlaps at rest is excluded - among them the three that meet across
    // shapeless bodies (the chest with each upper arm, and with Neck1), so at least those.
    report.print("  R6c: {d} pairs of shapes overlap at rest, and never collide\n", .{
        imported.model.exclude_pairs.len,
    });
    try expect(imported.model.exclude_pairs.len >= 3);
    // The shapes are massless, so the body's measured mass is the model's, to the gram.
    try expect(@abs(total - masses.whole().mass()) < 0.05);

    // -- THE STANDING GUARD (standing rule 7): in a world with a floor, Geno stays ON it. --
    //
    // No actions - no servo, nothing - so the ragdoll crumples, and "still standing" is not the question.
    // The question is whether this world HAS a floor that holds, because a world without one passes many
    // tests while every number measured in it is about a body in free fall. So the answer is chosen to be
    // loud: after 30 frames, half a second, free fall would have carried the ankles 1.2 m BELOW the floor;
    // with a floor, no body's origin goes below it at all.
    var world: zimrphysics.World = try .init(gpa, 64);
    defer world.deinit(gpa);
    // The floor is a static box whose top face is z = 0. (The model's own floor plane is for readers of
    // the file; the dynamics engine only collides through this world.) A millimetre of convex radius, as
    // the bridge's own tests use.
    const floor_shape: zimrphysics.ShapeId = try world.shapes.add(gpa, .{
        .box = .{ .half_extent = vec(20, 20, 0.5), .convex_radius = 0.001 },
    });
    _ = try world.createBody(.{
        .shape = floor_shape,
        .position = vec(0, 0, -0.5),
        .rotation = qidentity(),
        .motion_type = .static,
    });
    // Geno's bind soles sit 4.5 mm below its floor (R3), so lift the root 5 mm and let it settle. First,
    // prove the free joint's third coordinate IS the root's height, rather than assume the layout.
    const hips_height: f32 = rotate(y_up_to_z_up, bind.at("Hips") orelse return error.NoHips)[2];
    try expect(@abs(data.joint_positions[2] - hips_height) < 1.0e-4);
    data.joint_positions[2] += 0.005;
    rbt.forward(&imported.model, &data);
    const root: u32 = imported.bodyIndex("Hips") orelse return error.NoRootBody;
    const start_height: f32 = data.body_positions[root][2];

    var bridge: robot_physics.Bridge = try .init(gpa, &world, &imported.model, &data, 256);
    defer bridge.deinit(&world);
    bridge.listen(&world);
    const dt: f32 = imported.model.opt.timestep;
    const steps_per_frame: usize = @max(trunci(usize, (1.0 / 60.0) / dt + 0.5), 1);
    var touched: bool = false;
    for (0..30 * steps_per_frame) |_| {
        try bridge.sync(&world, &imported.model, &data);
        try zimrphysics.step(&world, dt);
        bridge.harvest(&data);
        if (data.contact_count > 0) {
            touched = true;
        }
        rbt.step(&imported.model, &data);
    }
    rbt.forward(&imported.model, &data);
    var lowest: f32 = 1.0e9;
    var finite: bool = true;
    for (body_names) |name| {
        const b: u32 = imported.bodyIndex(name) orelse return error.BodyMissingFromModel;
        const z: f32 = data.body_positions[b][2];
        lowest = @min(lowest, z);
        finite = finite and z == z;
    }
    const end_height: f32 = data.body_positions[root][2];
    report.print("  R6b guard: {d} steps; contacts {s}; the hips went from {d:.3} to {d:.3} m; " ++
        "lowest body origin " ++
        "{d:.3} m\n", .{ 30 * steps_per_frame, if (touched) "yes" else "NONE", start_height, end_height, lowest });
    try expect(finite);
    // It met the floor...
    try expect(touched);
    // ...the floor held: every body's origin is above it (free fall would put the ankles 1.2 m under)...
    try expect(lowest > 0.0);
    // ...and nothing launched it. (This needs the model's contact exclusions: the shapes overlap by design
    // at every joint, and across the shapeless clavicles and neck those overlaps are not adjacent bodies -
    // collided, they throw the robot metres up. `writeExclusions` names them.)
    try expect(end_height < start_height + 0.05);

    // -- R7: RETARGETING IS A COPY, on all four clips, through the engine's own kinematics. --
    //
    // Two claims, because the captures are not quite rigid: they stretch the thighs and the upper arms by up
    // to 3 mm from frame to frame (the knees' and elbows' own translations move), and no rigid robot can copy
    // a bone that changes length. So: (1) against the capture's kinematics recomputed with the ROBOT's rigid
    // bone lengths, the copy must be exact; (2) against the capture as recorded, what remains is its stretch, and
    // the symmetry's evening of each pair of bones - the left forearm 2% shorter than recorded, the right 2% longer.
    var worst_rigid: f32 = 0.0;
    var worst_recorded: f32 = 0.0;
    var worst_turn: f32 = 0.0;
    var frames_copied: usize = 0;

    // THE SOLE PROBE. Its axis comes from the REST pose, where the sole is flat by construction: whatever
    // the box's own axes, its local normal is the world's up carried back through the rest pose, and a
    // frame's tilt is how far that normal has turned from up. It is read on the walk's first frame - a
    // quiet stance before the first step. (The get-up's final frame is not one: its feet are turned 90
    // degrees from their rest, so it does not end flat-footed.)
    var rest: rbt.Data = try .init(gpa, &imported.model);
    defer rest.deinit();
    @memcpy(rest.joint_positions, imported.model.reference_joint_positions);
    @memset(rest.joint_velocities, 0);
    rest.stage = .stale;
    rbt.kinematics(&imported.model, &rest);
    const feet = [_][]const u8{ "LeftFoot", "RightFoot" };
    var foot_body: [feet.len]u32 = undefined;
    var foot_box: [feet.len]Quat = undefined;
    var foot_normal: [feet.len]Vec = undefined;
    for (feet, 0..) |foot, k| {
        foot_body[k] = imported.bodyIndex(foot) orelse return error.NoFoot;
        const parsed: mjcf.Body = for (robot.bodies) |candidate| {
            if (eql(u8, candidate.name, foot)) {
                break candidate;
            }
        } else return error.FootNotParsed;
        foot_box[k] = robot.geoms[parsed.geom_start].rot;
        foot_normal[k] = rotate(conjugate(qmul(rest.body_orientations[foot_body[k]], foot_box[k])), vec(0, 0, 1));
    }
    var worst_tilt: f32 = 0.0;

    for (files, 0..) |clip_bytes, clip_index| {
        var clip: codecs.bvh.Data = try codecs.bvh.parse(gpa, clip_bytes, null);
        defer clip.deinit();
        var copier: Copier = try .init(gpa, &imported, bind, clip);
        defer copier.deinit(gpa);
        const count: usize = clip.joints.len;
        const places: []Vec = try gpa.alloc(Vec, count);
        defer gpa.free(places);
        const turns: []Quat = try gpa.alloc(Quat, count);
        defer gpa.free(turns);
        // The robot's rigid bones: every body's place in its parent's frame - the capture joint's translation in
        // the bind file, each pair of bones evened by the symmetry (`symmetrizeRecords`).
        const rigid: []Vec = try gpa.alloc(Vec, count);
        defer gpa.free(rigid);
        for (clip.joints, 0..) |joint, j| {
            const body: ?u32 = imported.bodyIndex(joint.name);
            rigid[j] = if (body) |b| imported.model.body_rest_position[b] else vec(0, 0, 0);
        }
        const recorded_places: []Vec = try gpa.alloc(Vec, count);
        defer gpa.free(recorded_places);
        const rigid_places: []Vec = try gpa.alloc(Vec, count);
        defer gpa.free(rigid_places);
        const world_turns: []Quat = try gpa.alloc(Quat, count);
        defer gpa.free(world_turns);
        // Which clip joint each body is, found once.
        var joint_of: [body_names.len]usize = undefined;
        for (body_names, 0..) |name, n| {
            joint_of[n] = for (clip.joints, 0..) |candidate, c| {
                if (eql(u8, candidate.name, name)) {
                    break c;
                }
            } else return error.CaptureMissesBody;
        }
        for (0..clip.frame_count) |f| {
            captureFrame(clip, f, places, turns);
            // The capture's kinematics twice: as recorded, and with the robot's rigid bones. The root's own
            // translation is the motion itself, so both take it from the frame.
            for (clip.joints, 0..) |joint, j| {
                if (joint.parent >= 0) {
                    const up: usize = @intCast(joint.parent);
                    recorded_places[j] = recorded_places[up] + rotate(world_turns[up], places[j]);
                    rigid_places[j] = rigid_places[up] + rotate(world_turns[up], rigid[j]);
                    world_turns[j] = qmul(world_turns[up], turns[j]);
                } else {
                    recorded_places[j] = places[j];
                    rigid_places[j] = places[j];
                    world_turns[j] = turns[j];
                }
            }
            copier.write(turns, places[copier.root_joint], data.joint_positions);
            data.stage = .stale;
            rbt.kinematics(&imported.model, &data);
            for (body_names, 0..) |name, n| {
                const b: u32 = imported.bodyIndex(name) orelse return error.BodyMissingFromModel;
                const j: usize = joint_of[n];
                const at: Vec = data.body_positions[b];
                worst_rigid = @max(worst_rigid, length3(at - rotate(y_up_to_z_up, rigid_places[j])));
                worst_recorded = @max(worst_recorded, length3(at - rotate(y_up_to_z_up, recorded_places[j])));
                worst_turn = @max(
                    worst_turn,
                    degreesApart(data.body_orientations[b], qmul(y_up_to_z_up, world_turns[j])),
                );
            }
            if (clip_index == 0 and f == 0) {
                for (0..feet.len) |k| {
                    const normal: Vec = rotate(qmul(data.body_orientations[foot_body[k]], foot_box[k]), foot_normal[k]);
                    const across: f32 = @sqrt(normal[0] * normal[0] + normal[1] * normal[1]);
                    worst_tilt = @max(worst_tilt, degFromRad(atan2Rad(across, normal[2])));
                }
            }
            frames_copied += 1;
        }
    }

    report.print("  R7: {d} frames of four clips copied; every body turned as captured to {e:.1} deg;\n" ++
        "  positions: exact against rigid bones to {e:.1} m; against the recorded capture {d:.4} m (its stretch);\n" ++
        "  the walk's standing soles tilt {d:.1} deg\n", .{
        frames_copied,
        worst_turn,
        worst_rigid,
        worst_recorded,
        worst_tilt,
    });
    // THE KNOWN ANSWER. The copy is exact: every body turned as captured, and placed where the capture's own
    // kinematics puts it with the robot's rigid bones - on every frame of all four clips...
    try expect(worst_turn < 1.0e-2);
    try expect(worst_rigid < 1.0e-4);
    // ...what remains against the recorded capture is the capture's stretch (3.3 mm at most, measured on the
    // measured model) and the bones' evening: 7.3 mm at most...
    try expect(worst_recorded < 8.0e-3);
    // ...and a standing frame's soles are flat.
    try expect(worst_tilt < 5.0);

    // R8a, PART 2: THE CLIPS BY COPY. Each tracking clip becomes the task's clip - every frame the engine's
    // own position vector - and no frame's residual exceeds the capture's own stretch and the bones' evening
    // (R7: 7.3 mm).
    const expected_frames = [_]usize{ 1200, 1200, 1800, 1080 };
    var worst_residual: f32 = 0.0;
    for (files, expected_frames) |clip_bytes, frame_count| {
        var capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, clip_bytes, null);
        defer capture.deinit();
        var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
        defer clip.deinit();
        try expect(clip.frame_count == frame_count);
        try expect(clip.nq == imported.model.reference_joint_positions.len);
        for (clip.residual) |r| {
            worst_residual = @max(worst_residual, r);
        }
    }
    report.print("  R8a: four clips copied into the task's format ({d} numbers a frame); " ++
        "worst residual {d:.4} m\n", .{
        imported.model.reference_joint_positions.len,
        worst_residual,
    });
    try expect(worst_residual < 8.0e-3);
}

/// How far a robot's joints are from a target: the error in velocity space over every degree of freedom but
/// the root's six (the robot's place in the world, which a servo does not - cannot - drive).
const JointError = struct {
    /// The error's length, over every joint degree of freedom.
    total: f32,
    /// The largest single degree of freedom's.
    worst: f32,
};

fn jointError(
    model: *const rbt.Model,
    d: *rbt.Data,
    goal: []const f32,
    space: []f32,
) JointError {
    rbt.differentiatePos(model, space, d.joint_positions, goal, 1.0);
    var total: f32 = 0.0;
    var worst: f32 = 0.0;
    for (space[6..]) |e| {
        total += e * e;
        worst = @max(worst, @abs(e));
    }
    return .{ .total = @sqrt(total), .worst = worst };
}

test "robot_geno: R8a part 3 - the task's servo drives all 23 of Geno's ball joints to a copied pose" {
    // THE SERVO, UNCHANGED. `robot_track.pdTorques` asks a stable, critically damped spring for an
    // ACCELERATION on every degree of freedom, then realises it through the model's own inverse dynamics -
    // so one frequency serves every joint, and each joint's torque comes from the body's measured inertia
    // (a thigh and a hand, servoed alike). Nothing in it knows which robot it drives. Proven here on Geno:
    // loaded from its fixture, as the task will load it, with gravity and contacts away so that only the
    // servo acts. From the bind pose toward the walk's first frame, copied, every joint must close in on
    // its target within half a second.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const walk_bytes: []const u8 = assets.walk.bytes();

    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    const frame_time: f32 = 1.0 / 60.0;
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, 0),
        .timestep = frame_time,
    });
    defer imported.deinit();
    const m: *const rbt.Model = &imported.model;
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    @memcpy(data.joint_positions, m.reference_joint_positions);
    @memset(data.joint_velocities, 0);
    data.stage = .stale;

    // The target: the walk's first frame, copied onto Geno.
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var walk: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, walk_bytes);
    defer walk.deinit();
    var copier: Copier = try .init(gpa, &imported, bind, walk);
    defer copier.deinit(gpa);
    const places: []Vec = try gpa.alloc(Vec, walk.joints.len);
    defer gpa.free(places);
    const turns: []Quat = try gpa.alloc(Quat, walk.joints.len);
    defer gpa.free(turns);
    captureFrame(walk, 0, places, turns);
    const target: []f32 = try gpa.dupe(f32, m.reference_joint_positions);
    defer gpa.free(target);
    copier.write(turns, places[copier.root_joint], target);

    // The servo's working space, as the task allocates it.
    const nv: usize = m.dof_count;
    const accel: []f32 = try gpa.alloc(f32, nv);
    defer gpa.free(accel);
    const scratch: []f32 = try gpa.alloc(f32, nv);
    defer gpa.free(scratch);
    const dense: []f32 = try gpa.alloc(f32, nv * nv);
    defer gpa.free(dense);
    const full: []f32 = try gpa.alloc(f32, nv);
    defer gpa.free(full);
    const torque: []f32 = try gpa.alloc(f32, nv);
    defer gpa.free(torque);
    const root: usize = 6;

    const start: JointError = jointError(m, &data, target, scratch);
    for (0..30) |_| {
        rbt.forward(m, &data);
        rbt.biasForce(m, &data);
        robot_track.pdTorques(m, &data, target, .{}, frame_time, accel, scratch, dense, full, torque);
        @memcpy(data.applied_joint_forces, torque);
        rbt.step(m, &data);
    }
    const end: JointError = jointError(m, &data, target, scratch);
    report.print("\n  R8a servo: {d} ball joints, {d} degrees of freedom; joint error {d:.3} rad -> {d:.5} rad " ++
        "in 0.5 s (worst dof {d:.5} rad)\n", .{ body_names.len - 1, nv - root, start.total, end.total, end.worst });
    try expect(end.total == end.total);
    // THE KNOWN ANSWER: every joint within 1 % of its target in half a second, and no degree of freedom off
    // by more than a hundredth of a radian. (It once stalled at a third of the way: the engine applied a
    // ball joint's range to the quaternion's first number - fixed where ranges are assigned, in robot.zig.)
    try expect(end.total < 0.01 * start.total);
    try expect(end.worst < 0.01);
}

test "robot_geno: R9 and R10, measured early - Geno held and servoed on a floor, headless" {
    // What the `geno_track` page shows, measured instead of watched. Nothing is asserted beyond sanity yet:
    // these are the numbers R9 and R10 will be judged by, taken before the reference is lifted per frame
    // (R8) and before joints have cone limits (E1).
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dtest-report` - and not in every `zig build test`. See `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .timestep = 1.0 / 60.0,
        .max_contacts = 256,
    });
    defer imported.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);

    const names = [_][]const u8{ "walk", "get-up" };
    const asset_rows = [_]assets.Asset{ assets.walk, assets.fall_and_get_up };
    for (names, asset_rows, 0..) |name, asset_row, k| {
        const bytes: []const u8 = asset_row.bytes();
        var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, bytes);
        defer capture.deinit();
        var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
        defer clip.deinit();
        for ([_]ServoRun.Law{ .floating, .consistent }) |law| {
            var run: ServoRun = undefined;
            try run.init(gpa, &imported, floor_friction);
            defer run.deinit();
            run.law = law;

            if (k == 0) {
                // R9 EARLY: hold the BIND pose - symmetric, both feet flat, statically stable - for two
                // seconds. Lifted 5 mm, as the bind soles sit 4.5 mm below the floor.
                const stance: []f32 = try gpa.dupe(f32, imported.model.reference_joint_positions);
                defer gpa.free(stance);
                stance[2] += 0.005;
                @memcpy(run.data.joint_positions, stance);
                @memset(run.data.joint_velocities, 0);
                run.data.stage = .stale;
                rbt.forward(run.model, &run.data);
                const at_start: Vec = run.data.body_positions[run.hips];
                // (f) WHICH JOINT GIVES WAY FIRST: every ball joint's angle from its target, each frame, and
                // the frame it first passes 5 degrees - the order names the mechanism.
                const joints: usize = body_names.len - 1;
                var dof_of: [body_names.len - 1]u32 = undefined;
                for (body_names[1..], 0..) |body, n| {
                    const b: u32 = imported.bodyIndex(body) orelse return error.BodyMissingFromModel;
                    dof_of[n] = for (run.model.joint_body, 0..) |owner, j| {
                        if (owner == b) {
                            break run.model.joint_first_dof[j];
                        }
                    } else return error.BodyWithoutJoint;
                }
                var gave_way: [body_names.len - 1]?usize = @splat(null);
                for (0..120) |frame| {
                    _ = try run.stepToward(stance, 1.0 / 60.0);
                    rbt.differentiatePos(run.model, run.scratch, run.data.joint_positions, stance, 1.0);
                    for (0..joints) |n| {
                        const e: []const f32 = run.scratch[dof_of[n]..][0..3];
                        const angle: f32 = degFromRad(@sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]));
                        if (gave_way[n] == null and angle > 5.0) {
                            gave_way[n] = frame;
                        }
                    }
                    if (law == .floating and (frame + 1) % 15 == 0) {
                        report.print("    t {d:.2} s: hips {d:.3} m from the start\n", .{
                            _f32(frame + 1) / 60.0,
                            length3(run.data.body_positions[run.hips] - at_start),
                        });
                    }
                }
                if (law == .floating) {
                    // The first five joints past 5 degrees, in the order they went.
                    var reported: usize = 0;
                    for (0..120) |frame| {
                        for (0..joints) |n| {
                            if (gave_way[n] == frame and reported < 5) {
                                report.print("    {s} passed 5 deg at {d:.2} s\n", .{
                                    body_names[n + 1],
                                    _f32(frame) / 60.0,
                                });
                                reported += 1;
                            }
                        }
                    }
                }
                const drift: f32 = length3(run.data.body_positions[run.hips] - at_start);
                // Do the FEET slide? Each foot's travel along the floor over the 2 s, at the floor's friction
                // and at eight times it - the same slide at both means friction is not reaching the solve.
                if (law == .floating) {
                    for ([_]f32{ floor_friction, 8.0 * floor_friction }) |friction| {
                        var probe: ServoRun = undefined;
                        try probe.init(gpa, &imported, friction);
                        defer probe.deinit();
                        @memcpy(probe.data.joint_positions, stance);
                        @memset(probe.data.joint_velocities, 0);
                        probe.data.stage = .stale;
                        rbt.forward(probe.model, &probe.data);
                        const foot: u32 = imported.bodyIndex("LeftFoot") orelse return error.NoFoot;
                        const foot_start: Vec = probe.data.body_positions[foot];
                        for (0..120) |_| {
                            _ = try probe.stepToward(stance, 1.0 / 60.0);
                        }
                        const slid: Vec = (probe.data.body_positions[foot] - foot_start) * vec(1, 1, 0);
                        report.print("    floor friction {d:.1}: the left foot slides {d:.3} m along the floor " ++
                            "in 2 s\n", .{ friction, length3(slid) });
                    }
                }
                report.print("\n  R9 early ({t}): the bind pose held 2 s - the hips drift {d:.4} m\n", .{
                    law,
                    drift,
                });
                try expect(drift == drift);
            }

            // R10 EARLY: start every second through the clip; how long does the servo keep up?
            var total: f32 = 0.0;
            var starts: usize = 0;
            var shortest: f32 = 1.0e9;
            var longest: f32 = 0.0;
            var from: usize = 0;
            while (from + 60 < clip.frame_count) : (from += 60) {
                const seconds: f32 = _f32(try run.survive(&clip, from)) * clip.frame_time;
                total += seconds;
                starts += 1;
                shortest = @min(shortest, seconds);
                longest = @max(longest, seconds);
            }
            report.print("  R10 early ({t}), {s}: mean time to failure {d:.2} s " ++
                "(shortest {d:.2}, longest {d:.2})\n", .{
                law,
                name,
                total / _f32(starts),
                shortest,
                longest,
            });
            try expect(starts > 0 and total == total);
        }
    }
}

test "robot_geno: S1 tuning sweep - which settings keep the get-up up longest" {
    // A slow test - a minute of simulation - run when the tuning is revisited (`-Dslow-tests -Dtest-report`).
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing but that its numbers are numbers, so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    // Each setting judged by the get-up's mean time to failure over 17 starts through the clip. Last run:
    // STIFFNESS - stable all the way to 120 Hz on a 60 Hz step (the spring is evaluated at the step's end,
    // through inverse dynamics), but 20 Hz keeps the get-up up longest (3.02 s; 40-120 Hz: 2.5-2.6 s) - a
    // stiffer servo follows the reference harder where it cannot be followed.
    // The model's knobs are set on the parsed model in memory, so the search
    // leaves the fixture alone; the winner is then written into `writeModel` and `servo_gains`.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const getup_bytes: []const u8 = assets.fall_and_get_up.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, getup_bytes);
    defer capture.deinit();

    const Setting = struct {
        armature: f32,
        damping: f32,
        frequency: f32,
        max_acceleration: f32,
        friction: f32,
    };
    const settings = [_]Setting{
        .{ .armature = 0.01, .damping = 0.2, .frequency = 20, .max_acceleration = 3000, .friction = 0.5 },
        .{ .armature = 0.01, .damping = 0.2, .frequency = 20, .max_acceleration = 3000, .friction = 1.0 },
        .{ .armature = 0.01, .damping = 0.2, .frequency = 20, .max_acceleration = 3000, .friction = 2.0 },
        .{ .armature = 0.01, .damping = 0.2, .frequency = 20, .max_acceleration = 3000, .friction = 4.0 },
    };
    for (settings) |setting| {
        for (robot.joints) |*joint| {
            if (joint.kind == .ball) {
                joint.armature = setting.armature;
                joint.damping = setting.damping;
            }
        }
        var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
            .gravity = vec(0, 0, -9.81),
            .timestep = 1.0 / 60.0,
            .max_contacts = 256,
        });
        defer imported.deinit();
        var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
        defer clip.deinit();
        var run: ServoRun = undefined;
        try run.init(gpa, &imported, setting.friction);
        defer run.deinit();
        run.gains.frequency = setting.frequency;
        run.gains.max_acceleration = setting.max_acceleration;
        var total: f32 = 0.0;
        var starts: usize = 0;
        var from: usize = 0;
        while (from + 60 < clip.frame_count) : (from += 60) {
            total += _f32(try run.survive(&clip, from)) * clip.frame_time;
            starts += 1;
        }
        report.print("  sweep: floor friction {d:.1}, armature {d:.2} damping {d:.1} " ++
            "frequency {d:.0} Hz max accel {d:.0}: " ++
            "get-up MTTF {d:.2} s\n", .{
            setting.friction,
            setting.armature,
            setting.damping,
            setting.frequency,
            setting.max_acceleration,
            total / _f32(starts),
        });
        try expect(total == total);
    }
}

test "robot_geno: a restart is a clean start - the same start ends the same way, to the bit" {
    // Determinism, the known answer: run a stretch of the walk, restart at the same frame, run it again -
    // every body must end exactly where it did. Anything carried across the restart (a warm start, a cached
    // contact) shows up here as a difference.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const walk_bytes: []const u8 = assets.walk.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .timestep = 1.0 / 60.0,
        .max_contacts = 256,
    });
    defer imported.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var walk: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, walk_bytes);
    defer walk.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, walk);
    defer clip.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();

    var ends: [2][]f32 = undefined;
    for (&ends) |*end| {
        try run.start(&clip, 0);
        for (1..46) |f| {
            _ = try run.step(&clip, f);
        }
        end.* = try gpa.dupe(f32, run.data.joint_positions);
    }
    defer for (ends) |end| {
        gpa.free(end);
    };
    var differ: usize = 0;
    for (ends[0], ends[1]) |a, b| {
        if (a != b) {
            differ += 1;
        }
    }
    report.print("\n  determinism: 45 steps of the walk, twice from a restart - {d} of {d} numbers differ\n", .{
        differ,
        ends[0].len,
    });
    try expect(differ == 0);
}

/// One way to train SuperTrack on the held T-pose - the knobs that decide whether it is stable.
const HoldRecipe = struct {
    /// Noisy servo steps before any learning: they fill the ring and set the world model's normaliser, so
    /// they must reach the states the policy will later reach - falls included.
    prefill_steps: usize,
    prefill_noise: f32,
    world_rate: f32,
    world_pretrain: usize,
    rounds: usize,
    world_per_round: usize,
    policy_per_round: usize,
    policy_rate: f32,
    /// Exploration while acting, as a fraction of the policy's authority.
    explore: f32,
    /// How many frames the policy is trained through the world model at once - how far ahead it can see its
    /// correction pay off. A topple takes about a second to unfold.
    window: usize = 8,
    /// The penalty on the size of an action.
    w_action: f32 = 0.1,
    /// The penalty on an action's jump from one window step to the next (CAPS temporal smoothness).
    w_smooth: f32 = 0.0,
};

/// What a trial ends with: the losses, and each controller's mean time to failure in the real simulator.
const HoldResult = struct {
    world_loss: f32,
    policy_loss: f32,
    /// Mean time to failure in the real simulator.
    servo: f32,
    policy: f32,
    /// Inside the world model, on held-out windows: the tracking loss with no action and with the policy's,
    /// and the policy's mean action there. Equal losses and a tiny action: the model sees nothing to gain by
    /// acting. A lower loss with the policy but no gain in reality: the model is wrong about what acting does.
    in_model_zero: f32,
    in_model_policy: f32,
    in_model_action: f32,
    /// In the real simulator over `judge_steps`: falls, and the mean tracking reward (DReCon's - higher is
    /// closer to the reference). Falls alone cannot rank two controllers that both stay up.
    servo_falls: u64 = 0,
    policy_falls: u64 = 0,
    servo_reward: f32 = 0.0,
    policy_reward: f32 = 0.0,
    policy_action: f32 = 0.0,
    policy_jitter: f32 = 0.0,
};

/// Judged in the real simulator: a fresh fleet (seed 99), the policy acting noise-free - or zero actions,
/// the servo alone - for `steps`, counting falls and averaging the tracking reward. What `Learner.judge`
/// does, plus the reward it does not report.
/// A controller judged: falls, the mean tracking reward, and - for a policy - how big its actions are and how
/// much they JUMP from one frame to the next (both mean |.| per freedom, in action units). A policy that looks
/// like it is exploding is one whose actions jump: the servo chases a target that moves by the reach every frame.
const Quality = struct { falls: u64, reward: f32, action: f32 = 0.0, jitter: f32 = 0.0 };

fn judgeQuality(
    learner: *latent.Learner,
    steps: usize,
    servo_only: bool,
) !Quality {
    const trained: *robot_track.Fleet = learner.fleet;
    var options: robot_track.Fleet.Options = trained.options;
    options.seed = 99;
    const judge_fleet: *robot_track.Fleet = try .init(learner.gpa, trained.m, trained.clips, options);
    defer judge_fleet.deinit();
    learner.fleet = judge_fleet;
    defer learner.fleet = trained;
    var sum: f64 = 0.0;
    const actions: []f32 = learner.fleet_actions;
    const before: []f32 = try learner.gpa.alloc(f32, actions.len);
    defer learner.gpa.free(before);
    @memset(before, 0.0);
    var size: f64 = 0.0;
    var jump: f64 = 0.0;
    for (0..steps) |k| {
        if (servo_only) {
            @memset(actions, 0.0);
            _ = judge_fleet.step(actions);
        } else {
            learner.act(1, 0.0);
        }
        for (actions, before) |a, b| {
            size += @abs(a);
            if (k > 0) {
                jump += @abs(a - b);
            }
        }
        @memcpy(before, actions);
        for (judge_fleet.rewards[0..options.envs]) |r| {
            sum += r;
        }
    }
    const count: f64 = _f32(steps * actions.len);
    return .{
        .falls = judge_fleet.failed,
        .reward = @floatCast(sum / _f32(steps * options.envs)),
        .action = @floatCast(size / count),
        .jitter = @floatCast(jump / count),
    };
}

/// One trial: Geno's model from its fixture, a 10 s held T-pose, the task's fleet and the CPU learner, both
/// unchanged, trained by `recipe` from `seed`, then judged against the servo alone.
/// What a trial trains on: the held T-pose, or the first `seconds` of a capture - and, optionally, one armature
/// for every joint (2 is what let Geno stand).
const TrialSource = struct {
    /// The capture, as its baked take (`assets.<row>.bytes()`); null for the held T-pose.
    capture: ?[]const u8 = null,
    /// Where the cut starts in the capture, and how long it runs.
    from_seconds: f32 = 0.0,
    seconds: f32 = 10.0,
    /// The fleet's action reach, radians per unit.
    action_scale: f32 = 0.3,
    armature: ?f32 = null,
};

/// Geno's servo, floor and floor rest WITHOUT the gated reward and the task's failure rule - the default reward
/// and limits. The condition the D-phase experiments (D3, D4, D5, S2b) were run and recorded under: their tests
/// keep it, so the numbers in the journal still reproduce, and the difference from `tracking_task` is visible by NAME
/// rather than by a missing line. Moving them to `tracking_task` means re-measuring them; that is its own step.
pub const servo_task: robot_track.Task = .{
    .gains = servo_gains,
    .floor_friction = floor_friction,
    .rest_on_floor = true,
    // His facing at rest, a robot fact like the servo: the probes' directions read it, no reward or limit does.
    .rest_facing = vec(0, -1, 0),
};

/// How long each controller is judged in the real simulator, in frames (20 s).
const judge_steps: usize = 1200;

fn trackTrial(
    gpa: Allocator,
    model_text: []const u8,
    recipe: HoldRecipe,
    seed: u64,
    source: TrialSource,
) !HoldResult {
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    if (source.armature) |armature| {
        for (robot.joints) |*joint| {
            if (joint.kind == .ball) {
                joint.armature = armature;
            }
        }
    }
    const build_options: rbt.Options = physicsOptions();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, build_options);
    defer imported.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var stance: codecs.bvh.Data = try codecs.bvh.parse(gpa, stance_bvh.bytes(), null);
    defer stance.deinit();
    var held: dance.Clip = if (source.capture) |bytes| blk: {
        var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, bytes);
        defer capture.deinit();
        var copied: dance.Clip = try copyClip(gpa, &imported, bind, capture);
        // The cut: `seconds` from `from_seconds` - learning focused where it is wanted.
        const skip: usize = @trunc(source.from_seconds / copied.frame_time);
        if (skip > 0) {
            const nq: usize = copied.nq;
            const keep: usize = copied.frame_count - skip;
            copyForwards(f32, copied.targets[0 .. keep * nq], copied.targets[skip * nq ..][0 .. keep * nq]);
            copyForwards(f32, copied.residual[0..keep], copied.residual[skip..][0..keep]);
            copyForwards(u32, copied.residual_body[0..keep], copied.residual_body[skip..][0..keep]);
            copied.frame_count = keep;
        }
        copied.frame_count = @min(copied.frame_count, trunci(usize, source.seconds / copied.frame_time));
        // Every frame resting ON the floor, not in it (R8a part 5): the fleet's reward and observations use
        // the reference's absolute root height, and a reference sunk into the floor punishes standing on it.
        var probe: rbt.Data = try .init(gpa, &imported.model);
        defer probe.deinit();
        _ = restClipOnFloor(&imported.model, &probe, &copied, 0.001);
        break :blk copied;
    } else try heldClip(gpa, &imported, bind, stance, source.seconds, 1.0 / 60.0);
    defer held.deinit();

    const envs: usize = 8;
    const fleet: *robot_track.Fleet = try .init(gpa, &imported.model, &.{&held}, .{
        .envs = envs,
        .capacity = 256,
        .action_scale = source.action_scale,
        // The D-phase condition (servo, floor, rest; default reward and limits) - see `servo_task`.
        .task = servo_task,
        .seed = seed,
    });
    defer fleet.deinit();
    const noise: []f32 = try gpa.alloc(f32, envs * robot_track.actionSize(&imported.model));
    defer gpa.free(noise);
    var rng: Random.DefaultPrng = .init(seed +% 4);
    for (0..recipe.prefill_steps) |_| {
        for (noise) |*a| {
            a.* = recipe.prefill_noise * rng.random().floatNorm(f32);
        }
        _ = fleet.step(noise);
    }
    const learner: *latent.Learner = try .init(gpa, fleet, .{
        .hidden = 64,
        .window = recipe.window,
        .batch = 16,
        .rate = recipe.policy_rate,
        .w_action = recipe.w_action,
        .w_smooth = recipe.w_smooth,
        .seed = seed,
        .world = .{ .hidden = 64, .steps = 8, .batch = 16, .rate = recipe.world_rate, .seed = seed },
    });
    defer learner.deinit();
    var world_loss: f32 = 0.0;
    var policy_loss: f32 = 0.0;
    for (0..recipe.world_pretrain) |_| {
        if (try learner.world.trainStep(fleet)) |loss| {
            world_loss = loss;
        }
    }
    for (0..recipe.rounds) |_| {
        learner.act(32, recipe.explore);
        for (0..recipe.world_per_round) |_| {
            if (try learner.world.trainStep(fleet)) |loss| {
                world_loss = loss;
            }
        }
        for (0..recipe.policy_per_round) |_| {
            if (try learner.trainPolicy()) |loss| {
                policy_loss = loss;
            }
        }
    }
    const zero: latent.InModel = learner.modelLoss(100, 7, false, recipe.window);
    const acting: latent.InModel = learner.modelLoss(100, 7, true, recipe.window);
    const servo_quality: Quality = try judgeQuality(learner, judge_steps, true);
    const policy_quality: Quality = try judgeQuality(learner, judge_steps, false);
    return .{
        .servo_falls = servo_quality.falls,
        .policy_falls = policy_quality.falls,
        .servo_reward = servo_quality.reward,
        .policy_reward = policy_quality.reward,
        .policy_action = policy_quality.action,
        .policy_jitter = policy_quality.jitter,
        .world_loss = world_loss,
        .policy_loss = policy_loss,
        // Judged over 20 s: `judge` divides environment-steps by failures, so it moves only in whole failures -
        // over its 300-step default, 31 falls read 1.29 s and 32 read 1.25, and a policy delaying every fall
        // by a tenth of a second could not show. Four times the window, four times the resolution.
        .servo = (try learner.judge(judge_steps, 99, true)) orelse 0.0,
        .policy = (try learner.judge(judge_steps, 99, false)) orelse 0.0,
        .in_model_zero = zero.loss,
        .in_model_policy = acting.loss,
        .in_model_action = acting.action,
    };
}

fn holdTrial(
    gpa: Allocator,
    model_text: []const u8,
    recipe: HoldRecipe,
    seed: u64,
) !HoldResult {
    return trackTrial(gpa, model_text, recipe, seed, .{});
}

/// The recipe first tried (Sep 23): unstable across seeds - seed 1 held 2.67 s, seed 2 0.43.
const first_recipe: HoldRecipe = .{
    .prefill_steps = 150,
    .prefill_noise = 0.1,
    .world_rate = 1.0e-3,
    .world_pretrain = 1000,
    .rounds = 60,
    .world_per_round = 8,
    .policy_per_round = 8,
    .policy_rate = 3.0e-4,
    .explore = 0.3,
};

/// S2's first stabilising recipe: a normaliser that has seen falls (a longer, noisier prefill), a gentler
/// world model that keeps up (a lower rate, twice the updates), and a slower policy (so it exploits the
/// model's mistakes less quickly). Budgeted for two seeds to a call.
const steady_recipe: HoldRecipe = .{
    .prefill_steps = 400,
    .prefill_noise = 0.3,
    .world_rate = 3.0e-4,
    .world_pretrain = 600,
    .rounds = 30,
    .world_per_round = 16,
    .policy_per_round = 8,
    .policy_rate = 1.0e-4,
    .explore = 0.3,
};

const hold_seeds = [_]u64{1};

/// The stable world again, and a policy that can SEE its correction pay off: a 32-frame window (half a
/// second, the SuperTrack paper's) instead of 8 - within 0.13 s no correction to a topple pays, so a stable
/// model rightly taught the policy to do nothing - and the learner's default action penalty (0.01).
const farsighted_recipe: HoldRecipe = .{
    .prefill_steps = 400,
    .prefill_noise = 0.3,
    .world_rate = 3.0e-4,
    .world_pretrain = 600,
    .rounds = 20,
    .world_per_round = 16,
    .policy_per_round = 8,
    .policy_rate = 3.0e-4,
    .explore = 0.3,
    .window = 32,
    .w_action = 0.01,
};

/// Which recipe the T-pose test runs, and over which seeds. (`first_recipe` stays as the baseline row.)
const hold_recipe: HoldRecipe = farsighted_recipe;

test "robot_geno: S0 - SuperTrack learns to hold Geno's T-pose, headless" {
    // The first SuperTrack test on Geno: the CPU learner and the task's fleet, both unchanged - the fleet
    // takes any model and any clip - holding the T-pose, which the servo alone cannot (it tips over). A
    // policy that holds it longer than the servo has learned the balance a spring lacks. Reported, not
    // asserted: one seed is an anecdote, so each recipe runs over several, and the plan keeps the table.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing but that its numbers are numbers, so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    for (hold_seeds) |seed| {
        const result: HoldResult = try holdTrial(gpa, model_text, hold_recipe, seed);
        report.print("\n  S0 seed {d}: world loss {d:.3}, policy loss {d:.3}; " ++
            "time to failure: servo {d:.2} s, " ++
            "policy {d:.3} s ({d:.0} and {d:.0} falls);\n" ++
            "  in the model: tracking loss {d:.4} doing nothing, {d:.4} with the policy, " ++
            "its mean action {d:.4}", .{
            seed,
            result.world_loss,
            result.policy_loss,
            result.servo,
            result.policy,
            _f32(judge_steps * 8) / (result.servo * 60.0),
            _f32(judge_steps * 8) / (result.policy * 60.0),
            result.in_model_zero,
            result.in_model_policy,
            result.in_model_action,
        });
        try expect(result.world_loss == result.world_loss and result.policy_loss == result.policy_loss);
    }
}

/// The stable world of `steady_recipe` - its losses settled (world 0.119) where the first recipe's diverged -
/// with the policy given its pace back: `steady_recipe` alone left it at zero (it tied the servo exactly).
const committed_recipe: HoldRecipe = .{
    .prefill_steps = 400,
    .prefill_noise = 0.3,
    .world_rate = 3.0e-4,
    .world_pretrain = 600,
    .rounds = 30,
    .world_per_round = 16,
    .policy_per_round = 16,
    .policy_rate = 3.0e-4,
    .explore = 0.3,
};

comptime {
    _ = first_recipe;
    _ = steady_recipe;
    _ = committed_recipe;
}

/// The SAC trial's training time, in milliseconds.
const sac_budget_ms: i96 = 110_000;

test "robot_geno: S2b - SAC holds Geno's T-pose, model-free" {
    // The critic-based model-free baseline: robot_gym's SAC agent, unchanged, acting in DReCon's layer on
    // Geno (its watched and actuated bodies, its action filter) on the held T-pose. No world model anywhere:
    // if early training cannot trust one, this family must carry it. One update per fleet step - one per
    // eight transitions - is what one CPU core affords; DroQ's twenty per transition would not fit here.
    // Judged like PPO: episode length with the mean action, against the servo alone, over 1,200 steps.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing but that its numbers are numbers, so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var threaded: Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const io: Io = threaded.io();
    const model_text: []const u8 = assets.geno_xml.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    const build_options: rbt.Options = physicsOptions();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, build_options);
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var stance: codecs.bvh.Data = try codecs.bvh.parse(gpa, stance_bvh.bytes(), null);
    defer stance.deinit();
    var held: dance.Clip = try heldClip(gpa, &imported, bind, stance, 10.0, 1.0 / 60.0);
    defer held.deinit();

    const envs: usize = 8;
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&held}, .{
        .envs = envs,
        .capacity = 16,
        // The D-phase condition, and this test never rested its resets on the floor - kept exactly as recorded.
        .task = blk: {
            var recorded: robot_track.Task = servo_task;
            recorded.rest_on_floor = false;
            break :blk recorded;
        },
    });
    defer fleet.deinit();
    var subset: robot_policy.Subset = try robot_policy.subsetFor(
        gpa,
        m,
        imported.names,
        &drecon_watched,
        &drecon_actuated,
    );
    defer subset.deinit(gpa);
    var controller: robot_policy.Controller = try .init(gpa, m, subset, envs, .{});
    defer controller.deinit();
    const n_obs: usize = robot_policy.observationSize(subset);
    const n_act: usize = subset.dofs;
    const agent: *robot_gym.SacAgent = try .init(gpa, n_obs, n_act, .{ .hidden = 64, .batch = 128, .warmup = 1000 });
    defer agent.deinit();
    var sim_state: robot_track.State = try .init(gpa, m.body_count);
    defer sim_state.deinit(gpa);
    var views: robot_policy.Views = try .init(gpa, m);
    defer views.deinit(gpa);
    const obs: []f32 = try gpa.alloc(f32, envs * n_obs);
    defer gpa.free(obs);
    const next: []f32 = try gpa.alloc(f32, envs * n_obs);
    defer gpa.free(next);
    const applied: []f32 = try gpa.alloc(f32, envs * n_act);
    defer gpa.free(applied);

    const Observer = struct {
        fn all(
            model: *rbt.Model,
            f: *robot_track.Fleet,
            sub: robot_policy.Subset,
            c: *robot_policy.Controller,
            sim: *robot_track.State,
            seen: *robot_policy.Views,
            out: []f32,
            size: usize,
        ) void {
            for (0..f.options.envs) |env| {
                robot_track.stateOf(model, &f.data[env], sim);
                const row: []f32 = out[env * size ..][0..size];
                const clip: *const dance.Clip = f.clips[f.clip_of[env]];
                robot_policy.observeFrom(model, sub, f, clip, f.frame[env], sim.*, seen, c.lastAction(env), row);
            }
        }
    };
    Observer.all(m, fleet, subset, &controller, &sim_state, &views, obs, n_obs);
    const started: Io.Timestamp = Io.Clock.now(.awake, io);
    var transitions: usize = 0;
    while (true) {
        const elapsed: i96 = Io.Clock.now(.awake, io).nanoseconds - started.nanoseconds;
        if (@divTrunc(elapsed, 1_000_000) > sac_budget_ms) {
            break;
        }
        for (0..envs) |env| {
            agent.act(obs[env * n_obs ..][0..n_obs], applied[env * n_act ..][0..n_act], false);
        }
        _ = fleet.step(controller.apply(applied));
        Observer.all(m, fleet, subset, &controller, &sim_state, &views, next, n_obs);
        for (0..envs) |env| {
            try agent.remember(
                obs[env * n_obs ..][0..n_obs],
                applied[env * n_act ..][0..n_act],
                fleet.rewards[env],
                next[env * n_obs ..][0..n_obs],
                fleet.dones[env],
            );
            if (fleet.dones[env]) {
                controller.forget(env);
            }
        }
        transitions += envs;
        try agent.update();
        @memcpy(obs, next);
    }

    // Judged: the mean action, then the servo alone, each over 1,200 steps of the same fleet.
    var lengths: [2]f32 = undefined;
    for (0..2) |k| {
        var ended: usize = 0;
        var frames: usize = 0;
        var running: [8]usize = @splat(0);
        for (0..1200) |_| {
            Observer.all(m, fleet, subset, &controller, &sim_state, &views, obs, n_obs);
            for (0..envs) |env| {
                const slot: []f32 = applied[env * n_act ..][0..n_act];
                if (k == 0) {
                    agent.act(obs[env * n_obs ..][0..n_obs], slot, true);
                } else {
                    @memset(slot, 0.0);
                }
            }
            _ = fleet.step(controller.apply(applied));
            for (0..envs) |env| {
                running[env] += 1;
                if (fleet.dones[env]) {
                    ended += 1;
                    frames += running[env];
                    running[env] = 0;
                    controller.forget(env);
                }
            }
        }
        lengths[k] = if (ended > 0) _f32(frames) / _f32(ended) else 1200.0;
    }
    report.print("\n  SAC on Geno's T-pose, {d} s ({d} transitions): judged {d:.1} frames an episode | " ++
        "servo alone {d:.1}\n", .{ @divTrunc(sac_budget_ms, 1000), transitions, lengths[0], lengths[1] });
    try expect(lengths[0] == lengths[0]);
}

test "robot_geno: S2c - the T-pose HOLDS: standing armature and the capture-point reflex" {
    // The standing result, guarded. In this servo a joint's strength is its free-flight inertia (torque =
    // inertia x the spring's acceleration), so `standing_armature` on every joint makes each as strong as the
    // load it carries standing; the reflex leans the body back through the ankles when its capture point
    // drifts ahead of the feet. Neither alone holds (armature alone ~1.2 s, the reflex alone ~1.0 s). The
    // reflex has a window: 2-4 holds, 8 over-corrects into a wobble. Known answer: gain 3 holds all 10 s.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = standing_armature;
        }
    }
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .timestep = 1.0 / 60.0,
        .max_contacts = 256,
    });
    defer imported.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var stance: codecs.bvh.Data = try codecs.bvh.parse(gpa, stance_bvh.bytes(), null);
    defer stance.deinit();
    var held: dance.Clip = try heldClip(gpa, &imported, bind, stance, 10.0, 1.0 / 60.0);
    defer held.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    for ([_]f32{ 0.0, 2.0, 3.0, 4.0, 8.0 }) |gain| {
        run.balance_gain = gain;
        const seconds: f32 = _f32(try run.survive(&held, 0)) * held.frame_time;
        report.print("{s}  standing armature, reflex gain {d:.0}: the T-pose held {d:.2} s\n", .{
            if (gain == 0.0) "\n" else "",
            gain,
            seconds,
        });
        if (gain == 3.0) {
            try expect(seconds > 9.5);
        }
    }
}

test "robot_geno: the dance's first 5 s - the servo alone, with light joints and with armature 2" {
    // Armature 2 everywhere let Geno stand; the dance is FAST, and heavier joints swing slower. Before training
    // on either robot: the servo alone on the dance's first 5 s, starting every half second.
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dtest-report` - and not in every `zig build test`. See `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    for ([_]f32{ joint_armature, 2.0 }) |armature| {
        var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
        defer doc.deinit();
        var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
        defer robot.deinit();
        for (robot.joints) |*joint| {
            if (joint.kind == .ball) {
                joint.armature = armature;
            }
        }
        var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
            .gravity = vec(0, 0, -9.81),
            .timestep = 1.0 / 60.0,
            .max_contacts = 256,
        });
        defer imported.deinit();
        var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
        defer clip.deinit();
        clip.frame_count = 300;
        var run: ServoRun = undefined;
        try run.init(gpa, &imported, floor_friction);
        defer run.deinit();
        for ([_]bool{ false, true }) |feedforward| {
            run.gains.velocity_feedforward = feedforward;
            var total: f32 = 0.0;
            var starts: usize = 0;
            var from: usize = 0;
            while (from + 30 < clip.frame_count) : (from += 30) {
                total += _f32(try run.survive(&clip, from)) * clip.frame_time;
                starts += 1;
            }
            report.print("{s}  dance, first 5 s, armature {d:.2}, {s}: the servo alone keeps up " ++
                "{d:.2} s on average ({d} starts)\n", .{
                if (armature == joint_armature and !feedforward) "\n" else "",
                armature,
                if (feedforward) "feedforward" else "zero-velocity damping",
                total / _f32(starts),
                starts,
            });
            try expect(total == total);
        }
    }
}

/// The armature the dance trial's robot gets - chosen by the servo-alone comparison above: armature 2 costs
/// the dance nothing (1.26 s against 1.24) and lets the robot stand.
const dance_armature: ?f32 = 2.0;

test "robot_geno: S0 dance - SuperTrack on the dance's first 5 s" {
    // Back to SuperTrack, on the dance - the first 5 s only - with the stable recipe, judged over 20 s.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing but that its numbers are numbers, so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    // First result (Sep 23, seed 1): the servo alone NEVER failed in 20 s x 8 environments by the fleet's fall
    // criterion (judge returns null: printed as 0) - the policy failed 10 times (16 s). In the model it cut the
    // tracking loss 19%: exploitation again. The dance needs a tracking-QUALITY judge, not only falls.
    const result: HoldResult = try trackTrial(gpa, model_text, farsighted_recipe, 1, .{
        .capture = dance_bytes,
        .seconds = 5.0,
        .armature = dance_armature,
    });
    report.print("\n  S0 dance (first 5 s, armature {?d:.2}): world loss {d:.3}, policy loss {d:.3};\n" ++
        "  real simulator, {d} steps x 8: servo {d} falls, mean reward {d:.4} | " ++
        "policy {d} falls, mean reward {d:.4};\n" ++
        "  in the model {d:.4} doing nothing, {d:.4} with the policy\n", .{
        dance_armature,
        result.world_loss,
        result.policy_loss,
        judge_steps,
        result.servo_falls,
        result.servo_reward,
        result.policy_falls,
        result.policy_reward,
        result.in_model_zero,
        result.in_model_policy,
    });
    try expect(result.world_loss == result.world_loss);
}

test "robot_geno: D1 - save and restore: two rollouts from one moment are identical" {
    // The sampling planner's foundation: every candidate plan must start from the SAME moment. Known answers:
    // two 20-step rollouts from one restore are bit-identical; and the drift from the run that never stopped
    // (restore forgets warm starts and cached contacts) is measured, to know what the planner's rollouts cost.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .timestep = 1.0 / 60.0,
        .max_contacts = 256,
    });
    defer imported.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
    defer clip.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    var moment: ServoRun.Snapshot = try .init(gpa, run.model);
    defer moment.deinit(gpa);
    const nq: usize = run.model.coordinate_count;
    const outcomes: []f32 = try gpa.alloc(f32, 3 * nq);
    defer gpa.free(outcomes);

    try run.start(&clip, 0);
    for (0..30) |f| {
        _ = try run.step(&clip, f);
    }
    run.save(&moment);
    // The run that never stopped, then two rollouts from the restored moment.
    for (0..3) |k| {
        if (k > 0) {
            run.restore(&moment);
        }
        for (30..50) |f| {
            _ = try run.step(&clip, f);
        }
        @memcpy(outcomes[k * nq ..][0..nq], run.data.joint_positions);
    }
    var identical: usize = 0;
    var drift: f32 = 0.0;
    for (0..nq) |i| {
        if (outcomes[nq + i] == outcomes[2 * nq + i]) {
            identical += 1;
        }
    }
    for (0..3) |axis| {
        drift = @max(drift, @abs(outcomes[axis] - outcomes[nq + axis]));
    }
    report.print("\n  D1 restore: {d} of {d} numbers identical across two rollouts; the restored rollout's root " ++
        "drifts {d:.2} mm from the run that never stopped, after 20 steps\n", .{ identical, nq, drift * 1000.0 });
    try expect(identical == nq);
}

test "robot_geno: a restart rests on the floor - no jump, no spin" {
    // Observed on a phone: "he jumps up and spins quickly on resets". A copied pose puts feet INTO the floor,
    // and the contact solver throws the overlap out in one step. Known answers, on the walk's first frame:
    // the penetration before the lift; the lowest point after it exactly 1 mm clear; and the first ten
    // steps' largest vertical speed and spin rate without and with the lift.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .timestep = 1.0 / 60.0,
        .max_contacts = 256,
    });
    defer imported.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    // The page's own walk.
    const walk_bytes: []const u8 = assets.walk.bytes();
    var walk: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, walk_bytes);
    defer walk.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, walk);
    defer clip.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    for ([_]bool{ false, true }) |lifted| {
        run.rest_on_floor = lifted;
        try run.start(&clip, 0);
        const lowest: f32 = rbt.lowestPoint(run.model, &run.data);
        var jump: f32 = 0.0;
        var spin: f32 = 0.0;
        for (0..10) |f| {
            _ = try run.step(&clip, f);
            jump = @max(jump, run.data.joint_velocities[2]);
            spin = @max(
                spin,
                length3(vec(run.data.joint_velocities[3], run.data.joint_velocities[4], run.data.joint_velocities[5])),
            );
        }
        report.print("{s}  restart {s}: lowest point {d:.1} mm; first ten steps: up to {d:.2} m/s upward, " ++
            "{d:.2} rad/s of spin\n", .{
            if (lifted) "" else "\n",
            if (lifted) "rested on the floor" else "as copied",
            lowest * 1000.0,
            jump,
            spin,
        });
        if (lifted) {
            try expect(@abs(lowest - 0.001) < 1.0e-5);
        }
    }
}

test "robot_geno: a launch at a random dance frame - every body onto the next frame" {
    // The check: reset at a random frame of the dance and verify the guy is LAUNCHED correctly. Known answer: the
    // launch velocities, integrated for one frame, carry every body onto the reference's next frame - to float
    // precision, since the velocity IS the engine's tangent difference of the two frames. Then the physical
    // launch - one real step, gravity, contacts and servo - against the same next frame, and the same launched
    // at rest: a moving body launched still lags by its own speed times a frame.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .timestep = 1.0 / 60.0,
        .max_contacts = 256,
    });
    defer imported.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
    defer clip.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    const m: *const rbt.Model = run.model;
    var probe: rbt.Data = try .init(gpa, m);
    defer probe.deinit();
    var next: rbt.Data = try .init(gpa, m);
    defer next.deinit();
    var before_frame: rbt.Data = try .init(gpa, m);
    defer before_frame.deinit();
    var rng: Random.DefaultPrng = .init(7);
    var worst_kinematic: f32 = 0.0;
    for (0..5) |_| {
        const f: usize = 1 + rng.random().uintLessThan(usize, clip.frame_count - 3);
        const Variant = struct { moving: bool, feedforward: bool, collide: bool = true };
        const variants = [_]Variant{
            .{ .moving = true, .feedforward = true },
            .{ .moving = true, .feedforward = false },
            .{ .moving = false, .feedforward = false },
            .{ .moving = true, .feedforward = true, .collide = false },
        };
        var misses: [4]struct { worst: f32, mean: f32, body: usize } = undefined;
        for (variants, 0..) |variant, k| {
            const moving: bool = variant.moving;
            run.gains.velocity_feedforward = variant.feedforward;
            run.collide = variant.collide;
            try run.start(&clip, f);
            if (!moving) {
                @memset(run.data.joint_velocities, 0.0);
            }
            // The reference's next frame, with the same lift onto the floor.
            @memcpy(next.joint_positions, clip.targets[(f + 1) * clip.nq ..][0..clip.nq]);
            next.joint_positions[2] += run.lift;
            next.stage = .stale;
            rbt.forward(m, &next);
            if (moving) {
                // The kinematic known answer: the launch velocity is the backward difference INTO frame f, so
                // one frame of it BACKWARD lands every body on frame f-1 (lifted like f).
                @memcpy(probe.joint_positions, run.data.joint_positions);
                rbt.integratePos(m, probe.joint_positions, run.data.joint_velocities, -clip.frame_time);
                probe.stage = .stale;
                rbt.forward(m, &probe);
                @memcpy(before_frame.joint_positions, clip.targets[(f - 1) * clip.nq ..][0..clip.nq]);
                before_frame.joint_positions[2] += run.lift;
                before_frame.stage = .stale;
                rbt.forward(m, &before_frame);
                for (1..m.body_count) |b| {
                    worst_kinematic = @max(
                        worst_kinematic,
                        length3(probe.body_positions[b] - before_frame.body_positions[b]),
                    );
                }
            }
            // The physical launch: one real step.
            _ = try run.step(&clip, f + 1);
            var worst: f32 = 0.0;
            var sum: f32 = 0.0;
            var worst_body: usize = 0;
            for (1..m.body_count) |b| {
                const miss: f32 = length3(run.data.body_positions[b] - next.body_positions[b]);
                sum += miss;
                if (miss > worst) {
                    worst = miss;
                    worst_body = b;
                }
            }
            misses[k] = .{ .worst = worst, .mean = sum / _f32(m.body_count - 1), .body = worst_body };
        }
        report.print("{s}  dance frame {d}, one real step's miss of the next frame (mean / worst, mm): " ++
            "feedforward {d:.1} / {d:.1} ({s}) | zero-velocity servo {d:.1} / {d:.1} | launched at rest " ++
            "{d:.1} / {d:.1} | feedforward, no contacts {d:.1} / {d:.1} ({s})\n", .{
            if (worst_kinematic == 0.0) "\n" else "",
            f,
            misses[0].mean * 1000.0,
            misses[0].worst * 1000.0,
            imported.names[misses[0].body],
            misses[1].mean * 1000.0,
            misses[1].worst * 1000.0,
            misses[2].mean * 1000.0,
            misses[2].worst * 1000.0,
            misses[3].mean * 1000.0,
            misses[3].worst * 1000.0,
            imported.names[misses[3].body],
        });
    }
    report.print("  the launch velocities, integrated one frame BACKWARD, land every body within {d:.4} mm " ++
        "of the frame before\n", .{
        worst_kinematic * 1000.0,
    });
    try expect(worst_kinematic < 1.0e-4);
}

test "robot_geno: the whole 30 s dance - the servo alone, strong joints, with and without feedforward" {
    // With standing armature and clean starts (rested on the floor, launched with the reference's velocity),
    // the servo alone keeps up with the dance's first 5 s from every start - a ceiling that hides whether the
    // servo's velocity feedforward helps. So the whole 30 s, a start every 2 s, each run capped by the clip's
    // end: how long it keeps up (hips within 35 cm), and the fraction of starts that reach the end.
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dtest-report` - and not in every `zig build test`. See `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = standing_armature;
        }
    }
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .timestep = 1.0 / 60.0,
        .max_contacts = 256,
    });
    defer imported.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
    defer clip.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    for ([_]bool{ false, true }) |feedforward| {
        run.gains.velocity_feedforward = feedforward;
        var total: f32 = 0.0;
        var starts: usize = 0;
        var to_the_end: usize = 0;
        var from: usize = 0;
        while (from + 60 < clip.frame_count) : (from += 120) {
            const frames: usize = try run.survive(&clip, from);
            total += _f32(frames) * clip.frame_time;
            starts += 1;
            if (from + frames + 1 >= clip.frame_count) {
                to_the_end += 1;
            }
        }
        report.print("{s}  the whole dance, {s}: keeps up {d:.2} s on average; {d} of {d} starts reach the end\n", .{
            if (feedforward) "" else "\n",
            if (feedforward) "feedforward" else "zero-velocity damping",
            total / _f32(starts),
            to_the_end,
            starts,
        });
        try expect(total == total);
    }
}

test "robot_geno: the dance's contacts - which pairs collide, beyond the feet on the floor" {
    // One real step can throw a limb 20 mm at some dance frames, and 6.7 without contacts - contacts do it.
    // Only pairs overlapping AT REST are excluded, so a dance that crosses an arm over the body collides
    // where the capture's actor did not. Launch at 60 frames across the whole dance, step once, and tally:
    // robot-robot pairs (how often, how deep), and any body but a foot or toe touching the floor.
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dtest-report` - and not in every `zig build test`. See `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = standing_armature;
        }
    }
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .timestep = 1.0 / 60.0,
        .max_contacts = 256,
    });
    defer imported.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
    defer clip.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    const nbody: usize = run.model.body_count;
    const counts: []u32 = try gpa.alloc(u32, nbody * nbody);
    defer gpa.free(counts);
    @memset(counts, 0);
    const deepest: []f32 = try gpa.alloc(f32, nbody * nbody);
    defer gpa.free(deepest);
    @memset(deepest, 0.0);
    const floor_touch: []u32 = try gpa.alloc(u32, nbody);
    defer gpa.free(floor_touch);
    @memset(floor_touch, 0);
    var frames: usize = 0;
    var f: usize = 0;
    while (f + 1 < clip.frame_count) : (f += 30) {
        try run.start(&clip, f);
        _ = try run.step(&clip, f + 1);
        frames += 1;
        for (run.bridge.events[0..run.bridge.event_count]) |event| {
            const a: usize = event.robot_body;
            const b: usize = event.other_body;
            if (b == rbt.world_body) {
                const name: []const u8 = imported.names[a];
                const foot: bool = indexOf(u8, name, "Foot") != null or
                    indexOf(u8, name, "Toe") != null;
                if (!foot) {
                    floor_touch[a] += 1;
                }
                continue;
            }
            const lo: usize = @min(a, b);
            const hi: usize = @max(a, b);
            counts[lo * nbody + hi] += 1;
            deepest[lo * nbody + hi] = @max(deepest[lo * nbody + hi], event.depth);
        }
    }
    report.print("\n  the dance's self-contacts over {d} launched frames " ++
        "(pair: contact points, deepest mm):\n", .{frames});
    var any: bool = false;
    for (0..nbody) |lo| {
        for (lo + 1..nbody) |hi| {
            const n: u32 = counts[lo * nbody + hi];
            if (n > 0) {
                any = true;
                report.print("    {s} - {s}: {d}, {d:.1} mm\n", .{
                    imported.names[lo],
                    imported.names[hi],
                    n,
                    deepest[lo * nbody + hi] * 1000.0,
                });
            }
        }
    }
    for (0..nbody) |b| {
        if (floor_touch[b] > 0) {
            report.print("    floor - {s}: {d}\n", .{ imported.names[b], floor_touch[b] });
        }
    }
    // What excluding them buys: the servo alone over the whole dance, with the model's exclusions (pairs
    // overlapping at rest) and with every pair found above added (pairs the REFERENCE makes overlap).
    var found: ArrayList([2]u32) = .empty;
    defer found.deinit(gpa);
    try found.appendSlice(gpa, imported.model.exclude_pairs);
    for (0..nbody) |lo| {
        for (lo + 1..nbody) |hi| {
            if (counts[lo * nbody + hi] > 0) {
                try found.append(gpa, .{ @intCast(lo), @intCast(hi) });
            }
        }
    }
    const original: []const [2]u32 = imported.model.exclude_pairs;
    defer imported.model.exclude_pairs = original;
    for ([_]bool{ false, true }) |widened| {
        imported.model.exclude_pairs = if (widened) found.items else original;
        var trial: ServoRun = undefined;
        try trial.init(gpa, &imported, floor_friction);
        defer trial.deinit();
        var total: f32 = 0.0;
        var starts: usize = 0;
        var from: usize = 0;
        while (from + 60 < clip.frame_count) : (from += 120) {
            total += _f32(try trial.survive(&clip, from)) * clip.frame_time;
            starts += 1;
        }
        report.print("  the whole dance, servo alone, {d} excluded pairs: keeps up {d:.2} s on average\n", .{
            imported.model.exclude_pairs.len,
            total / _f32(starts),
        });
    }
    try expect(frames > 0 and (any or !any));
}

test "robot_geno: the clip's per-frame lift - frames resting on the floor, not in it" {
    // R8a part 5. Known answers: after the lift no frame of the dance pierces the floor; and what it buys - the
    // servo alone over the whole dance (standing armature, clean starts), raw copy against lifted.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = standing_armature;
        }
    }
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .timestep = 1.0 / 60.0,
        .max_contacts = 256,
    });
    defer imported.deinit();
    const m: *const rbt.Model = &imported.model;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    var probe: rbt.Data = try .init(gpa, m);
    defer probe.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    for ([_]bool{ false, true }) |lifted| {
        var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
        defer clip.deinit();
        if (lifted) {
            const raise: Raise = restClipOnFloor(m, &probe, &clip, 0.001);
            var deepest: f32 = 1.0;
            for (0..clip.frame_count) |f| {
                @memcpy(probe.joint_positions, clip.targets[f * clip.nq ..][0..clip.nq]);
                probe.stage = .stale;
                rbt.kinematics(m, &probe);
                deepest = @min(deepest, rbt.lowestPoint(m, &probe));
            }
            report.print("  lifted {d} of {d} frames, by up to {d:.1} mm; now the lowest point of any frame " ++
                "is {d:.2} mm above the floor\n", .{
                raise.frames,
                clip.frame_count,
                raise.most * 1000.0,
                deepest * 1000.0,
            });
            try expect(deepest > 0.0009);
        }
        var total: f32 = 0.0;
        var starts: usize = 0;
        var from: usize = 0;
        while (from + 60 < clip.frame_count) : (from += 120) {
            total += _f32(try run.survive(&clip, from)) * clip.frame_time;
            starts += 1;
        }
        report.print("{s}  the whole dance, servo alone, {s}: keeps up {d:.2} s on average\n", .{
            if (lifted) "" else "\n",
            if (lifted) "clip lifted onto the floor" else "clip as copied",
            total / _f32(starts),
        });
    }
}

/// The planners swept: the offset limit (radians per degree of freedom) and whether MPPI averages the candidates.
/// Measured before (predictive sampling): unlimited 4.74 s, 0.6 rad 4.45 s, 0.3 rad 2.46 s.
/// MPPI at temperature 0.1 (Sep 25): 3.19 s against predictive sampling's 4.67 - averaging 16 DIFFERENT good
/// plans blurs them. The temperature is the dial toward the argmax: at 0.03 MPPI is the best controller yet,
/// 4.88 s - the few best candidates averaged, the lone sample's noise gone.
/// With DReCon's filter (0.2) at the same raw sigma and reach, both halve (Sep 25): predictive sampling 2.05 s,
/// MPPI 2.31 - the filter passes a fifth of each change, so candidates barely differ in what the body receives.
/// A planner acting through the filter must push its RAW offsets harder, as a DReCon policy learns to.
const PlannerVariant = struct {
    limit: f32,
    mppi: bool,
    temperature: f32 = 0.1,
    filter: f32 = 1.0,
    sigma: f32 = 0.3,
    decimation: u32 = 1,
    markov: bool = false,
    iterations: u32 = 1,
    height_weight: f32 = 0.0,
    up_weight: f32 = 0.0,
    height_tolerance: f32 = 0.0,
    up_tolerance: f32 = 0.0,
    root_height_weight: f32 = 0.0,
    axis: bool = false,
    posture: bool = false,
};

/// Pushed twice as hard (raw sigma 0.6, reach 1.2): **5.01 s - the best controller measured**, smooth AND strong;
/// at sigma 1.0 / reach 2.0: 4.12 s. The teacher from here on.
/// On DReCon's clock (a decision every 2 steps): 3.48 s at reach 1.2 - its raw offsets 0.34 rad on average, 56%
/// past 0.2, 21% past 0.6. The student's scale goes to 0.6 rad a unit (actions in [-1, 1]); so
/// the teacher is capped at 0.6 too, every label expressible.
/// Capped at 0.6 it collapses: 1.34 s (sigma 0.6), 1.46 s (0.4) - through a 0.2 filter at 30 Hz a strong
/// correction NEEDS a large raw command. So the student's raw reach is 1.2 rad (scale 1.2, actions in [-1, 1]).
/// The MEMORYLESS teacher (plans from the filter's state, not a carried plan), 1 and 2 MPPI iterations a decision -
/// against the carried-plan teacher's 3.48 s. Measured (Sep 25): 1 iteration 1.52 s; **2 iterations 3.65 s** - the
/// best teacher on DReCon's clock, and every label a function of what the student observes. D5's teacher.
/// ONE teacher for every clip : gravity on the body's AXIS only - hips, spine, neck, head - at full
/// weight, unhinged, the task's own model (standing armature). Every body's height halved the dance (1.87 s).
const planner_variants = [_]PlannerVariant{
    .{
        .limit = 1.2,
        .mppi = true,
        .temperature = 0.03,
        .filter = 0.2,
        .sigma = 0.6,
        .decimation = 2,
        .markov = true,
        .iterations = 2,
        .height_weight = 1.0,
        .up_weight = 0.3,
        .axis = true,
        .posture = true,
    },
};

const planner_options: Planner.Options = .{ .samples = 16, .horizon = 15, .knots = 3, .sigma = 0.3 };

/// Geno's AXIS: the chain from the hips to the head (names this robot lacks are skipped where they are used).
pub const axis_bodies = [_][]const u8{ "Hips", "Spine", "Spine1", "Spine2", "Spine3", "Neck", "Neck1", "Head" };

/// D1's trial: where in the dance it starts (where the servo alone falls - the first 5 s it already keeps up
/// with), how long a run may last, and the planner's budget.
const planner_starts = [_]usize{ 360, 720, 1080, 1440 };

const planner_cap: usize = 300;

test "robot_geno: D1 - predictive sampling over the true simulator, against the servo alone" {
    // The teacher that cannot exploit: every candidate played out in the real physics. Known answer to beat:
    // the servo alone, from the same starts in the dance, each run capped at `planner_cap` frames.
    // Measured (Sep 24, release): from frames 360/720/1080/1440, capped at 5 s - sigma 0.1: 3.21 s on average,
    // sigma 0.2: 4.43 s, sigma 0.3: all four reach the cap (servo alone 0.92 s). The whole dance from frame 0,
    // one unbroken run: planned 17.05 s, servo alone 6.65 s (about 73 s of CPU) - scored in world positions it
    // ENDED lost (heading 31 deg off, shape 547 mm off); scored shape-first (root frame) + 0.3 x the root's miss:
    // 15.05 s, ending with heading 4 deg off and shape 148 mm off - far truer to the dance, kept.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing but that its numbers are numbers, so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = standing_armature;
        }
    }
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .timestep = 1.0 / 60.0,
        .max_contacts = 256,
    });
    defer imported.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
    defer clip.deinit();
    var lift_probe: rbt.Data = try .init(gpa, &imported.model);
    defer lift_probe.deinit();
    _ = restClipOnFloor(&imported.model, &lift_probe, &clip, 0.001);
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    // One sweep over the offset LIMIT - the reach a policy would need to imitate this teacher.
    for (planner_variants) |variant| {
        const limit: f32 = variant.limit;
        var limited: Planner.Options = planner_options;
        limited.limit = limit;
        limited.mppi = variant.mppi;
        limited.temperature = variant.temperature;
        limited.filter = variant.filter;
        limited.sigma = variant.sigma;
        limited.decimation = variant.decimation;
        limited.markov = variant.markov;
        limited.iterations = variant.iterations;
        limited.height_weight = variant.height_weight;
        limited.up_weight = variant.up_weight;
        limited.height_tolerance = variant.height_tolerance;
        limited.up_tolerance = variant.up_tolerance;
        limited.root_height_weight = variant.root_height_weight;
        if (variant.axis) {
            limited.height_bodies = &axis_bodies;
        }
        limited.posture_gate = variant.posture;
        var planner: Planner = try .init(gpa, &run, &imported, limited);
        defer planner.deinit();
        var servo_total: f32 = 0.0;
        var planned_total: f32 = 0.0;
        for (planner_starts) |from| {
            const servo: usize = @min(try run.survive(&clip, from), planner_cap);
            const planned: usize = try planner.survive(&clip, from, planner_cap);
            servo_total += _f32(servo) * clip.frame_time;
            planned_total += _f32(planned) * clip.frame_time;
            // How the planned run ENDED: wandered (the hips far across the floor, the body upright and in shape)
            // or fell (the hips dropped, the shape lost)? Against the clip's frame at the end.
            {
                const m: *const rbt.Model = run.model;
                const g: usize = @min(from + planned, clip.frame_count - 1);
                @memcpy(lift_probe.joint_positions, clip.targets[g * m.coordinate_count ..][0..m.coordinate_count]);
                lift_probe.stage = .stale;
                rbt.kinematics(m, &lift_probe);
                const hips_off: Vec = run.data.body_positions[run.hips] - lift_probe.body_positions[run.hips];
                // The pose in each root's OWN frame - heading removed - and the heading difference itself.
                const sim_root: Quat = run.data.body_orientations[run.hips];
                const ref_root: Quat = lift_probe.body_orientations[run.hips];
                var shape: f32 = 0.0;
                for (1..m.body_count) |b| {
                    const here: Vec = rotate(
                        conjugate(sim_root),
                        run.data.body_positions[b] - run.data.body_positions[run.hips],
                    );
                    const there: Vec = rotate(
                        conjugate(ref_root),
                        lift_probe.body_positions[b] - lift_probe.body_positions[run.hips],
                    );
                    shape += length3(here - there);
                }
                // Heading: the angle between the two roots' forward directions, projected on the floor (Geno's
                // forward is -y in the engine's z-up world).
                const sim_forward: Vec = rotate(sim_root, vec(0, -1, 0));
                const ref_forward: Vec = rotate(ref_root, vec(0, -1, 0));
                // The yaw of each forward direction on the floor, and their difference folded into [0, 180].
                const sim_yaw: f32 = atan2Rad(sim_forward[1], sim_forward[0]);
                const ref_yaw: f32 = atan2Rad(ref_forward[1], ref_forward[0]);
                var turn: f32 = @abs(sim_yaw - ref_yaw);
                if (turn > pi) {
                    turn = 2.0 * pi - turn;
                }
                const heading: f32 = turn * 180.0 / pi;
                report.print("    at its end (frame {d}): hips {d:.2} m off across the floor, {d:.2} m up/down, " ++
                    "heading {d:.0} deg off; the pose in its own root's frame {d:.0} mm off on average\n", .{
                    g,
                    length3(vec(hips_off[0], hips_off[1], 0.0)),
                    hips_off[2],
                    heading,
                    shape / _f32(m.body_count - 1) * 1000.0,
                });
            }
            report.print("{s}  D1 from dance frame {d}: servo alone {d:.2} s, planned {d:.2} s (cap {d:.1} s)\n", .{
                if (from == planner_starts[0]) "\n" else "",
                from,
                _f32(servo) * clip.frame_time,
                _f32(planned) * clip.frame_time,
                _f32(planner_cap) * clip.frame_time,
            });
        }
        report.print("  D1 {s}, filter {d:.1}, raw sigma {d:.1}, memoryless {}, iterations {d}, gravity {d:.1} " ++
            "({d} samples x {d} steps, {d} knots, " ++
            "limited to {d:.2} rad): " ++
            "servo alone {d:.2} s on average, planned {d:.2} s\n", .{
            if (variant.mppi) "MPPI" else "predictive sampling",
            variant.filter,
            variant.sigma,
            variant.markov,
            variant.iterations,
            variant.height_weight,
            planner_options.samples,
            planner_options.horizon,
            planner_options.knots,
            @min(limit, 99.0),
            servo_total / _f32(planner_starts.len),
            planned_total / _f32(planner_starts.len),
        });
        // What the teacher's actions ask of a student: raw offsets per freedom at its decisions, and applied ones.
        {
            const n: f64 = @floatFromInt(@max(planner.offsets_counted, 1));
            report.print("    its actions, decimation {d}: raw |offset| {d:.3} rad on average " ++
                "(largest {d:.2}), applied " ++
                "{d:.3}; raw past 0.2 / 0.6 / 1.0 rad: {d:.1}% / {d:.1}% / {d:.1}%\n", .{
                variant.decimation,
                planner.raw_sum / n,
                planner.raw_largest,
                planner.applied_sum / n,
                100.0 * _f64(planner.raw_past[0]) / n,
                100.0 * _f64(planner.raw_past[1]) / n,
                100.0 * _f64(planner.raw_past[2]) / n,
            });
        }
        try expect(planned_total == planned_total);
    }
}

test "robot_geno: D3 data - the planner's steps, recorded in the task's own format" {
    // The planner's real steps into a `robot_track.Replay`, as the fleet records its own. Known answer: a
    // recorded (state, action), restored and stepped with the FLEET's `applyAction`, reproduces the next
    // recorded state - which holds only if the planner's offsets and the task's actions are the same thing.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = standing_armature;
        }
    }
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{
        .gravity = vec(0, 0, -9.81),
        .timestep = 1.0 / 60.0,
        .max_contacts = 256,
    });
    defer imported.deinit();
    const m: *const rbt.Model = &imported.model;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
    defer clip.deinit();
    var probe: rbt.Data = try .init(gpa, m);
    defer probe.deinit();
    _ = restClipOnFloor(m, &probe, &clip, 0.001);
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    var planner: Planner = try .init(gpa, &run, &imported, planner_options);
    defer planner.deinit();
    const size: usize = robot_track.actionSize(m);
    var replay: robot_track.Replay = try .init(gpa, m, 1, 256, size);
    defer replay.deinit();
    const action: []f32 = try gpa.alloc(f32, size);
    defer gpa.free(action);
    // One radian per unit of action while recording: the planner's offsets, as they are.
    const scale: f32 = 1.0;
    const recording: Planner.Recording = try planner.record(&clip, 360, 120, &replay, 0, 0, scale, action);
    // Reproduce four recorded steps through the fleet's own action.
    var moment: ServoRun.Snapshot = try .init(gpa, m);
    defer moment.deinit(gpa);
    const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(scratch);
    const target: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(target);
    var worst: f32 = 0.0;
    for ([_]u64{ 0, 30, 60, 90 }) |i| {
        if (i + 1 >= recording.frames) {
            continue;
        }
        @memcpy(moment.pos, replay.poseAt(0, i));
        @memcpy(moment.vel, replay.velocityAt(0, i));
        run.restore(&moment);
        const at: usize = replay.frameAt(0, i);
        robot_track.applyAction(m, clip.pose(at + 1), replay.actionAt(0, i), scale, scratch, target);
        _ = try run.stepToward(target, clip.frame_time);
        for (run.data.joint_positions, replay.poseAt(0, i + 1)) |here, recorded| {
            worst = @max(worst, @abs(here - recorded));
        }
    }
    report.print("\n  D3 data: {d} planned steps recorded from dance frame 360; the planner's largest offset " ++
        "{d:.2} rad; four recorded steps reproduced through the task's own action to {e:.1}\n", .{
        recording.frames,
        recording.largest_offset,
        worst,
    });
    try expect(worst < 1.0e-4);
}

/// D3's teacher: the policy's measured reach (0.6 rad a freedom holds 94% of the planner's unlimited result),
/// how long each recording may run, and how long each world model trains.
const teacher_scale: f32 = 0.6;

const teacher_cap: usize = 100;

const world_checkpoints = [_]usize{ 400, 800, 1600 };

test "robot_geno: D3 - does a world model trained on the teacher's data know what actions do?" {
    // D3's claim, tested: a world model trained on the TEACHER's trajectories (the planner - deliberate actions
    // where balance is decided, nothing exploited) knows what an action does better than one trained on the
    // servo's noisy flailing. The yardstick - the action RESPONSE, where exploitation lives: from a state where
    // the teacher acts, its recorded action and the same with one freedom nudged, each stepped in the TRUE
    // simulator; the change the model predicts against the change the simulator shows, in the model's own
    // feature space - relative error, and direction (cosine).
    // FIRST RESULT (Sep 24; ~214 s: teacher recording 68 s, training 106 s): trained on the servo + noise, the
    // action response is off by 0.89 of its size, cosine 0.43, state error 0.254; on the teacher's recordings,
    // off by 0.99, cosine 0.20 - WORSE - though its state error is better (0.177). The teacher picks its action
    // FROM the state, so in its data the action is nearly implied by the state and a model need not learn what
    // the action does; the servo's noise, independent of the state, forces it to. Expert data alone cannot teach
    // the action response - next: the planner's REJECTED candidates too (diverse actions around the teacher's,
    // from the true simulator, exactly where balance is decided).
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var threaded: Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = standing_armature;
        }
    }
    const build_options: rbt.Options = physicsOptions();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, build_options);
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
    defer clip.deinit();
    var lift_probe: rbt.Data = try .init(gpa, m);
    defer lift_probe.deinit();
    _ = restClipOnFloor(m, &lift_probe, &clip, 0.001);

    const scale: f32 = teacher_scale;
    const fleet_options: robot_track.Fleet.Options = .{
        .envs = 8,
        .capacity = 512,
        .action_scale = scale,
        // The D-phase condition (servo, floor, rest; default reward and limits) - see `servo_task`.
        .task = servo_task,
    };
    const size: usize = robot_track.actionSize(m);
    const io: Io = threaded.io();
    const began: Io.Timestamp = Io.Clock.now(.awake, io);
    // The servo's data: the servo with noise on its actions, as the SuperTrack trials were fed.
    const servo_fleet: *robot_track.Fleet = try .init(gpa, m, &.{&clip}, fleet_options);
    defer servo_fleet.deinit();
    const noise: []f32 = try gpa.alloc(f32, fleet_options.envs * size);
    defer gpa.free(noise);
    var rng: Random.DefaultPrng = .init(5);
    for (0..400) |_| {
        for (noise) |*a| {
            a.* = 0.5 * rng.random().floatNorm(f32);
        }
        _ = servo_fleet.step(noise);
    }
    const servo_done: Io.Timestamp = Io.Clock.now(.awake, io);
    // The teacher's data: the planner, limited to the policy's reach, recorded from starts across the dance.
    const teacher_fleet: *robot_track.Fleet = try .init(gpa, m, &.{&clip}, fleet_options);
    defer teacher_fleet.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    var teacher_options: Planner.Options = planner_options;
    teacher_options.limit = scale;
    var planner: Planner = try .init(gpa, &run, &imported, teacher_options);
    defer planner.deinit();
    const action: []f32 = try gpa.alloc(f32, size);
    defer gpa.free(action);
    // The teacher's CANDIDATES - every rollout, rejected ones too - into a fleet of their own.
    var candidate_options: robot_track.Fleet.Options = fleet_options;
    candidate_options.capacity = 4096;
    const candidate_fleet: *robot_track.Fleet = try .init(gpa, m, &.{&clip}, candidate_options);
    defer candidate_fleet.deinit();
    planner.candidates = &candidate_fleet.replay;
    planner.candidate_scale = scale;
    // DART-style: the candidates' steps jittered independently of the state - the servo trials' noise size.
    planner.candidate_jitter = 0.5;
    var recorded: usize = 0;
    for (0..fleet_options.envs) |env| {
        planner.candidate_env = env;
        const from: usize = 60 + env * 210;
        const recording: Planner.Recording = try planner.record(
            &clip,
            from,
            teacher_cap,
            &teacher_fleet.replay,
            env,
            @intCast(env),
            scale,
            action,
        );
        recorded += recording.frames;
    }
    const teacher_done: Io.Timestamp = Io.Clock.now(.awake, io);
    // Two world models, the same in everything but their data.
    const world_options: latent.WorldOptions = .{ .hidden = 64, .steps = 8, .batch = 16, .rate = 3.0e-4 };
    const servo_world: *latent.LatentWorld = try .init(gpa, servo_fleet, world_options);
    defer servo_world.deinit(gpa);
    const teacher_world: *latent.LatentWorld = try .init(gpa, teacher_fleet, world_options);
    defer teacher_world.deinit(gpa);
    const candidate_world: *latent.LatentWorld = try .init(gpa, candidate_fleet, world_options);
    defer candidate_world.deinit(gpa);

    const trained: Io.Timestamp = Io.Clock.now(.awake, io);
    report.print("\n  D3 timing: servo data {d} ms, teacher data {d} ms, training {d} ms\n", .{
        @divTrunc(servo_done.nanoseconds - began.nanoseconds, 1_000_000),
        @divTrunc(teacher_done.nanoseconds - servo_done.nanoseconds, 1_000_000),
        @divTrunc(trained.nanoseconds - teacher_done.nanoseconds, 1_000_000),
    });
    // The yardstick. A probe fleet only to ENCODE the simulator's outcome states (its replay holds them).
    const probe_fleet: *robot_track.Fleet = try .init(gpa, m, &.{&clip}, .{
        .envs = 1,
        .capacity = 64,
        .action_scale = scale,
        // The D-phase condition (servo, floor, rest; default reward and limits) - see `servo_task`.
        .task = servo_task,
    });
    defer probe_fleet.deinit();
    var moment: ServoRun.Snapshot = try .init(gpa, m);
    defer moment.deinit(gpa);
    const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(scratch);
    const target: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(target);
    const nudged: []f32 = try gpa.alloc(f32, size);
    defer gpa.free(nudged);
    const features: usize = teacher_world.features;
    const buffers: []f32 = try gpa.alloc(f32, 5 * features + teacher_world.references);
    defer gpa.free(buffers);
    const z: []f32 = buffers[0..features];
    const z_a: []f32 = buffers[features..][0..features];
    const z_b: []f32 = buffers[2 * features ..][0..features];
    const f_a: []f32 = buffers[3 * features ..][0..features];
    const f_b: []f32 = buffers[4 * features ..][0..features];
    const ref: []f32 = buffers[5 * features ..][0..teacher_world.references];
    // Three freedoms to nudge: a hip, a knee and a shoulder (the x of LeftUpLeg, RightLeg and LeftArm).
    const nudges = [_]usize{ planner.joint_dof[2], planner.joint_dof[6], planner.joint_dof[8] };
    const nudge: f32 = 0.5;
    // Measured at checkpoints of training: if the action response keeps improving it is the BUDGET; if it
    // stalls, it is the DATA.
    var trained_steps: usize = 0;
    for (world_checkpoints) |checkpoint| {
        while (trained_steps < checkpoint) : (trained_steps += 1) {
            _ = try servo_world.trainStep(servo_fleet);
            _ = try teacher_world.trainStep(teacher_fleet);
            _ = try candidate_world.trainStep(candidate_fleet);
        }
        report.print("  after {d} training steps:\n", .{checkpoint});
        const worlds = [_]*latent.LatentWorld{ servo_world, teacher_world, candidate_world };
        const names = [_][]const u8{ "the servo's data", "the teacher's data", "the teacher's JITTERED candidates" };
        for (worlds, names) |world, name| {
            var relative: f32 = 0.0;
            var cosine: f32 = 0.0;
            var state_error: f32 = 0.0;
            var samples: usize = 0;
            for (0..fleet_options.envs) |env| {
                for ([_]u64{ 10, 30, 50 }) |i| {
                    if (i + 1 >= teacher_fleet.replay.written[env]) {
                        continue;
                    }
                    @memcpy(action, teacher_fleet.replay.actionAt(env, i));
                    const at: usize = teacher_fleet.replay.frameAt(env, i);
                    world.featuresAt(teacher_fleet, env, i, z);
                    world.referenceAt(teacher_fleet, env, i, ref);
                    for (nudges) |k| {
                        @memcpy(nudged, action);
                        nudged[k] += nudge;
                        // The simulator: the recorded state, stepped with the action and with the nudged one.
                        for ([_][]const f32{ action, nudged }, [_][]f32{ f_a, f_b }) |taken, encoded| {
                            @memcpy(moment.pos, teacher_fleet.replay.poseAt(env, i));
                            @memcpy(moment.vel, teacher_fleet.replay.velocityAt(env, i));
                            run.restore(&moment);
                            robot_track.applyAction(m, clip.pose(at + 1), taken, scale, scratch, target);
                            _ = try run.stepToward(target, clip.frame_time);
                            probe_fleet.replay.append(
                                0,
                                run.data.joint_positions,
                                run.data.joint_velocities,
                                taken,
                                @intCast(at + 1),
                                0,
                                0,
                            );
                            world.featuresAt(probe_fleet, 0, probe_fleet.replay.written[0] - 1, encoded);
                        }
                        // The model: the same state, the same two actions.
                        @memcpy(z_a, z);
                        world.stepRow(z_a, ref, action);
                        @memcpy(z_b, z);
                        world.stepRow(z_b, ref, nudged);
                        var err: f32 = 0.0;
                        var sim_size: f32 = 0.0;
                        var model_size: f32 = 0.0;
                        var agreement: f32 = 0.0;
                        var miss: f32 = 0.0;
                        for (0..features) |c| {
                            const sim_change: f32 = f_b[c] - f_a[c];
                            const model_change: f32 = z_b[c] - z_a[c];
                            err += (model_change - sim_change) * (model_change - sim_change);
                            sim_size += sim_change * sim_change;
                            model_size += model_change * model_change;
                            agreement += model_change * sim_change;
                            miss += (z_a[c] - f_a[c]) * (z_a[c] - f_a[c]);
                        }
                        relative += @sqrt(err) / @max(@sqrt(sim_size), 1.0e-9);
                        cosine += agreement / @max(@sqrt(sim_size) * @sqrt(model_size), 1.0e-9);
                        state_error += @sqrt(miss / _f32(features));
                        samples += 1;
                    }
                }
            }
            report.print("{s}  D3, world model on {s}: action response off by {d:.2} of its size, direction " ++
                "cosine {d:.2}; one-step state error {d:.3} (normalised) - {d} probes\n", .{
                if (world == servo_world) "" else "",
                name,
                relative / _f32(samples),
                cosine / _f32(samples),
                state_error / _f32(samples),
                samples,
            });
        }
    }
    var candidate_records: u64 = 0;
    for (candidate_fleet.replay.written) |n| {
        candidate_records += n;
    }
    report.print("  (the teacher recorded {d} steps and {d} candidate steps; each model trained {d} steps)\n", .{
        recorded,
        candidate_records,
        trained_steps,
    });
}

/// The GPU page's clip: the dance from 5 s, for 10 s.
const train_clip_first: usize = 300;

const train_clip_frames: usize = 600;

/// The training lab's clip (geno_ppo, geno_lab, geno_trainer): the dance from the same 5 s, for twice as long - 20 s.
const lab_clip_frames: usize = 2 * train_clip_frames;

/// The second clip of a two-clip run (`robot_lab.GenoMotion.dance_and_getup`): LAFAN1's fall and get-up, the whole
/// take - 18 s of standing, falling, lying and getting up again - beside the lab's dance.
const getup_clip_frames: usize = 1080;

/// One of the minute's four cuts: frames [first, first + count) of the capture at `path`.
pub const MinuteCut = struct {
    path: []const u8,
    first: usize,
    count: usize,
};

/// THE MINUTE's FOUR CUTS (`robot_lab.GenoMotion.one_minute`), in its clips' order - the dance from 5 s for 20 s, the
/// whole fall and get-up, 11 s of walking and of running from each take's second second: the captures and frames the
/// trainer's four clips are baked from (their rows' windows in assets/assets.zon), and that a kinematic flow learns the
/// same motion from.
pub const minute_cuts = [4]MinuteCut{
    .{ .path = "assets/mocap/lafan1/dance1_subject2.bvh", .first = train_clip_first, .count = lab_clip_frames },
    .{ .path = "assets/mocap/lafan1/fallandgetup2_subject2.bvh", .first = 0, .count = getup_clip_frames },
    .{ .path = "assets/mocap/lafan1/walk1_subject2.bvh", .first = 120, .count = 660 },
    .{ .path = "assets/mocap/lafan1/run1_subject2.bvh", .first = 120, .count = 660 },
};

/// A direction or place across the capture's midline, as the test writes it for itself: x to -x. In the robot's world
/// too - z up, turned there about x (`y_up_to_z_up`), which the reflection leaves alone.
fn acrossTheMidline(v: Vec) Vec {
    return vec(-v[0], v[1], v[2]);
}

/// The lowest point of a foot - its body's shapes and its toe's - from each body's own (`rbt.bodyLowestPoints`).
fn footLowestPoint(lowest_points: []const f32, foot_body: usize, toe_body: usize) f32 {
    return @min(lowest_points[foot_body], lowest_points[toe_body]);
}

test "robot_geno: a mirrored clip on Geno - every body turned and placed as its partner was, every sole as its was" {
    // The four captures the runs train on, each copied onto Geno as it is and mirrored (`copyMirroredClip`), over every
    // frame of the cut a run takes, before the grounding (which lifts each frame by its own lowest point). Against the
    // original's clip, in the robot's world, where the capture's x is still the side-to-side axis - on the symmetric
    // model (`writeSymmetricModel`), each body its partner's mirror image. Within bars set from this measurement, the
    // worst found: turns 6.9e-6 rad, places 5.1e-6 m, the soles 2.0e-6 m - the rounding of a chain of turns:
    //   - each body's three axes, mirrored, are its partner's reflected, after the body's correction: the copy carries
    //     the mirror's turns onto the robot exactly;
    //   - each body is where its partner was, reflected: its bones are its partner's, read through the mirror;
    //   - each foot's lowest point is its partner's: its shapes are its partner's too.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer document.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, .{});
    defer imported.deinit();
    const model: *const rbt.Model = &imported.model;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var original_pose: rbt.Data = try .init(gpa, model);
    defer original_pose.deinit();
    var mirrored_pose: rbt.Data = try .init(gpa, model);
    defer mirrored_pose.deinit();
    const original_lowest: []f32 = try gpa.alloc(f32, model.body_count);
    defer gpa.free(original_lowest);
    const mirrored_lowest: []f32 = try gpa.alloc(f32, model.body_count);
    defer gpa.free(mirrored_lowest);
    const left_foot: usize = imported.bodyIndex("LeftFoot") orelse return error.BodyMissingFromModel;
    const left_toe: usize = imported.bodyIndex("LeftToeBase") orelse return error.BodyMissingFromModel;
    const right_foot: usize = imported.bodyIndex("RightFoot") orelse return error.BodyMissingFromModel;
    const right_toe: usize = imported.bodyIndex("RightToeBase") orelse return error.BodyMissingFromModel;
    const Cut = struct { take: assets.Asset, first: usize, count: usize };
    const cuts = [_]Cut{
        .{ .take = assets.dance1, .first = train_clip_first, .count = lab_clip_frames },
        .{ .take = assets.fall_and_get_up, .first = 0, .count = getup_clip_frames },
        .{ .take = assets.walk, .first = 120, .count = 660 },
        .{ .take = assets.run, .first = 120, .count = 660 },
    };
    const axes = [3]Vec{ vec(1, 0, 0), vec(0, 1, 0), vec(0, 0, 1) };
    var worst_turn: f32 = 0;
    var worst_place: f32 = 0;
    var worst_foot: f32 = 0;
    for (cuts) |cut| {
        var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, cut.take.bytes());
        defer capture.deinit();
        // The partners and corrections the mirrored clip was made with: the same capture and model, the same mirror.
        var mirror: CaptureMirror = try .init(gpa, capture, &imported);
        defer mirror.deinit(gpa);
        var original_whole: dance.Clip = try copyClip(gpa, &imported, bind, capture);
        defer original_whole.deinit();
        var mirrored_whole: dance.Clip = try copyMirroredClip(gpa, &imported, bind, capture);
        defer mirrored_whole.deinit();
        var original: dance.Clip = try original_whole.window(cut.first, cut.count);
        defer original.deinit();
        var mirrored: dance.Clip = try mirrored_whole.window(cut.first, cut.count);
        defer mirrored.deinit();
        for (0..cut.count) |frame| {
            @memcpy(original_pose.joint_positions, original.pose(frame));
            original_pose.stage = .stale;
            rbt.kinematics(model, &original_pose);
            @memcpy(mirrored_pose.joint_positions, mirrored.pose(frame));
            mirrored_pose.stage = .stale;
            rbt.kinematics(model, &mirrored_pose);
            for (1..model.body_count) |body| {
                const name: []const u8 = imported.names[body];
                const joint: usize = for (capture.joints, 0..) |candidate, index| {
                    if (eql(u8, candidate.name, name)) {
                        break index;
                    }
                } else return error.CaptureMissesBody;
                const partner_joint: usize = mirror.partners[joint];
                const partner_name: []const u8 = capture.joints[partner_joint].name;
                const partner: usize = imported.bodyIndex(partner_name) orelse return error.BodyMissingFromModel;
                const partner_turn: Quat = original_pose.body_orientations[partner];
                const mirrored_turn: Quat = mirrored_pose.body_orientations[body];
                for (axes) |axis| {
                    const corrected_axis: Vec = rotate(mirror.corrections[joint], axis);
                    const partner_axis: Vec = rotate(partner_turn, acrossTheMidline(corrected_axis));
                    const expected_axis: Vec = acrossTheMidline(partner_axis);
                    const found_axis: Vec = rotate(mirrored_turn, axis);
                    worst_turn = @max(worst_turn, angleBetweenDirections(found_axis, expected_axis));
                }
                const expected_place: Vec = acrossTheMidline(original_pose.body_positions[partner]);
                const place_gap: f32 = length3(mirrored_pose.body_positions[body] - expected_place);
                worst_place = @max(worst_place, place_gap);
            }
            rbt.bodyLowestPoints(model, &original_pose, original_lowest);
            rbt.bodyLowestPoints(model, &mirrored_pose, mirrored_lowest);
            const mirrored_left: f32 = footLowestPoint(mirrored_lowest, left_foot, left_toe);
            const mirrored_right: f32 = footLowestPoint(mirrored_lowest, right_foot, right_toe);
            const original_left: f32 = footLowestPoint(original_lowest, left_foot, left_toe);
            const original_right: f32 = footLowestPoint(original_lowest, right_foot, right_toe);
            worst_foot = @max(worst_foot, @abs(mirrored_left - original_right));
            worst_foot = @max(worst_foot, @abs(mirrored_right - original_left));
        }
    }
    report.print("\n  a mirrored clip on Geno: turns {e:.2} rad, places {e:.2} m, the soles {e:.2} m\n", .{
        worst_turn,
        worst_place,
        worst_foot,
    });
    try expect(worst_turn < 2.0e-5);
    try expect(worst_place < 2.0e-5);
    try expect(worst_foot < 1.0e-5);
}

/// The page's learner, as a recipe: its window, its small networks, SuperTrack's own collection.
const page_recipe: HoldRecipe = .{
    .prefill_steps = 200,
    .prefill_noise = 0.1,
    .world_rate = 1.0e-3,
    .world_pretrain = 400,
    .rounds = 40,
    .world_per_round = 8,
    .policy_per_round = 8,
    .policy_rate = 3.0e-4,
    .explore = 1.0,
    .window = 8,
    .w_action = 0.01,
};

/// SuperTrack's action scale on Geno (radians per unit): the value `geno_train` has always used. Half the DReCon
/// student's - and 0.6 is exactly where the teacher "barely beat the servo" (see `student_scale`), measured through
/// DReCon's filter, which SuperTrack's training has too now (F6a). Named here so it exists ONCE; the recipe below
/// carries it, and the bench's C1 weighs it against the paper's 2.09 (120 degrees a unit).
pub const supertrack_action_scale: f32 = 0.6;

test "robot_geno: the GPU page's SuperTrack, on its CPU twin - how jittery is the policy?" {
    // Observed on a phone: `geno_train`'s policy "looks like it is exploding - extremely jittery and broken".
    // Reproduced headless on the resident learner's CPU twin with the page's setup - Geno with standing armature,
    // the dance 5 s -> 15 s, action reach 0.6 rad, the page's small networks - and MEASURED: how big the policy's
    // actions are, and how much they jump frame to frame (the servo alone: zero), with falls and reward.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing but that its numbers are numbers, so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    for ([_]f32{ 0.0, 1.0 }) |smooth| {
        var recipe: HoldRecipe = page_recipe;
        recipe.w_smooth = smooth;
        const result: HoldResult = try trackTrial(gpa, model_text, recipe, 1, .{
            .capture = dance_bytes,
            .from_seconds = 5.0,
            .seconds = 10.0,
            .armature = standing_armature,
            .action_scale = supertrack_action_scale,
        });
        report.print("\n  the page's SuperTrack on its CPU twin, smoothness {d:.1}: " ++
            "world loss {d:.3}, policy loss {d:.3};\n" ++
            "  real simulator, {d} steps x 8: servo {d} falls, reward {d:.3} | policy {d} falls, reward {d:.3};\n" ++
            "  the policy's actions: mean |a| {d:.3}, mean frame-to-frame jump {d:.3} " ++
            "(action units; reach 0.6 rad)\n", .{
            smooth,
            result.world_loss,
            result.policy_loss,
            judge_steps,
            result.servo_falls,
            result.servo_reward,
            result.policy_falls,
            result.policy_reward,
            result.policy_action,
            result.policy_jitter,
        });
        try expect(result.world_loss == result.world_loss);
    }
}

/// D4's student: the fleet's action scale (radians a unit - geno_ppo's), how long each teacher recording may
/// run, and how many cloning updates.
const clone_scale: f32 = 0.2;

const clone_record_cap: usize = 120;

const clone_updates: usize = 3000;

/// DAgger: rounds, the student's driving steps a round (x 8 characters), and the states the teacher labels.
const dagger_rounds: usize = 3;

const dagger_drive: usize = 150;

const dagger_labels: usize = 300;

test "robot_geno: D4 - a policy cloned from the teacher, judged in the real simulator" {
    // RESULT (Sep 25, 401 s): servo 98 falls / reward 0.781; cloned 118 / 0.644; DAgger rounds 1-3: 126 / 0.619,
    // 126 / 0.613, 124 / 0.629 - no better, and the student's frame-to-frame jump DOUBLES (0.064 -> 0.123) as labels
    // grow. The labels are the fault: predictive sampling's argmax of 16 perturbed plans is mostly noise as ONE
    // decision (it works as a trajectory, re-planned each step). Next: MPPI's cost-weighted average as the label.
    // D4's first half: the planner - the teacher that holds the dance's hard stretches with no model - IMITATED by
    // plain supervision: SuperTrack's own policy network (`Learner.cloneStep`), its output against the action the
    // teacher took in each recorded state. Then judged where it counts, in the real simulator against the servo.
    // A clone that beats the servo is a start every learner can fine-tune instead of learning from nothing; one
    // that does not shows how far imitation alone carries (states the teacher never visited are the classic gap).
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT IN ALL BUT NAME: its one check is that the clone's training loss fell, which gradient descent
    // all but guarantees, so it runs with its table - `-Dslow-tests -Dtest-report` - and not on every slow run.
    // To revisit: a real check (the clone outlasting the servo) would earn it its place back. See `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = standing_armature;
        }
    }
    const build_options: rbt.Options = physicsOptions();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, build_options);
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    // The dance from 5 s, for 10 s, lifted onto the floor - geno_train's stretch.
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
    defer clip.deinit();
    {
        const skip: usize = train_clip_first;
        const nq: usize = clip.nq;
        const keep: usize = train_clip_frames;
        copyForwards(f32, clip.targets[0 .. keep * nq], clip.targets[skip * nq ..][0 .. keep * nq]);
        copyForwards(f32, clip.residual[0..keep], clip.residual[skip..][0..keep]);
        copyForwards(u32, clip.residual_body[0..keep], clip.residual_body[skip..][0..keep]);
        clip.frame_count = keep;
    }
    var lift_probe: rbt.Data = try .init(gpa, m);
    defer lift_probe.deinit();
    _ = restClipOnFloor(m, &lift_probe, &clip, 0.001);

    const envs: usize = 8;
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&clip}, .{
        .envs = envs,
        .capacity = 2048,
        .action_scale = clone_scale,
        // The D-phase condition (servo, floor, rest; default reward and limits) - see `servo_task`.
        .task = servo_task,
    });
    defer fleet.deinit();
    // The teacher: the planner, limited to its measured reach (0.6 rad a freedom - 3 action units here).
    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    var teacher_options: Planner.Options = planner_options;
    teacher_options.limit = 0.6;
    // MEASURED with this teacher (Sep 25, 330 s): clone 160 falls / 0.459 (loss 0.017 - easier to fit), DAgger 177 ->
    // 198 falls, jitter 0.074 -> 0.178 - WORSE than the predictive-sampling teacher's clone (118 / 0.644). Not
    // noise, then: the teacher is NOT a function of the state (both planners warm-start from their last plan;
    // DAgger's labels from the student's action) and it sees 15 frames ahead where the student sees one - a
    // function the student cannot represent. Next: cold-start (Markovian) labels; goals further ahead.
    // Sharp MPPI: the best controller measured (4.88 s on D1's yardstick) and a low-variance label - one argmax
    // of perturbed plans is mostly perturbation, and a student regressing on it learned the noise as jitter.
    teacher_options.mppi = true;
    teacher_options.temperature = 0.03;
    var planner: Planner = try .init(gpa, &run, &imported, teacher_options);
    defer planner.deinit();
    const size: usize = robot_track.actionSize(m);
    const action: []f32 = try gpa.alloc(f32, size);
    defer gpa.free(action);
    var recorded: usize = 0;
    for (0..envs) |env| {
        const from: usize = 30 + env * 70;
        const recording: Planner.Recording = try planner.record(
            &clip,
            from,
            clone_record_cap,
            &fleet.replay,
            env,
            @intCast(env),
            clone_scale,
            action,
        );
        recorded += recording.frames;
    }
    // The student: SuperTrack's learner, its normaliser measured on the teacher's states.
    const learner: *latent.Learner = try .init(gpa, fleet, .{
        .hidden = 64,
        .window = 8,
        .batch = 32,
        .rate = 1.0e-3,
        .seed = 1,
        .world = .{ .hidden = 64, .steps = 8, .batch = 16 },
    });
    defer learner.deinit();
    // The dataset, as steps: every teacher record with a successor in its recording...
    var dataset: ArrayList(latent.Learner.Step) = .empty;
    defer dataset.deinit(gpa);
    for (0..envs) |env| {
        const written: u64 = fleet.replay.written[env];
        if (written < 2) {
            continue;
        }
        for (0..written - 1) |index| {
            try dataset.append(gpa, .{ .env = env, .index = index });
        }
    }
    var steps: [32]latent.Learner.Step = undefined;
    var rng: Random.DefaultPrng = .init(11);
    var first_loss: f32 = 0.0;
    var last_loss: f32 = 0.0;
    for (0..clone_updates) |u| {
        for (&steps) |*step| {
            step.* = dataset.items[rng.random().uintLessThan(usize, dataset.items.len)];
        }
        last_loss = try learner.cloneStep(&steps);
        if (u == 0) {
            first_loss = last_loss;
        }
    }
    const servo: Quality = try judgeQuality(learner, judge_steps, true);
    const student: Quality = try judgeQuality(learner, judge_steps, false);
    report.print("\n  D4 clone: the teacher recorded {d} steps; cloning loss {d:.4} -> {d:.4} over {d} updates;\n" ++
        "  real simulator, {d} steps x {d}: servo {d} falls, reward {d:.3} | clone {d} falls, reward {d:.3};\n" ++
        "  the clone's actions: mean |a| {d:.3}, frame-to-frame jump {d:.3} (units of {d:.1} rad)\n", .{
        recorded,
        first_loss,
        last_loss,
        clone_updates,
        judge_steps,
        envs,
        servo.falls,
        servo.reward,
        student.falls,
        student.reward,
        student.action,
        student.jitter,
        clone_scale,
    });
    try expect(last_loss == last_loss and last_loss < first_loss);

    // DAgger: the STUDENT drives (a fleet of its own, so its actions never become labels); the TEACHER labels
    // states the student reached - each restored into the planner's run, the plan warm-started from the
    // student's own action, the planner's first step the label; the dataset grows by them; retrain; judge.
    var moment: ServoRun.Snapshot = try .init(gpa, m);
    defer moment.deinit(gpa);
    const label: []f32 = try gpa.alloc(f32, size);
    defer gpa.free(label);
    var next_slot: usize = 0;
    for (0..dagger_rounds) |round| {
        const trained: *robot_track.Fleet = learner.fleet;
        var drive_options: robot_track.Fleet.Options = trained.options;
        drive_options.seed = 1000 + round;
        const drive: *robot_track.Fleet = try .init(gpa, m, trained.clips, drive_options);
        defer drive.deinit();
        learner.fleet = drive;
        learner.act(dagger_drive, 0.0);
        learner.fleet = trained;
        var labelled: usize = 0;
        var tries: usize = 0;
        while (labelled < dagger_labels and tries < 4 * dagger_labels) : (tries += 1) {
            const env: usize = rng.random().uintLessThan(usize, envs);
            const written: u64 = drive.replay.written[env];
            if (written < 2) {
                continue;
            }
            const index: u64 = rng.random().uintLessThan(u64, @min(written, drive.replay.capacity) - 1) +
                (written -| drive.replay.capacity);
            const frame: u32 = drive.replay.frameAt(env, index);
            if (frame + 1 >= clip.frame_count) {
                continue;
            }
            @memcpy(moment.pos, drive.replay.poseAt(env, index));
            @memcpy(moment.vel, drive.replay.velocityAt(env, index));
            run.restore(&moment);
            // Warm start: the student's own action, as the plan's every knot (radians).
            const student_action: []const f32 = drive.replay.actionAt(env, index);
            const joints: usize = planner.joint_dof.len;
            for (0..planner.options.knots) |knot| {
                for (planner.joint_dof, 0..) |dof, j| {
                    for (0..3) |axis| {
                        planner.nominal[(knot * joints + j) * 3 + axis] = student_action[dof + axis] * clone_scale;
                    }
                }
            }
            try planner.choose(&clip, frame + 1);
            _ = planner.actionOf(clone_scale, label);
            const slot: usize = next_slot % envs;
            next_slot += 1;
            fleet.replay.append(slot, moment.pos, moment.vel, label, frame, 0, @intCast(2000 + round));
            try dataset.append(gpa, .{ .env = slot, .index = fleet.replay.written[slot] - 1, .goal_frame = frame + 1 });
            labelled += 1;
        }
        for (0..clone_updates) |_| {
            for (&steps) |*step| {
                step.* = dataset.items[rng.random().uintLessThan(usize, dataset.items.len)];
            }
            last_loss = try learner.cloneStep(&steps);
        }
        const judged: Quality = try judgeQuality(learner, judge_steps, false);
        report.print("  DAgger round {d}: +{d} labels ({d} steps in all), loss {d:.4}; " ++
            "clone {d} falls, reward {d:.3}, |a| {d:.3}, jump {d:.3}\n", .{
            round + 1,
            labelled,
            dataset.items.len,
            last_loss,
            judged.falls,
            judged.reward,
            judged.action,
            judged.jitter,
        });
    }
}

/// Which motion a task tracks, and which stretch of it.
pub const Motion = enum {
    /// The dance from 5 s to 15 s - the stretch `geno_train` and D5's first trials used.
    dance_5_15,
    /// The whole dance, as copied.
    dance,
    /// The whole fall-and-get-up: standing, falling, lying on the floor, and rising again.
    getup,

    /// The capture the motion is copied from: its baked take, from the asset table (assets/assets.zon).
    fn capture(motion: Motion) assets.Asset {
        return switch (motion) {
            .dance_5_15, .dance => assets.dance1,
            .getup => assets.fall_and_get_up,
        };
    }

    /// The frames kept, when not all of them: where the stretch starts, and how long it is.
    fn stretch(motion: Motion) ?struct { first: usize, frames: usize } {
        return switch (motion) {
            .dance_5_15 => .{ .first = train_clip_first, .frames = train_clip_frames },
            .dance, .getup => null,
        };
    }
};

/// A TASK, as code: Geno (standing armature on every ball joint, the Newton solver, 60 Hz), and one motion
/// copied onto it and lifted onto the floor frame by frame - what a learner learns and is judged on (D5.0 used
/// the dance's 5 s to 15 s; the overnight run, ON, the whole dance and the whole get-up). Heap-allocated so
/// the model's address stays put for everything that borrows it (runs, fleets, trainers).
pub const GenoTask = struct {
    gpa: Allocator,
    /// The model's XML text, the asset table's (`geno_xml`): the parsed document - and through it every body and joint
    /// name the robot and the model hand out - are slices into it, not copies. It lives as long as the process.
    model_text: []const u8,
    doc: codecs.xml.Document,
    robot: mjcf.Robot,
    imported: robot_mjcf.Imported,
    clip: dance.Clip,

    /// Geno's model and the motion's capture both come from the asset table, so a program that makes a task embeds them
    /// (`assets` in its row of build.zig) and a test reads them.
    pub fn init(gpa: Allocator, motion: Motion) !*GenoTask {
        const model_text: []const u8 = assets.geno_xml.bytes();
        const self: *GenoTask = try gpa.create(GenoTask);
        errdefer gpa.destroy(self);
        var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
        errdefer doc.deinit();
        var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
        errdefer robot.deinit();
        for (robot.joints) |*joint| {
            if (joint.kind == .ball) {
                joint.armature = standing_armature;
            }
        }
        var build_options: rbt.Options = .{ .timestep = 1.0 / 60.0, .gravity = vec(0, 0, -9.81), .max_contacts = 256 };
        build_options.solver.algorithm = .newton;
        self.* = .{
            .gpa = gpa,
            .model_text = model_text,
            .doc = doc,
            .robot = robot,
            .imported = undefined,
            .clip = undefined,
        };
        // Built from the task's OWN robot, not the local it was copied from: whatever `Imported` keeps a
        // hold of must live as long as the task does.
        self.imported = try robot_mjcf.build(gpa, &self.robot, build_options);
        errdefer self.imported.deinit();
        const m: *rbt.Model = &self.imported.model;
        var bind: Posed = try readPose(gpa, assets.geno_bind.bytes());
        defer bind.deinit(gpa);
        var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, motion.capture().bytes());
        defer capture.deinit();
        self.clip = try copyClip(gpa, &self.imported, bind, capture);
        errdefer self.clip.deinit();
        if (motion.stretch()) |kept| {
            // Slide the stretch down to frame 0 and forget the rest.
            const nq: usize = self.clip.nq;
            const from: usize = kept.first;
            const keep: usize = kept.frames;
            const targets: []f32 = self.clip.targets;
            copyForwards(f32, targets[0 .. keep * nq], targets[from * nq ..][0 .. keep * nq]);
            copyForwards(f32, self.clip.residual[0..keep], self.clip.residual[from..][0..keep]);
            copyForwards(u32, self.clip.residual_body[0..keep], self.clip.residual_body[from..][0..keep]);
            self.clip.frame_count = keep;
        }
        var probe: rbt.Data = try .init(gpa, m);
        defer probe.deinit();
        _ = restClipOnFloor(m, &probe, &self.clip, 0.001);
        return self;
    }

    pub fn deinit(self: *GenoTask) void {
        const gpa: Allocator = self.gpa;
        self.clip.deinit();
        self.imported.deinit();
        self.robot.deinit();
        self.doc.deinit();
        gpa.destroy(self);
    }
};

/// How early the teacher's fall penalty warns: a rollout pays it within this fraction of its warning limits
/// (`Planner.Options.danger`, `teacher_warning`). Named once because `teacher_warning` is built around it.
pub const teacher_danger: f32 = 0.6;

/// The TEACHER's early warning: a MARGIN on the task's gradual limits, NONE on its event limits.
///
/// The teacher pays its fall penalty within `teacher_danger` (0.6) of every limit it is given. For the GRADUAL limits
/// - drift, heading, height, tilt - that margin is the point: steer away before the end. For the EVENT limits - the
/// worst body (T2), unexpected contact (T3) - a margin forbids the teacher's own good moves: 0.6 x 0.8 put the worst
/// body's warning at 0.48 m, under the 0.69 m balance swings T2 measured it making while SUCCEEDING, and 0.6 x 0.3
/// put contact's at 0.18 m, where a hand pushing the floor in a rise already is - the lift regressed (T4). Leaving
/// them OUT of the warning brought the lift back but let the teacher walk straight into them, and the task - which
/// judges with its whole rule - ended its dances (T4b: 1.13 s, the servo's). So the event limits are here divided by
/// the margin: scaled by it they land exactly ON the task's values - warned AT the event, never before it.
pub const teacher_warning: robot_track.Termination = blk: {
    var limits: robot_track.Termination = task_termination;
    limits.worst_body = task_termination.worst_body / teacher_danger;
    limits.unexpected_contact = task_termination.unexpected_contact / teacher_danger;
    break :blk limits;
};

/// D5's teacher, in one place: sharp MPPI on DReCon's clock and filter, allowed the student's full raw reach
/// (1.2 rad - capped at 0.6 it collapses to 1.4 s; allowed 1.2 it holds 3.48 s on D1's hard starts).
pub const d5_teacher: Planner.Options = blk: {
    var o: Planner.Options = planner_options;
    o.mppi = true;
    o.temperature = 0.03;
    o.sigma = 0.6;
    o.limit = 1.2;
    o.filter = 0.2;
    o.decimation = 2;
    // Memoryless, two MPPI iterations a decision (Sep 25): 3.65 s on D1's hard starts (the carried-plan teacher
    // 3.48) - and a label that depends only on what the student observes. With the carried plan, half of every
    // label was plan memory the student cannot see, and the clone could only memorise.
    o.markov = true;
    o.iterations = 2;
    // Its early warning: a margin on the task's gradual limits, none on its event limits (`teacher_warning`, T4b).
    o.danger = teacher_danger;
    o.warning = teacher_warning;
    // GRAVITY - one cost for EVERY clip (~100 clips, get-ups hidden in some; no per-motion
    // switch). Without it the teacher never rises: its shape is measured from the root's own pose, so lying with
    // the right joint angles costs what kneeling with them costs. Measured on D1's dance yardstick and the
    // get-up's floor starts (509 / 530 / 554; the reference's head reaches 0.99 / 1.24 / 1.43 m):
    //
    //   gravity in the cost                     dance    get-up head          mean shortfall
    //   none                                    3.65 s   0.46 / 0.58 / 0.55    ~0.4 m
    //   every body's height (1.0) + up (0.3)    1.87 s   0.69 / 1.12 / 1.26    ~0.3 m
    //   the same, hinged at 10 cm / 11 deg      3.27 s   0.84 / 0.70 / 0.73    0.36 m
    //   only the root's height and tilt         2.49 s   0.34 / 0.65 / 0.64    0.41 m
    //   the AXIS's heights (hips..head) + up    2.18 s   0.98 / 1.23 / 0.91    0.26 m
    //   the axis, gated by the reference's pose 3.43 s   0.75 / 0.91 / 1.19    0.24 m   <- this
    //
    // A rise is led by the torso and head (pushed up by the arms, hips low): the axis's heights lift it, the
    // limbs' do not. And any height term taxes a dance's balance dips (dropping the centre of mass to recover),
    // so it is GATED by how low the REFERENCE is: nothing while its head is near standing height, everything
    // when it lies - a property of each frame's pose, so a get-up hidden in any clip turns it on by going low.
    o.height_weight = 1.0;
    o.up_weight = 0.3;
    o.height_bodies = &axis_bodies;
    o.posture_gate = true;
    break :blk o;
};

/// D5.5's calibrated start perturbation (Sep 25): where the SERVO ALONE lasts 1 s from about half of the starts
/// (13 of 30 across the task's dance; unperturbed 21 of 30; twice this, 5 of 30) - hard, but recoverable.
pub const d5_start_noise: robot_track.StartNoise = .{ .pose = 0.05, .velocity = 0.25 };

/// The DReCon student's action scale: radians of raw pose offset per unit, actions in [-1, 1] (D5.0).
///
/// 1.2 rad a unit sounds huge; here is why it isn't. Every decision goes through DReCon's filter: a joint
/// receives a FIFTH of the new action and keeps four fifths of what it had, and a decision is held for 2
/// physics steps (30 Hz). So the joint never jumps - to move an offset quickly the policy must ASK for much more
/// than it wants, and the filter hands it over gently. The planner that teaches this policy measured exactly
/// that: capped at 0.6 rad raw it barely beats the servo (1.4 s vs 1.05 on the hard starts), allowed 1.2 it
/// holds 3.48 s - while the offsets the joints actually RECEIVE average 0.24 rad (14 degrees), because of the
/// filter. Set as `.action_scale = student_scale` beside `.task = tracking_task` - the learner's, not the task's.
pub const student_scale: f32 = 1.2;

/// Geno's DReCon bodies: the ones its policy watches and the ones it actuates, as one value
/// (`.bodies = geno.drecon_bodies` on a PPO trainer).
pub const drecon_bodies: robot_policy.Bodies = .{
    .watched = &drecon_watched,
    .actuated = &drecon_actuated,
};

// ---- PPO's recipe on Geno, and a training run's parameters ----
//
// DReCon trained by PPO on Geno has one set of settings, used by the training page, by the training program that
// runs through a night, and by the viewer that shows what a run learned: the PPO recipe (`PpoRecipe`). A run that is
// not a page - the training program - takes its own from a ZON file in its run folder, `run.zon`, which a viewer of
// that run reads too, so that both build the same network and act through the same scale and filter. Every field
// has a default, the page's own choice; a file names only what it changes:
//
//     .{
//         .motion = .dance,
//         .recipe = .{ .envs = 64, .hidden = 64 },
//         .stop_after_hours = 10,
//     }
//
// The task (servo, floor, reward, failure rule: `tracking_task`) and DReCon's watched and actuated bodies
// (`drecon_bodies`) are Geno's, not a run's, and stay out of the file.

/// D5's demonstrations: the teacher's decisions as DReCon's policy would see and make them - rows of an
/// observation (`robot_policy.observe`, built exactly as PPO's trainer builds one) and a label (the raw first
/// offset / the student's scale, in the subset's order).
pub const Demo = struct {
    width: usize,
    dofs: usize,
    observations: ArrayList(f32) = .empty,
    labels: ArrayList(f32) = .empty,

    pub fn deinit(self: *Demo, gpa: Allocator) void {
        self.observations.deinit(gpa);
        self.labels.deinit(gpa);
    }

    pub fn rows(self: Demo) usize {
        return self.labels.items.len / self.dofs;
    }

    pub fn observation(self: Demo, row: usize) []const f32 {
        return self.observations.items[row * self.width ..][0..self.width];
    }

    pub fn label(self: Demo, row: usize) []const f32 {
        return self.labels.items[row * self.dofs ..][0..self.dofs];
    }
};

/// Records the teacher's decisions into a `Demo`. Owns what the planner does not: DReCon's subset, the map
/// from its joints (MODEL order) to the planner's (`drecon_actuated` order, by qpos address), and the scratch
/// states an observation is built from.
pub const DemoRecorder = struct {
    gpa: Allocator,
    subset: robot_policy.Subset,
    to_planner: []usize,
    sim: robot_track.State,
    /// The reference now and further ahead (`robot_policy.observeFrom`).
    views: robot_policy.Views,
    last: []f32,
    scratch: []f32,

    pub fn init(
        gpa: Allocator,
        imported: *const robot_mjcf.Imported,
        planner: *const Planner,
    ) !DemoRecorder {
        const m: *const rbt.Model = &imported.model;
        const subset: robot_policy.Subset = try robot_policy.subsetFor(
            gpa,
            m,
            imported.names,
            &drecon_watched,
            &drecon_actuated,
        );
        errdefer subset.deinit(gpa);
        const to_planner: []usize = try gpa.alloc(usize, subset.joints.len);
        errdefer gpa.free(to_planner);
        for (subset.joints, 0..) |joint, i| {
            const adr: usize = m.joint_first_coordinate[joint];
            to_planner[i] = for (planner.joint_adr, 0..) |planned, j| {
                if (planned == adr) {
                    break j;
                }
            } else return error.JointNotPlanned;
        }
        var sim: robot_track.State = try .init(gpa, m.body_count);
        errdefer sim.deinit(gpa);
        var views: robot_policy.Views = try .init(gpa, m);
        errdefer views.deinit(gpa);
        const last: []f32 = try gpa.alloc(f32, subset.dofs);
        errdefer gpa.free(last);
        const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
        return .{
            .gpa = gpa,
            .subset = subset,
            .to_planner = to_planner,
            .sim = sim,
            .views = views,
            .last = last,
            .scratch = scratch,
        };
    }

    pub fn deinit(self: *DemoRecorder) void {
        const gpa: Allocator = self.gpa;
        gpa.free(self.scratch);
        gpa.free(self.last);
        self.views.deinit(gpa);
        self.sim.deinit(gpa);
        gpa.free(self.to_planner);
        self.subset.deinit(gpa);
    }

    pub fn newDemo(self: DemoRecorder) Demo {
        return .{ .width = robot_policy.observationSize(self.subset), .dofs = self.subset.dofs };
    }

    /// The teacher dances from `from` for up to `cap` frames; every DECISION becomes a row. The observation is
    /// PPO's: the simulated state, the reference at the frame the coming action aims at (the fleet's frame + 1 -
    /// here `f`, since the state is frame f - 1's), DReCon's root, and the last applied action - the teacher's
    /// filter state / the student's scale. Returns how many frames the teacher kept up.
    pub fn record(
        self: *DemoRecorder,
        planner: *Planner,
        fleet: *robot_track.Fleet,
        clip: *const dance.Clip,
        from: usize,
        cap: usize,
        noise: robot_track.StartNoise,
        seed: u64,
        demo: *Demo,
    ) !usize {
        const m: *const rbt.Model = planner.run.model;
        const gpa: Allocator = self.gpa;
        try planner.run.start(clip, from);
        // D5.5: the teacher may start PERTURBED - its demonstrations then include recoveries.
        var rng: Random.DefaultPrng = .init(seed);
        robot_track.perturbStart(m, &planner.run.data, noise, .{ .stream = rng.random() }, 0.001, self.scratch);
        @memset(planner.applied, 0.0);
        planner.phase = 0;
        @memset(planner.nominal, 0.0);
        const every: u64 = @max(planner.options.decimation, 1);
        const last_frame: usize = @min(clip.frame_count, from + 1 + cap);
        var f: usize = from + 1;
        while (f < last_frame) : (f += 1) {
            if (planner.phase % every == 0) {
                try planner.choose(clip, f);
                robot_track.stateOf(m, &planner.run.data, &self.sim);
                for (self.to_planner, 0..) |j, i| {
                    for (0..3) |axis| {
                        self.last[i * 3 + axis] = planner.applied[j * 3 + axis] / student_scale;
                    }
                }
                const row: []f32 = try demo.observations.addManyAsSlice(gpa, demo.width);
                // The state is frame f - 1's: the reference lands at f, the lookahead beyond.
                const at: u32 = @intCast(f - 1);
                robot_policy.observeFrom(m, self.subset, fleet, clip, at, self.sim, &self.views, self.last, row);
                const label: []f32 = try demo.labels.addManyAsSlice(gpa, demo.dofs);
                for (self.to_planner, 0..) |j, i| {
                    const raw: Vec = planner.offsetAt(planner.best, 0.0, j);
                    label[i * 3 + 0] = raw[0] / student_scale;
                    label[i * 3 + 1] = raw[1] / student_scale;
                    label[i * 3 + 2] = raw[2] / student_scale;
                }
            }
            _ = try planner.act(clip, f);
            if (planner.run.lost(clip, f)) {
                return f - from;
            }
        }
        // Frames stepped (from + 1 .. last_frame - 1) - a loss at f returns f - from, the same count.
        return last_frame - from - 1;
    }
};

test "robot_geno: D5 recorder - each observation's last action is what DReCon's controller holds" {
    // The recorder's own contract: an observation's LAST-ACTION slot (its final `dofs` numbers - the only part
    // that carries history) must be exactly what DReCon's controller would hold at that decision after the
    // recorded labels so far - the first one zero, the filter's rest after a reset.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = standing_armature;
        }
    }
    const build_options: rbt.Options = physicsOptions();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, build_options);
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
    defer clip.deinit();
    var lift_probe: rbt.Data = try .init(gpa, m);
    defer lift_probe.deinit();
    _ = restClipOnFloor(m, &lift_probe, &clip, 0.001);
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&clip}, .{
        .envs = 1,
        .capacity = 16,
        .action_scale = student_scale,
        // The D-phase condition (servo, floor, rest; default reward and limits) - see `servo_task`.
        .task = servo_task,
    });
    defer fleet.deinit();

    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    var planner: Planner = try .init(gpa, &run, &imported, d5_teacher);
    defer planner.deinit();
    var recorder: DemoRecorder = try .init(gpa, &imported, &planner);
    defer recorder.deinit();
    var demo: Demo = recorder.newDemo();
    defer demo.deinit(gpa);
    const kept: usize = try recorder.record(&planner, fleet, &clip, 360, 60, .{}, 0, &demo);

    var controller: robot_policy.Controller = try .init(gpa, m, recorder.subset, 1, .{ .beta = 0.2, .decimation = 2 });
    defer controller.deinit();
    const dofs: usize = demo.dofs;
    var worst: f32 = 0.0;
    var largest_label: f32 = 0.0;
    for (0..demo.rows()) |row| {
        const slot: []const f32 = demo.observation(row)[demo.width - dofs ..];
        for (slot, controller.lastAction(0)) |recorded, held| {
            worst = @max(worst, @abs(recorded - held));
        }
        for (demo.label(row)) |value| {
            largest_label = @max(largest_label, @abs(value));
        }
        // A decision, then its held step: the controller consumes the label once.
        _ = controller.apply(demo.label(row));
        _ = controller.apply(demo.label(row));
    }
    report.print("\n  D5 recorder: kept up {d} frames, {d} rows of {d} + {d}; last-action slot vs DReCon's " ++
        "controller: at most {e:.2} apart; largest label {d:.2}\n", .{
        kept,
        demo.rows(),
        demo.width,
        dofs,
        worst,
        largest_label,
    });
    try expect(demo.width == robot_policy.observationSize(recorder.subset));
    // One row a decision, a decision every 2nd frame from the first: exactly ceil(kept / 2).
    try expect(demo.rows() == @divCeil(kept, 2));
    try expect(worst < 1.0e-6);
    try expect(largest_label <= 1.0 + 1.0e-5);
}

test "robot_geno: D5 step 2 - the teacher's decisions replayed through DReCon's controller give its own targets" {
    // The recorder's contract (D5.3 step 2). The teacher decides on DReCon's clock through DReCon's filter; a
    // decision's LABEL is its raw first offset / the student's scale. If those labels are what a DReCon policy
    // should output, then feeding them to DReCon's own `Controller` (filter, hold between decisions, expansion
    // to the model's action) and `applyAction` must rebuild the teacher's targets - every physics step, decision
    // or held. Any disagreement in the filter's formula, the hold's timing, the joint order (the subset lists
    // freedoms in MODEL order; the planner in `drecon_actuated`'s) or the rotation convention shows up here.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    const dance_bytes: []const u8 = assets.dance1.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = standing_armature;
        }
    }
    const build_options: rbt.Options = physicsOptions();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, build_options);
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, dance_bytes);
    defer capture.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
    defer clip.deinit();
    var lift_probe: rbt.Data = try .init(gpa, m);
    defer lift_probe.deinit();
    _ = restClipOnFloor(m, &lift_probe, &clip, 0.001);

    var run: ServoRun = undefined;
    try run.init(gpa, &imported, floor_friction);
    defer run.deinit();
    var planner: Planner = try .init(gpa, &run, &imported, d5_teacher);
    defer planner.deinit();
    var subset: robot_policy.Subset = try robot_policy.subsetFor(
        gpa,
        m,
        imported.names,
        &drecon_watched,
        &drecon_actuated,
    );
    defer subset.deinit(gpa);
    var controller: robot_policy.Controller = try .init(gpa, m, subset, 1, .{ .beta = 0.2, .decimation = 2 });
    defer controller.deinit();
    // The subset's joints (model order) -> the planner's (drecon_actuated order), by qpos address.
    const to_planner: []usize = try gpa.alloc(usize, subset.joints.len);
    defer gpa.free(to_planner);
    for (subset.joints, 0..) |joint, i| {
        const adr: usize = m.joint_first_coordinate[joint];
        to_planner[i] = for (planner.joint_adr, 0..) |planned, j| {
            if (planned == adr) {
                break j;
            }
        } else return error.JointNotPlanned;
    }
    try expect(subset.dofs == planner.joint_adr.len * 3);

    const nq: usize = m.coordinate_count;
    const label: []f32 = try gpa.alloc(f32, subset.dofs);
    defer gpa.free(label);
    @memset(label, 0.0);
    const replayed: []f32 = try gpa.alloc(f32, nq);
    defer gpa.free(replayed);
    const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(scratch);

    const from: usize = 360;
    try run.start(&clip, from);
    @memset(planner.applied, 0.0);
    planner.phase = 0;
    @memset(planner.nominal, 0.0);
    var worst: f32 = 0.0;
    var decisions: usize = 0;
    var largest_label: f32 = 0.0;
    var f: usize = from + 1;
    while (f < from + 1 + 60) : (f += 1) {
        if (planner.phase % 2 == 0) {
            try planner.choose(&clip, f);
            // The decision's label, in the SUBSET's order: the raw first offset / the student's scale.
            for (to_planner, 0..) |j, i| {
                const raw: Vec = planner.offsetAt(planner.best, 0.0, j);
                label[i * 3 + 0] = raw[0] / student_scale;
                label[i * 3 + 1] = raw[1] / student_scale;
                label[i * 3 + 2] = raw[2] / student_scale;
            }
            for (label) |value| {
                largest_label = @max(largest_label, @abs(value));
            }
            decisions += 1;
        }
        _ = try planner.act(&clip, f);
        // DReCon's path: the controller filters (at its decisions) and holds; the task applies the offsets.
        const full: []const f32 = controller.apply(label);
        robot_track.applyAction(m, clip.targets[f * nq ..][0..nq], full, student_scale, scratch, replayed);
        for (planner.joint_adr) |adr| {
            for (0..4) |c| {
                const a: f32 = planner.target[adr + c];
                const b: f32 = replayed[adr + c];
                // A quaternion and its negative are the same turn.
                const same: f32 = @min(@abs(a - b), @abs(a + b));
                worst = @max(worst, same);
            }
        }
    }
    report.print("\n  D5 step 2: {d} decisions over 60 steps; teacher vs DReCon's controller targets " ++
        "differ by at most {e:.2} (largest label {d:.2} units)\n", .{ decisions, worst, largest_label });
    try expect(decisions == 30);
    try expect(worst < 1.0e-5);
    // Labels the student can express: the teacher's reach is the student's scale.
    try expect(largest_label <= 1.0 + 1.0e-5);
}

test "robot_geno: D5 (i) - the teacher's decisions replayed in the trainer's fleet track the teacher's own run" {
    // Do the demonstrations TRANSFER? The teacher acts through `ServoRun`; the student lives in a
    // `robot_track.Fleet`, stepped by `driveOnce`. If those were different physics, the clone would be taught
    // right answers to the wrong world - which alone would explain a clone that fits its teacher and falls.
    // So: one fleet character is placed in the teacher's exact starting state (its data copied, not reset -
    // any difference in reset order is taken out), and the teacher's labels are replayed OPEN-LOOP through
    // DReCon's controller, exactly as the trainer steps it. Same physics diverges only by chaos from rounding;
    // different physics shows millimetres within a few steps.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        .action_scale = student_scale,
        // The D-phase condition (servo, floor, rest; default reward and limits) - see `servo_task`.
        .task = servo_task,
    });
    defer fleet.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    var planner: Planner = try .init(gpa, &run, &task.imported, d5_teacher);
    defer planner.deinit();
    var recorder: DemoRecorder = try .init(gpa, &task.imported, &planner);
    defer recorder.deinit();
    var controller: robot_policy.Controller = try .init(gpa, m, recorder.subset, 1, .{ .beta = 0.2, .decimation = 2 });
    defer controller.deinit();
    const label: []f32 = try gpa.alloc(f32, recorder.subset.dofs);
    defer gpa.free(label);
    @memset(label, 0.0);
    var teacher_state: robot_track.State = try .init(gpa, m.body_count);
    defer teacher_state.deinit(gpa);
    var fleet_state: robot_track.State = try .init(gpa, m.body_count);
    defer fleet_state.deinit(gpa);

    const from: usize = 360;
    const frames: usize = 60;
    try run.start(&task.clip, from);
    @memset(planner.applied, 0.0);
    planner.phase = 0;
    @memset(planner.nominal, 0.0);
    // The fleet's character: the teacher's starting state, exactly.
    @memcpy(fleet.data[0].joint_positions, run.data.joint_positions);
    @memcpy(fleet.data[0].joint_velocities, run.data.joint_velocities);
    // Placing a state is a SHOVE: the fleet skips `forward` while the data's stage watermark says its derived
    // quantities are current, so they must be recomputed here - or the first step collides and servos with the
    // body poses of the fleet's own random reset (measured: a 10 mm jolt at step 1).
    rbt.forward(m, &fleet.data[0]);
    fleet.placeReferenceAt(0, @intCast(from));
    fleet.steps[0] = 0;

    var apart: [frames]f32 = undefined;
    var compared: usize = 0;
    var teacher_fell: bool = false;
    var f: usize = from + 1;
    while (f < from + 1 + frames) : (f += 1) {
        if (planner.phase % 2 == 0) {
            try planner.choose(&task.clip, f);
            for (recorder.to_planner, 0..) |j, i| {
                const raw: Vec = planner.offsetAt(planner.best, 0.0, j);
                label[i * 3 + 0] = raw[0] / student_scale;
                label[i * 3 + 1] = raw[1] / student_scale;
                label[i * 3 + 2] = raw[2] / student_scale;
            }
        }
        _ = try planner.act(&task.clip, f);
        if (planner.run.lost(&task.clip, f)) {
            teacher_fell = true;
        }
        _ = fleet.step(controller.apply(label));
        if (fleet.dones[0]) {
            break;
        }
        robot_track.stateOf(m, &run.data, &teacher_state);
        robot_track.stateOf(m, &fleet.data[0], &fleet_state);
        var worst: f32 = 0.0;
        for (teacher_state.positions, fleet_state.positions) |a, b| {
            worst = @max(worst, length3(a - b));
        }
        apart[compared] = worst;
        compared += 1;
        if (teacher_fell) {
            break;
        }
    }
    report.print("\n  D5 (i): teacher (ServoRun) vs its labels replayed in the fleet, from frame {d}: {d} steps " ++
        "compared (teacher fell: {}, fleet done early: {});\n  worst body apart (mm) at step", .{
        from,
        compared,
        teacher_fell,
        compared < frames and !teacher_fell,
    });
    for ([_]usize{ 1, 2, 5, 10, 20, 30, 45, 60 }) |at| {
        if (at <= compared) {
            report.print(" {d}: {d:.6}", .{ at, apart[at - 1] * 1000.0 });
        }
    }
    report.print("\n", .{});
    // MEASURED (Sep 25): 89 nm after one step, under 0.6 um through step 45 - the same physics to rounding; by
    // step 60, 29 mm (a sub-micron difference flips a contact: the sensitivity of contact, not a mismatch).
    try expect(compared >= 30);
    try expect(apart[29] < 1.0e-5);
}

test "robot_geno: D5 (ii) - the teacher's label at a state: how much is signal, how much sampling noise?" {
    // The clone memorised its demonstrations and predicts unseen starts WORSE than a constant (held-out error
    // 0.0199 vs always-zero 0.0111). Either the labels are mostly noise - MPPI's choice at a state carries its
    // sampling randomness, so a state has no single answer, only an EXPECTED one - or they are consistent and the
    // observation lacks what they depend on. Measured directly: at 20 of the teacher's own decisions it re-plans
    // K times from the IDENTICAL state (physics, plan, filter, clock) with different seeds; the labels' spread
    // across seeds is the noise, the spread of their means across states the signal.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing but its own setup, so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    var planner: Planner = try .init(gpa, &run, &task.imported, d5_teacher);
    defer planner.deinit();
    var recorder: DemoRecorder = try .init(gpa, &task.imported, &planner);
    defer recorder.deinit();
    var moment: ServoRun.Snapshot = try .init(gpa, m);
    defer moment.deinit(gpa);
    const dofs: usize = recorder.subset.dofs;
    const nominal: []f32 = try gpa.dupe(f32, planner.nominal);
    defer gpa.free(nominal);
    const applied: []f32 = try gpa.dupe(f32, planner.applied);
    defer gpa.free(applied);
    const seeds: usize = 4;
    const decisions: usize = 20;
    const labels: []f32 = try gpa.alloc(f32, decisions * seeds * dofs);
    defer gpa.free(labels);

    try run.start(&task.clip, 360);
    @memset(planner.applied, 0.0);
    planner.phase = 0;
    @memset(planner.nominal, 0.0);
    var decided: usize = 0;
    var f: usize = 361;
    while (decided < decisions and f < task.clip.frame_count) : (f += 1) {
        if (planner.phase % 2 == 0) {
            run.save(&moment);
            @memcpy(nominal, planner.nominal);
            @memcpy(applied, planner.applied);
            const kept_rng = planner.rng;
            for (0..seeds) |k| {
                run.restore(&moment);
                @memcpy(planner.nominal, nominal);
                @memcpy(planner.applied, applied);
                planner.rng = Random.DefaultPrng.init(7000 + 31 * decided + k);
                try planner.choose(&task.clip, f);
                const label: []f32 = labels[(decided * seeds + k) * dofs ..][0..dofs];
                for (recorder.to_planner, 0..) |j, i| {
                    const raw: Vec = planner.offsetAt(planner.best, 0.0, j);
                    label[i * 3 + 0] = raw[0] / student_scale;
                    label[i * 3 + 1] = raw[1] / student_scale;
                    label[i * 3 + 2] = raw[2] / student_scale;
                }
            }
            // Then the real decision, exactly as if nothing had been tried.
            run.restore(&moment);
            @memcpy(planner.nominal, nominal);
            @memcpy(planner.applied, applied);
            planner.rng = kept_rng;
            try planner.choose(&task.clip, f);
            decided += 1;
        }
        _ = try planner.act(&task.clip, f);
        if (planner.run.lost(&task.clip, f)) {
            break;
        }
    }
    // Noise: each label's distance from its state's mean over seeds. Signal: the state means' spread.
    var noise: f64 = 0.0;
    var signal: f64 = 0.0;
    var square: f64 = 0.0;
    const grand: []f64 = try gpa.alloc(f64, dofs);
    defer gpa.free(grand);
    @memset(grand, 0.0);
    const means: []f64 = try gpa.alloc(f64, decided * dofs);
    defer gpa.free(means);
    for (0..decided) |d| {
        for (0..dofs) |i| {
            var mean: f64 = 0.0;
            for (0..seeds) |k| {
                const value: f64 = labels[(d * seeds + k) * dofs + i];
                mean += value;
                square += value * value;
            }
            mean /= @floatFromInt(seeds);
            means[d * dofs + i] = mean;
            grand[i] += mean / _f64(decided);
            for (0..seeds) |k| {
                const gap: f64 = labels[(d * seeds + k) * dofs + i] - mean;
                noise += gap * gap;
            }
        }
    }
    for (0..decided) |d| {
        for (0..dofs) |i| {
            const gap: f64 = means[d * dofs + i] - grand[i];
            signal += gap * gap;
        }
    }
    const cells: f64 = @floatFromInt(decided * dofs);
    // Unbiased within-state variance (seeds - 1), and the between-state variance of the means.
    noise /= cells * _f64(seeds - 1);
    signal /= cells;
    square /= cells * _f64(seeds);
    report.print("\n  D5 (ii): {d} decisions x {d} seeds - labels' mean square {d:.4}; sampling noise (within a " ++
        "state) {d:.4}, signal (between states) {d:.4}; signal / noise {d:.2}\n", .{
        decided,
        seeds,
        square,
        noise,
        signal,
        signal / @max(noise, 1.0e-12),
    });
    try expect(decided == decisions);
}

test "robot_geno: D5 (ii-b) - how much does the teacher's label depend on the plan it carries?" {
    // (ii) held the plan fixed and found the labels 4x more signal than sampling noise. But the student never
    // sees the plan the teacher carries from one decision to the next - so how much of a label is THAT memory?
    // At 20 of the teacher's decisions it re-plans twice from the identical state (physics, filter, clock) with
    // the SAME seed - its warm plan, then a cold (zero) one: with the random draws identical, their difference
    // is the plan memory alone. Compared with the signal between states: comparable means the teacher's answer
    // hangs on something the student cannot see, and labels must come from a teacher without that memory.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing but its own setup, so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    var planner: Planner = try .init(gpa, &run, &task.imported, d5_teacher);
    defer planner.deinit();
    var recorder: DemoRecorder = try .init(gpa, &task.imported, &planner);
    defer recorder.deinit();
    var moment: ServoRun.Snapshot = try .init(gpa, m);
    defer moment.deinit(gpa);
    const dofs: usize = recorder.subset.dofs;
    const nominal: []f32 = try gpa.dupe(f32, planner.nominal);
    defer gpa.free(nominal);
    const applied: []f32 = try gpa.dupe(f32, planner.applied);
    defer gpa.free(applied);
    const decisions: usize = 20;
    const warm: []f32 = try gpa.alloc(f32, decisions * dofs);
    defer gpa.free(warm);
    const cold: []f32 = try gpa.alloc(f32, decisions * dofs);
    defer gpa.free(cold);

    try run.start(&task.clip, 360);
    @memset(planner.applied, 0.0);
    planner.phase = 0;
    @memset(planner.nominal, 0.0);
    var decided: usize = 0;
    var f: usize = 361;
    while (decided < decisions and f < task.clip.frame_count) : (f += 1) {
        if (planner.phase % 2 == 0) {
            run.save(&moment);
            @memcpy(nominal, planner.nominal);
            @memcpy(applied, planner.applied);
            const kept_rng = planner.rng;
            for ([_][]f32{ warm, cold }, 0..) |into, variant| {
                run.restore(&moment);
                @memcpy(planner.nominal, nominal);
                if (variant == 1) {
                    @memset(planner.nominal, 0.0);
                }
                @memcpy(planner.applied, applied);
                planner.rng = Random.DefaultPrng.init(9000 + decided);
                try planner.choose(&task.clip, f);
                const label: []f32 = into[decided * dofs ..][0..dofs];
                for (recorder.to_planner, 0..) |j, i| {
                    const raw: Vec = planner.offsetAt(planner.best, 0.0, j);
                    label[i * 3 + 0] = raw[0] / student_scale;
                    label[i * 3 + 1] = raw[1] / student_scale;
                    label[i * 3 + 2] = raw[2] / student_scale;
                }
            }
            run.restore(&moment);
            @memcpy(planner.nominal, nominal);
            @memcpy(planner.applied, applied);
            planner.rng = kept_rng;
            try planner.choose(&task.clip, f);
            decided += 1;
        }
        _ = try planner.act(&task.clip, f);
        if (planner.run.lost(&task.clip, f)) {
            break;
        }
    }
    var memory: f64 = 0.0;
    var signal: f64 = 0.0;
    var cold_square: f64 = 0.0;
    for (0..dofs) |i| {
        var mean: f64 = 0.0;
        for (0..decided) |d| {
            mean += warm[d * dofs + i];
        }
        mean /= _f64(decided);
        for (0..decided) |d| {
            const w: f64 = warm[d * dofs + i];
            const c: f64 = cold[d * dofs + i];
            memory += (w - c) * (w - c);
            signal += (w - mean) * (w - mean);
            cold_square += c * c;
        }
    }
    const cells: f64 = _f64(decided * dofs);
    memory /= cells;
    signal /= cells;
    cold_square /= cells;
    report.print("\n  D5 (ii-b): {d} decisions - warm vs cold plan, same seed: apart {d:.4} per number; " ++
        "signal between states {d:.4} (memory / signal {d:.2}); cold labels' mean square {d:.4}\n", .{
        decided,
        memory,
        signal,
        memory / @max(signal, 1.0e-12),
        cold_square,
    });
    try expect(decided == decisions);
}

test "robot_geno: D5.5 - calibrating perturbed starts: how often the servo alone survives them" {
    // D5.5's calibration: perturbations should be HARD BUT RECOVERABLE - set where the servo alone survives about
    // half the time. From 30 starts across the task's dance, each perturbed (`robot_track.perturbStart`), the
    // servo alone for up to 60 frames (1 s): the share that last it, and the mean frames kept.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    const scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(scratch);
    const levels = [_]robot_track.StartNoise{
        .{},
        .{ .pose = 0.05, .velocity = 0.25 },
        .{ .pose = 0.1, .velocity = 0.5 },
        .{ .pose = 0.2, .velocity = 1.0 },
    };
    const starts: usize = 30;
    const cap: usize = 60;
    for (levels) |noise| {
        var rng: Random.DefaultPrng = .init(77);
        var lasted: usize = 0;
        var frames_kept: usize = 0;
        for (0..starts) |s| {
            const from: usize = 10 + s * ((task.clip.frame_count - cap - 20) / starts);
            try run.start(&task.clip, from);
            robot_track.perturbStart(m, &run.data, noise, .{ .stream = rng.random() }, 0.001, scratch);
            var f: usize = from + 1;
            while (f <= from + cap) : (f += 1) {
                _ = try run.step(&task.clip, f);
                if (run.lost(&task.clip, f)) {
                    break;
                }
            }
            frames_kept += f - from - 1;
            if (f > from + cap) {
                lasted += 1;
            }
        }
        report.print("\n  D5.5 calibration: pose {d:.2} rad, kick {d:.2} m/s - the servo alone lasts 1 s from " ++
            "{d} of {d} perturbed starts (mean {d:.1} frames)", .{
            noise.pose,
            noise.velocity,
            lasted,
            starts,
            _f32(frames_kept) / _f32(starts),
        });
    }
    report.print("\n", .{});
}

test "robot_geno: ON.2.1 - feasibility: can the servo alone, or the teacher, track the whole dance and get up?" {
    // The overnight run's first question, asked before any GPU time is spent: is each motion PHYSICALLY within
    // reach? The teacher plays every candidate out in the true simulator - it cannot be fooled by a model - so if
    // even it cannot get Geno's head back up off the floor, no learner will, however long it trains, and the
    // physics (servo authority, contacts, 60 Hz) is the work. If it can, the task is feasible and a learner's job
    // is to amortise it. For the get-up, the starts run from just before the lying pose through the rise; the
    // number that decides is the highest the head gets, against the reference's highest over the same frames.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const cap: usize = 240;
    for ([_]Motion{ .getup, .dance }) |motion| {
        const task: *GenoTask = try GenoTask.init(gpa, motion);
        defer task.deinit();
        const m: *rbt.Model = &task.imported.model;
        const clip: *const dance.Clip = &task.clip;
        const head: usize = for (task.imported.names, 0..) |name, body| {
            if (eql(u8, name, "Head")) {
                break body;
            }
        } else return error.NoHead;
        // The reference's head height at every frame, and where it is lowest (lying on the floor).
        var probe: rbt.Data = try .init(gpa, m);
        defer probe.deinit();
        const heights: []f32 = try gpa.alloc(f32, clip.frame_count);
        defer gpa.free(heights);
        var lowest: usize = 0;
        for (heights, 0..) |*height, f| {
            @memcpy(probe.joint_positions, clip.pose(f)[clip.nq - m.coordinate_count ..]);
            probe.stage = .stale;
            rbt.kinematics(m, &probe);
            height.* = probe.body_positions[head][2];
            if (height.* < heights[lowest]) {
                lowest = f;
            }
        }
        // The starts: for the get-up, from just before the lowest pose on through the rise; for the dance, spread.
        var starts: [6]usize = undefined;
        for (&starts, 0..) |*start, k| {
            const spread: usize = switch (motion) {
                .getup => (lowest -| 30) + k * 45,
                else => 30 + k * ((clip.frame_count - cap - 60) / starts.len),
            };
            start.* = @min(spread, clip.frame_count - cap - 2);
        }
        var run: ServoRun = undefined;
        try run.init(gpa, &task.imported, floor_friction);
        defer run.deinit();
        var planner: Planner = try .init(gpa, &run, &task.imported, d5_teacher);
        defer planner.deinit();
        report.print("\n  ON.2.1 {s}: {d} frames ({d:.1} s); the reference's head lowest {d:.2} m at frame {d}, " ++
            "highest {d:.2} m\n", .{
            @tagName(motion),
            clip.frame_count,
            _f32(clip.frame_count) / 60.0,
            heights[lowest],
            lowest,
            std.mem.max(f32, heights),
        });
        for (starts) |from| {
            var kept: [2]usize = undefined;
            var head_best: [2]f32 = .{ 0.0, 0.0 };
            for (0..2) |who| {
                try run.start(clip, from);
                @memset(planner.applied, 0.0);
                planner.phase = 0;
                @memset(planner.nominal, 0.0);
                var f: usize = from + 1;
                while (f <= from + cap) : (f += 1) {
                    _ = if (who == 0) try run.step(clip, f) else try planner.step(clip, f);
                    head_best[who] = @max(head_best[who], run.data.body_positions[head][2]);
                    if (run.lost(clip, f)) {
                        break;
                    }
                }
                kept[who] = f - from - 1;
            }
            const reference_best: f32 = std.mem.max(f32, heights[from .. from + cap]);
            report.print("    from {d}: servo {d} frames (head up to {d:.2} m) | teacher {d} frames " ++
                "(head up to {d:.2} m) | the reference's head up to {d:.2} m\n", .{
                from,
                kept[0],
                head_best[0],
                kept[1],
                head_best[1],
                reference_best,
            });
        }
    }
}

test "robot_geno: ON.2.1b - the floor-to-crouch lift: a search problem or a physics problem?" {
    // ON.2.1 found the teacher cannot lift Geno off the floor (from the get-up's lying frames its head stays at
    // ~0.5 m while the reference's climbs past 1 m). Two causes need different cures, so they are separated here:
    // SEARCH - a 0.25 s horizon may be too short to find the push-up - against PHYSICS - the standing armature
    // (2.0, which multiplies every joint's inertia) makes fast movement sluggish, and the servo's acceleration
    // cap bounds its authority. Judged by the head: the highest it gets, how far below the reference's it stays
    // on average, and when the paper's rule (head 25 cm off the reference's, after 48 frames) would end it.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .getup);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    const clip: *const dance.Clip = &task.clip;
    const head: usize = for (task.imported.names, 0..) |name, body| {
        if (eql(u8, name, "Head")) {
            break body;
        }
    } else return error.NoHead;
    var probe: rbt.Data = try .init(gpa, m);
    defer probe.deinit();
    const heights: []f32 = try gpa.alloc(f32, clip.frame_count);
    defer gpa.free(heights);
    for (heights, 0..) |*height, f| {
        @memcpy(probe.joint_positions, clip.pose(f)[clip.nq - m.coordinate_count ..]);
        probe.stage = .stale;
        rbt.kinematics(m, &probe);
        height.* = probe.body_positions[head][2];
    }
    // The armature each freedom was built with, restored at the end.
    const built: []f32 = try gpa.dupe(f32, m.dof_armature);
    defer gpa.free(built);
    defer @memcpy(m.dof_armature, built);

    const Variant = struct {
        name: []const u8,
        horizon: usize,
        samples: usize,
        armature: f32,
        max_acceleration: f32,
    };
    const variants = [_]Variant{
        .{
            .name = "A baseline",
            .horizon = d5_teacher.horizon,
            .samples = d5_teacher.samples,
            .armature = standing_armature,
            .max_acceleration = servo_gains.max_acceleration,
        },
        .{
            .name = "B more search (30 steps x 32 samples)",
            .horizon = 30,
            .samples = 32,
            .armature = standing_armature,
            .max_acceleration = servo_gains.max_acceleration,
        },
        .{
            .name = "C agile (armature 0.5)",
            .horizon = d5_teacher.horizon,
            .samples = d5_teacher.samples,
            .armature = 0.5,
            .max_acceleration = servo_gains.max_acceleration,
        },
        .{
            .name = "D agile + strong (cap 6000)",
            .horizon = d5_teacher.horizon,
            .samples = d5_teacher.samples,
            .armature = 0.5,
            .max_acceleration = 6000.0,
        },
    };
    const starts = [_]usize{ 509, 554 };
    const cap: usize = 240;
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    for (variants) |variant| {
        for (m.dof_armature, built) |*armature, original| {
            armature.* = if (original == standing_armature) variant.armature else original;
        }
        run.gains.max_acceleration = variant.max_acceleration;
        var teacher: Planner.Options = d5_teacher;
        teacher.horizon = variant.horizon;
        teacher.samples = variant.samples;
        var planner: Planner = try .init(gpa, &run, &task.imported, teacher);
        defer planner.deinit();
        report.print("\n  ON.2.1b {s}:", .{variant.name});
        for (starts) |from| {
            try run.start(clip, from);
            @memset(planner.applied, 0.0);
            planner.phase = 0;
            @memset(planner.nominal, 0.0);
            var head_best: f32 = 0.0;
            var deficit: f32 = 0.0;
            var head_rule_ends: ?usize = null;
            var f: usize = from + 1;
            while (f <= from + cap) : (f += 1) {
                _ = try planner.step(clip, f);
                const height: f32 = run.data.body_positions[head][2];
                head_best = @max(head_best, height);
                deficit += @max(0.0, heights[f] - height);
                if (head_rule_ends == null and f - from > 48 and @abs(height - heights[f]) > 0.25) {
                    head_rule_ends = f - from;
                }
            }
            const reference_best: f32 = std.mem.max(f32, heights[from .. from + cap]);
            report.print("\n    from {d}: head up to {d:.2} m (reference {d:.2}), on average {d:.2} m below it; " ++
                "the head rule ends it at frame {?d}", .{
                from,
                head_best,
                reference_best,
                deficit / _f32(cap),
                head_rule_ends,
            });
        }
    }
    report.print("\n", .{});
}

/// One variant of the floor-lift trial (ON.2.1c, 2.1d): which joints the teacher plans, the ball joints'
/// armature, and how much gravity counts in its cost (`Planner.Options.height_weight`, `up_weight`).
const LiftVariant = struct {
    name: []const u8,
    /// Every ball joint in the plan, or DReCon's ten.
    every_joint: bool,
    armature: f32,
    height_weight: f32 = 0.0,
    up_weight: f32 = 0.0,
    height_tolerance: f32 = 0.0,
    up_tolerance: f32 = 0.0,
    root_height_weight: f32 = 0.0,
    /// Heights counted on the body's axis only (`axis_bodies`).
    axis: bool = false,
    /// Gravity gated by the reference's posture (`Planner.Options.posture_gate`).
    posture: bool = false,
    /// The root's drift against the shape (`Planner.Options.across_weight`).
    across_weight: f32 = 0.3,
    /// The teacher's check WITHOUT T2's worst-body and T3's contact limits (`FailureCheck.termination`) - the rule
    /// its early warning (`danger` x every limit) was tuned under.
    without_t2_t3_limits: bool = false,
};

/// ON.2.1's floor-lift trial: from three floor starts of the get-up (509 lying, 530, 554 the rise beginning),
/// the teacher under each variant for 4 s - the highest the head gets, against the reference's highest over the
/// same frames, and how far below the reference's head it runs on average.
fn floorLift(
    gpa: Allocator,
    label: []const u8,
    variants: []const LiftVariant,
) !void {
    const task: *GenoTask = try GenoTask.init(gpa, .getup);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    const clip: *const dance.Clip = &task.clip;
    const head: usize = for (task.imported.names, 0..) |name, body| {
        if (eql(u8, name, "Head")) {
            break body;
        }
    } else return error.NoHead;
    // The reference's head height at every frame.
    var probe: rbt.Data = try .init(gpa, m);
    defer probe.deinit();
    const heights: []f32 = try gpa.alloc(f32, clip.frame_count);
    defer gpa.free(heights);
    for (heights, 0..) |*height, f| {
        @memcpy(probe.joint_positions, clip.pose(f)[clip.nq - m.coordinate_count ..]);
        probe.stage = .stale;
        rbt.kinematics(m, &probe);
        height.* = probe.body_positions[head][2];
    }
    // Every ball joint, for the variants that plan them all.
    var every: ArrayList([]const u8) = .empty;
    defer every.deinit(gpa);
    for (m.joint_type, m.joint_body) |kind, body| {
        if (kind == .ball) {
            try every.append(gpa, task.imported.names[body]);
        }
    }
    // The armature is changed in the built model and put back afterwards.
    const built: []f32 = try gpa.dupe(f32, m.dof_armature);
    defer gpa.free(built);
    defer @memcpy(m.dof_armature, built);
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    const starts = [_]usize{ 509, 530, 554 };
    const cap: usize = 240;
    for (variants) |variant| {
        for (m.dof_armature, built) |*value, original| {
            value.* = if (original == standing_armature) variant.armature else original;
        }
        var teacher: Planner.Options = d5_teacher;
        if (variant.every_joint) {
            teacher.actuated = every.items;
        }
        teacher.height_weight = variant.height_weight;
        teacher.up_weight = variant.up_weight;
        teacher.height_tolerance = variant.height_tolerance;
        teacher.up_tolerance = variant.up_tolerance;
        teacher.root_height_weight = variant.root_height_weight;
        if (variant.axis) {
            teacher.height_bodies = &axis_bodies;
        }
        teacher.posture_gate = variant.posture;
        teacher.across_weight = variant.across_weight;
        run.check.termination = task_termination;
        if (variant.without_t2_t3_limits) {
            run.check.termination.worst_body = 1.0e30;
            run.check.termination.unexpected_contact = 1.0e30;
        }
        var planner: Planner = try .init(gpa, &run, &task.imported, teacher);
        defer planner.deinit();
        report.print("\n  {s} {s} ({d} joints):", .{ label, variant.name, planner.joint_adr.len });
        for (starts) |from| {
            try run.start(clip, from);
            @memset(planner.applied, 0.0);
            planner.phase = 0;
            @memset(planner.nominal, 0.0);
            var head_best: f32 = 0.0;
            var deficit: f32 = 0.0;
            var f: usize = from + 1;
            while (f <= from + cap) : (f += 1) {
                _ = try planner.step(clip, f);
                const height: f32 = run.data.body_positions[head][2];
                head_best = @max(head_best, height);
                deficit += @max(0.0, heights[f] - height);
            }
            report.print("\n    from {d}: head up to {d:.2} m (reference {d:.2}), on average {d:.2} m below it", .{
                from,
                head_best,
                std.mem.max(f32, heights[from .. from + cap]),
                deficit / _f32(cap),
            });
        }
    }
    report.print("\n", .{});
}

test "robot_geno: ON.2.1c - the floor lift with EVERY joint in the plan" {
    // ON.2.1b: more search changed nothing; lighter joints (armature 0.5) helped once. A search that finds
    // nothing however wide suggests the wrong SPACE: the teacher moves only DReCon's ten joints - no elbows,
    // shoulders, upper spine or neck, exactly what pushes a body off the floor. So: every ball joint in the
    // plan (E), and with armature 0.5 as well (F), from three floor starts (single runs are noisy).
    // Every ball joint, by the name of the body it moves.
    // MEASURED (Sep 26): E - 0.46 / 0.58 / 0.55 m (references 0.99 / 1.24 / 1.43); F - 0.41 / 0.52 / 0.75 m.
    // Every joint barely helps: the search space was not the problem.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    try floorLift(testing_allocator, "ON.2.1c", &.{
        .{ .name = "E every joint", .every_joint = true, .armature = standing_armature },
        .{ .name = "F every joint + armature 0.5", .every_joint = true, .armature = 0.5 },
    });
}

test "robot_geno: ON.2.1d - the floor lift with GRAVITY in the teacher's cost" {
    // Search (2.1b), agility, authority and every joint (2.1c) all failed the same way - so suspect what the
    // teacher is ASKED to do. Its cost measured the shape from the root's own position and rotation, so the
    // body's height and its tilt against gravity dropped out: lying with the right joint angles cost what
    // kneeling upright with them costs, and the only vertical signal was the fall rule's cliff. Now with
    // SuperTrack's own gravity terms (every body's height, and the up vector in the root's frame).
    // MEASURED (Sep 26): G - 0.69 / 1.12 / 1.26 m (references 0.99 / 1.24 / 1.43), H - 0.77 / 0.92 / 1.28 m with
    // the head 0.21 m below the reference's on average (G 0.32-0.34). The teacher GETS UP: gravity was missing
    // from its cost, not search, agility, authority or joints. `d5_teacher` carries the gravity terms since.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    try floorLift(testing_allocator, "ON.2.1d", &.{
        .{
            .name = "G DReCon's joints + gravity",
            .every_joint = false,
            .armature = standing_armature,
            .height_weight = 1.0,
            .up_weight = 0.3,
        },
        .{
            .name = "H every joint, armature 0.5 + gravity",
            .every_joint = true,
            .armature = 0.5,
            .height_weight = 1.0,
            .up_weight = 0.3,
        },
    });
}

test "robot_geno: ON.2.1e - the floor lift with gravity HINGED (as the teacher now plans)" {
    // Gravity at full weight got Geno off the floor (2.1d: 0.69 / 1.12 / 1.26 m) but halved the dance; counted
    // only beyond 10 cm and ~11 degrees it keeps 3.27 s of the dance's 3.65. Does the lift survive the hinge?
    // MEASURED (Sep 26): G' 0.84 / 0.70 / 0.73 m, H' 0.86 / 0.91 / 0.85 m - the rise is lost. See `d5_teacher`.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    try floorLift(testing_allocator, "ON.2.1e", &.{
        .{
            .name = "G' DReCon's joints + hinged gravity",
            .every_joint = false,
            .armature = standing_armature,
            .height_weight = 1.0,
            .up_weight = 0.3,
            .height_tolerance = 0.1,
            .up_tolerance = 0.2,
        },
        .{
            .name = "H' every joint, armature 0.5 + hinged gravity",
            .every_joint = true,
            .armature = 0.5,
            .height_weight = 1.0,
            .up_weight = 0.3,
            .height_tolerance = 0.1,
            .up_tolerance = 0.2,
        },
    });
}

test "robot_geno: ON.2.1f - the floor lift with gravity only where the shape is blind (the root's height and tilt)" {
    // 2.1e: hinging every body's height kept the dance but cost the rise (0.70-0.91 m where full weight reached
    // 1.12-1.28). The shape already holds the limbs' heights relative to the root; what it drops is the root's own
    // height and tilt - so gravity goes exactly there, unhinged.
    // MEASURED (Sep 26): G'' 0.34 / 0.65 / 0.64 m, H'' 0.36 / 0.58 / 0.99 m, and the dance 2.49 s - no: the rise is
    // led by the torso and head, not the hips. See `d5_teacher`.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    try floorLift(testing_allocator, "ON.2.1f", &.{
        .{
            .name = "G'' DReCon's joints + the root's height and tilt",
            .every_joint = false,
            .armature = standing_armature,
            .up_weight = 0.3,
            .root_height_weight = 1.0,
        },
        .{
            .name = "H'' every joint, armature 0.5 + the root's height and tilt",
            .every_joint = true,
            .armature = 0.5,
            .up_weight = 0.3,
            .root_height_weight = 1.0,
        },
    });
}

test "robot_geno: ON.2.1g - the floor lift with gravity on the body's AXIS (one cost for every clip)" {
    // One cost must serve every clip (the real set: ~100, get-ups hidden in some). The rise is led by the torso and
    // head; the dance was hurt by chasing LIMB heights. So heights on the axis only - hips, spine, neck, head - with
    // the task's own model (standing armature: the model is no per-clip switch either).
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    try floorLift(testing_allocator, "ON.2.1g", &.{
        .{
            .name = "DReCon's joints + axis gravity",
            .every_joint = false,
            .armature = standing_armature,
            .height_weight = 1.0,
            .up_weight = 0.3,
            .axis = true,
        },
        .{
            .name = "every joint + axis gravity",
            .every_joint = true,
            .armature = standing_armature,
            .height_weight = 1.0,
            .up_weight = 0.3,
            .axis = true,
        },
    });
}

test "robot_geno: ON.2.1h - the floor lift with axis gravity GATED by the reference's posture (one cost, every clip)" {
    // Axis gravity lifted Geno best yet (2.1g: 0.98 / 1.23 m from 509 / 530, the reference's 0.99 / 1.24) but taxed the
    // dance's balance dips (2.18 s of 3.65). Gated by how low the REFERENCE is, it should cost a standing dance
    // nothing and a get-up nothing of its lift.
    // MEASURED (Sep 26): 0.75 / 0.91 / 1.19 m (mean shortfall 0.24 m, ungated 0.26) and the dance 3.43 s - one cost
    // for every clip. `d5_teacher` carries it.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    try floorLift(testing_allocator, "ON.2.1h", &.{
        .{
            .name = "DReCon's joints + axis gravity, posture-gated",
            .every_joint = false,
            .armature = standing_armature,
            .height_weight = 1.0,
            .up_weight = 0.3,
            .axis = true,
            .posture = true,
        },
    });
}

test "robot_geno: ON.0b - which limit of the one failure criterion ends the servo's runs?" {
    // Under the task's own termination the teacher's dance fell from 3.43 s (the old hips-35-cm rule) to 1.24 s, so
    // the task's rule is much stricter. If one of its limits fires during NORMAL tracking, every learner's episodes
    // end for nothing. The servo alone from 12 starts in each clip, run until the reference is lost: at that
    // moment, which limits are crossed, and by how much - EVERY limit of `task_termination`, found by walking the
    // struct (a hand-written list here had silently skipped the tilt limit).
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    for ([_]Motion{ .dance, .getup }) |motion| {
        const task: *GenoTask = try GenoTask.init(gpa, motion);
        defer task.deinit();
        const clip: *const dance.Clip = &task.clip;
        var run: ServoRun = undefined;
        try run.init(gpa, &task.imported, floor_friction);
        defer run.deinit();
        const limits: robot_track.Termination = run.check.termination;
        const info = @typeInfo(robot_track.Termination).@"struct";
        var crossed: [info.field_names.len]usize = @splat(0);
        var sums: [info.field_names.len]f32 = @splat(0.0);
        var ended: usize = 0;
        var frames: usize = 0;
        const starts: usize = 12;
        for (0..starts) |k| {
            const from: usize = 20 + k * ((clip.frame_count - 340) / starts);
            try run.start(clip, from);
            var f: usize = from + 1;
            while (f <= from + 300) : (f += 1) {
                _ = try run.step(clip, f);
                if (run.lost(clip, f)) {
                    const e: robot_track.TrackingError = run.check.last;
                    inline for (info.field_names, info.field_types, 0..) |name, field_type, i| {
                        if (field_type == f32) {
                            const value: f32 = @field(e, name);
                            sums[i] += value;
                            if (value > @field(limits, name)) {
                                crossed[i] += 1;
                            }
                        }
                    }
                    ended += 1;
                    break;
                }
            }
            frames += f - from - 1;
        }
        report.print("\n  ON.0b {s}: the servo alone lost the reference in {d} of {d} runs (mean {d:.2} s); " ++
            "at that moment -", .{ @tagName(motion), ended, starts, _f32(frames) / _f32(starts) / 60.0 });
        inline for (info.field_names, info.field_types, 0..) |name, field_type, i| {
            if (field_type == f32) {
                const mean_at_loss: f32 = sums[i] / _f32(@max(ended, 1));
                report.print(" {s}: crossed {d}x (mean {d:.2});", .{ name, crossed[i], mean_at_loss });
            }
        }
    }
    report.print("\n", .{});
}

test "robot_geno: ON.0b - which limit ends the TEACHER's dance runs?" {
    // The task's height limit at 0.2 or 0.4 m changed the teacher's dance little (1.24 -> 1.30 s; 3.43 s under the
    // old hips-35-cm rule) - so the teacher fails some other way than the servo. From D1's four dance starts, the
    // teacher until the reference is lost: which limits are crossed then, and the old rule's hips distance.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance);
    defer task.deinit();
    const clip: *const dance.Clip = &task.clip;
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    var planner: Planner = try .init(gpa, &run, &task.imported, d5_teacher);
    defer planner.deinit();
    for ([_]usize{ 360, 720, 1080, 1440 }) |from| {
        try run.start(clip, from);
        @memset(planner.applied, 0.0);
        planner.phase = 0;
        @memset(planner.nominal, 0.0);
        var f: usize = from + 1;
        var hips: f32 = 0.0;
        while (f <= from + 300) : (f += 1) {
            hips = try planner.step(clip, f);
            if (run.lost(clip, f)) {
                break;
            }
        }
        const e: robot_track.TrackingError = run.check.last;
        report.print("\n  ON.0b teacher from {d}: lost after {d:.2} s - pose {d:.2} m / {d:.2} rad, " ++
            "root {d:.2} m / {d:.2} rad, height {d:.2} m; the old rule's hips distance {d:.2} m", .{
            from,
            _f32(f - from - 1) / 60.0,
            e.pose_position,
            e.pose_rotation,
            e.root_position,
            e.root_rotation,
            e.height,
            hips,
        });
    }
    report.print("\n", .{});
}

test "robot_geno: T2 - where would a worst-body limit end the servo's and the teacher's runs?" {
    // How `task_termination.worst_body` was chosen (0.8 m). A worst-body limit only CHANGES
    // anything when it fires BEFORE the rest of the rule does - so for every run we note when the worst body first
    // crosses each candidate, and when the task's rule WITHOUT a worst-body limit loses the reference (pinned below,
    // so this measures the same thing it did when the value was chosen). A crossing earlier than that loss is a run
    // the candidate would have cut short, by the difference.
    //
    // Two trackers, because the answer means different things for each: the servo alone is a weak tracker (a
    // cut there may be a real limb going wrong a little sooner), the teacher is the best tracking we have (a cut
    // there is more likely a FALSE failure). And both clips: the get-up spends seconds on the floor, where a
    // limb's shape can differ a lot from the reference's while the character is doing fine - each cut is also
    // tagged with whether the REFERENCE was lying low at that moment (root under half a metre).
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const candidates = [_]f32{ 0.4, 0.5, 0.6, 0.7, 0.8, 1.0 };
    const low_root: f32 = 0.5; // metres: the reference's root below this is "lying low"
    const run_frames: usize = 300; // 5 s at 60 Hz
    for ([_]Motion{ .dance, .getup }) |motion| {
        const task: *GenoTask = try GenoTask.init(gpa, motion);
        defer task.deinit();
        const clip: *const dance.Clip = &task.clip;
        var run: ServoRun = undefined;
        try run.init(gpa, &task.imported, floor_friction);
        defer run.deinit();
        // The rule the candidates are measured against: the task's, with its worst-body limit switched OFF.
        run.check.termination.worst_body = 1.0e30;
        var planner: Planner = try .init(gpa, &run, &task.imported, d5_teacher);
        defer planner.deinit();
        for ([_]bool{ false, true }) |teacher| {
            const starts: usize = if (teacher) 4 else 12;
            var cut_runs: [candidates.len]usize = @splat(0);
            var cut_frames: [candidates.len]usize = @splat(0);
            var cut_while_low: [candidates.len]usize = @splat(0);
            var lost_runs: usize = 0;
            var tracked_frames: usize = 0;
            var peak_sum: f32 = 0.0;
            var peak_max: f32 = 0.0;
            for (0..starts) |k| {
                const from: usize = 20 + k * ((clip.frame_count - run_frames - 40) / starts);
                try run.start(clip, from);
                if (teacher) {
                    @memset(planner.applied, 0.0);
                    planner.phase = 0;
                    @memset(planner.nominal, 0.0);
                }
                var first_cross: [candidates.len]?usize = @splat(null);
                var crossed_low: [candidates.len]bool = @splat(false);
                var lost_at: ?usize = null;
                var peak: f32 = 0.0;
                var f: usize = from + 1;
                while (f <= from + run_frames) : (f += 1) {
                    if (teacher) {
                        _ = try planner.step(clip, f);
                    } else {
                        _ = try run.step(clip, f);
                    }
                    const lost: bool = run.lost(clip, f);
                    const worst: f32 = run.check.last.worst_body;
                    const reference_low: bool = run.check.ref_state.positions[run.check.root][2] < low_root;
                    for (candidates, 0..) |limit, i| {
                        if (first_cross[i] == null and worst > limit) {
                            first_cross[i] = f;
                            crossed_low[i] = reference_low;
                        }
                    }
                    if (lost) {
                        lost_at = f;
                        break;
                    }
                    peak = @max(peak, worst);
                }
                // The frame the current rule's run ends: where it lost the reference, or the budget's end.
                const end: usize = lost_at orelse (from + run_frames);
                if (lost_at != null) {
                    lost_runs += 1;
                }
                tracked_frames += end - from;
                peak_sum += peak;
                peak_max = @max(peak_max, peak);
                for (first_cross, crossed_low, 0..) |crossing, low, i| {
                    const at: usize = crossing orelse continue;
                    if (at < end) {
                        cut_runs[i] += 1;
                        cut_frames[i] += end - at;
                        if (low) {
                            cut_while_low[i] += 1;
                        }
                    }
                }
            }
            report.print("\n  T2 {s}, {s} ({d} starts): the current rule lost {d}, mean run {d:.2} s; " ++
                "worst body before any loss: mean peak {d:.2} m, max {d:.2} m\n   ", .{
                @tagName(motion),
                if (teacher) "teacher" else "servo alone",
                starts,
                lost_runs,
                _f32(tracked_frames) / _f32(starts) / 60.0,
                peak_sum / _f32(starts),
                peak_max,
            });
            for (candidates, cut_runs, cut_frames, cut_while_low) |limit, runs, frames, low| {
                const mean_cut_seconds: f32 = if (runs == 0) 0.0 else _f32(frames) / _f32(runs) / 60.0;
                report.print(" {d:.1} m: cuts {d} earlier ({d:.2} s, {d} lying low);", .{
                    limit,
                    runs,
                    mean_cut_seconds,
                    low,
                });
            }
        }
    }
    report.print("\n", .{});
}

test "robot_geno: T4 - how much should the teacher weigh the root's drift?" {
    // The teacher's drift. The task holds the root to the reference's again (1 m / 90 degrees), while the teacher's
    // cost weighs a metre of drift at 0.3 of a metre of shape - so its runs can end by DRIFTING. Measured at 0.3
    // (today), 1.0 and 2.0 on the two yardsticks every teacher change is judged by: D1's dance starts (360 / 720 /
    // 1080 / 1440, each until the task's rule loses the reference, capped at 5 s; the servo alone for scale) and the
    // get-up's floor lift (ON.2.1h's three floor starts and `d5_teacher`'s own gravity: the head's best height
    // against the reference's). The value that keeps the dance at ~3 s or more AND the lift goes into `d5_teacher`;
    // if none does, it is recorded and the night moves on - its learner is not the teacher.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const weights = [_]f32{ 0.3, 1.0, 2.0 };
    const names = [_][]const u8{ "drift weight 0.3", "drift weight 1.0", "drift weight 2.0" };

    // The dance.
    const task: *GenoTask = try GenoTask.init(gpa, .dance);
    defer task.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    var servo_frames: usize = 0;
    for (planner_starts) |from| {
        servo_frames += @min(try run.survive(&task.clip, from), planner_cap);
    }
    const starts: f32 = _f32(planner_starts.len);
    report.print("\n  T4 dance, servo alone: {d:.2} s on average", .{_f32(servo_frames) / starts / 60.0});
    // Each weight under today's rule - and today's weight once more with T2's and T3's limits switched OFF in the
    // teacher's check: its early warning pays the fall penalty within `danger` (0.6) of EVERY limit, which puts the
    // worst body's warning at 0.48 m, under the 0.69 m swings T2 measured the teacher making while succeeding.
    for ([_]f32{ 0.3, 1.0, 2.0, 0.3 }, 0..) |weight, row| {
        const without_t2_t3: bool = row == 3;
        run.check.termination = task_termination;
        if (without_t2_t3) {
            run.check.termination.worst_body = 1.0e30;
            run.check.termination.unexpected_contact = 1.0e30;
        }
        var teacher: Planner.Options = d5_teacher;
        teacher.across_weight = weight;
        var planner: Planner = try .init(gpa, &run, &task.imported, teacher);
        defer planner.deinit();
        var frames: usize = 0;
        report.print("\n  T4 dance, drift weight {d:.1}{s}:", .{
            weight,
            if (without_t2_t3) " WITHOUT T2/T3 limits" else "",
        });
        for (planner_starts) |from| {
            const held: usize = try planner.survive(&task.clip, from, planner_cap);
            frames += held;
            report.print(" {d:.2} s from {d};", .{ _f32(held) / 60.0, from });
        }
        report.print(" mean {d:.2} s", .{_f32(frames) / starts / 60.0});
    }

    // The lift: d5_teacher's own gravity (ON.2.1h's variant), one row per weight, and the same A/B.
    var variants: [weights.len + 1]LiftVariant = undefined;
    for (weights, names, 0..) |weight, name, i| {
        variants[i] = .{
            .name = name,
            .every_joint = false,
            .armature = standing_armature,
            .height_weight = 1.0,
            .up_weight = 0.3,
            .axis = true,
            .posture = true,
            .across_weight = weight,
        };
    }
    variants[weights.len] = variants[0];
    variants[weights.len].name = "drift weight 0.3, WITHOUT T2/T3 limits in the teacher's check";
    variants[weights.len].without_t2_t3_limits = true;
    try floorLift(gpa, "T4 lift", &variants);
}

test "robot_geno: F1 - the judge's servo baseline on the 10-second dance" {
    // The number every later foundation step is compared with - the servo alone on `dance_5_15`, from 20
    // starts every 0.5 s, judged by the judge's rule (its falls) with the task's own limits watched beside it.
    // Printed with -Dtest-report.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing but its own bookkeeping, so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const starts: []usize = try robot_track.evenStarts(gpa, &task.clip, 30);
    defer gpa.free(starts);
    const servo: robot_track.Judgement = try robot_track.judge(gpa, &task.imported.model, &task.clip, .{
        .action_scale = supertrack_action_scale,
        .task = tracking_task,
        .body_names = task.imported.names,
    }, starts, null);
    report.print("\n  F1 judge, servo alone on the 10-second dance ({d} starts every 0.5 s): falls every {d:.2} s;" ++
        " {d} of {d} reached the clip's end; {d} fell; loses the reference every {d:.2} s, {d} lost; mean reward" ++
        " {d:.3}\n", .{
        starts.len,
        servo.meanTimeToFailure(),
        servo.reached_end,
        servo.starts,
        servo.failures,
        servo.meanTimeToReferenceLoss(),
        servo.reference_losses,
        servo.meanReward(),
    });
    try expect(servo.failures + servo.reached_end == servo.starts);
}

test "robot_geno: the servo on robot.zig's floor contacts against the physics engine's - the 10-second dance" {
    // The servo alone on `dance_5_15` from the judge's starts (F1's: every 0.5 s), once with each contact source
    // (`ServoRun.ContactSource`) - how long it survives on each, by the task's failure rule - and, for the physics
    // engine, what share of its contacts are between Geno's own bodies, which robot.zig's floor contacts leave out.
    // The two sources combine a pair's friction differently - MuJoCo's rule, robot.zig's, the larger of the two; the
    // physics engine's their geometric mean - so robot.zig's floor runs twice: at the floor's own friction, and at
    // the friction the physics engine's contacts have (Geno's geoms 1, the floor 2: sqrt 2), to tell the contacts'
    // geometry from their grip.
    // A MEASUREMENT: it asserts nothing but its bookkeeping, so it runs when its table is asked for (`-Dtest-report`).
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const starts: []usize = try robot_track.evenStarts(gpa, &task.clip, 30);
    defer gpa.free(starts);
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    const frame_rate: f32 = 1.0 / task.clip.frame_time;
    const Variant = struct { source: ServoRun.ContactSource, floor_friction: f32 };
    const geno_geom_friction: f32 = task.imported.model.geom_friction[0];
    const physics_engine_friction: f32 = @sqrt(geno_geom_friction * floor_friction);
    const variants = [_]Variant{
        .{ .source = .physics_engine, .floor_friction = floor_friction },
        .{ .source = .robot_floor, .floor_friction = floor_friction },
        .{ .source = .robot_floor, .floor_friction = physics_engine_friction },
    };
    for (variants) |variant| {
        const source: ServoRun.ContactSource = variant.source;
        run.contacts = source;
        // The physics engine's floor was built with the floor's friction; robot.zig's reads it every step.
        run.friction = variant.floor_friction;
        var frames_survived: usize = 0;
        var reached_end: usize = 0;
        var contacts_seen: usize = 0;
        var self_contacts_seen: usize = 0;
        for (starts) |from| {
            try run.start(&task.clip, from);
            var frame: usize = from + 1;
            const survived: usize = survived: while (frame < task.clip.frame_count) : (frame += 1) {
                _ = try run.step(&task.clip, frame);
                for (run.data.contacts[0..run.data.contact_count]) |contact| {
                    const between_own_bodies: bool = contact.body_a != rbt.world_body and
                        contact.body_b != rbt.world_body;
                    contacts_seen += 1;
                    self_contacts_seen += @intFromBool(between_own_bodies);
                }
                if (run.lost(&task.clip, frame)) {
                    break :survived frame - from;
                }
            } else {
                reached_end += 1;
                break :survived task.clip.frame_count - from - 1;
            };
            frames_survived += survived;
        }
        const mean_seconds: f32 = _f32(frames_survived) /
            _f32(starts.len) / frame_rate;
        const self_share: f32 = if (contacts_seen == 0) 0 else _f32(self_contacts_seen) /
            _f32(contacts_seen);
        report.print("\n  servo on the 10-second dance, contacts from {s}, floor friction {d:.2}: mean time to " ++
            "failure {d:.2} s; {d} of {d} reached the clip's end; {d:.1}% of its contacts between Geno's own " ++
            "bodies\n", .{
            @tagName(source),
            variant.floor_friction,
            mean_seconds,
            reached_end,
            starts.len,
            100.0 * self_share,
        });
        try expect(reached_end <= starts.len);
    }
}

test "robot_geno: F3b - the paper's failure rule against ours, servo and teacher" {
    // The head rule. SuperTrack ends an episode when the HEAD is more than 25 cm off the reference head's height (after
    // a minimum length - our grace, a training aid, zero in the judge). Ours has five limits. The paper's rule here
    // keeps the root limits (1 m / 90 degrees - the root-motion requirement; the paper's drift variant has the
    // same) and turns every other limit OFF, including our pose defaults. The servo alone through F1's judge on the
    // 10-second dance and on the get-up; the teacher on the dance, its early warning built from the rule judging it.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const paper_rule: robot_track.Termination = .{
        .pose_position = 1.0e30,
        .pose_rotation = 1.0e30,
        .root_position = 1.0,
        .root_rotation = 1.57,
        .head_height = 0.25,
    };
    const rules = [_]robot_track.Termination{ task_termination, paper_rule };
    const rule_names = [_][]const u8{ "ours ", "paper" };

    // The servo alone, both clips.
    for ([_]Motion{ .dance_5_15, .getup }) |motion| {
        const task: *GenoTask = try GenoTask.init(gpa, motion);
        defer task.deinit();
        const starts: []usize = try robot_track.evenStarts(gpa, &task.clip, 30);
        defer gpa.free(starts);
        for (rules, rule_names) |rule, name| {
            var judged: robot_track.Task = tracking_task;
            judged.termination = rule;
            const servo: robot_track.Judgement = try robot_track.judge(gpa, &task.imported.model, &task.clip, .{
                .action_scale = supertrack_action_scale,
                .task = judged,
                .body_names = task.imported.names,
            }, starts, null);
            // The rule compared is the task's own limits, which the judge watches beside its falls.
            report.print("\n  F3b {s}, servo alone, {s} rule: loses the reference every {d:.2} s, {d}/{d} lost," ++
                " reward {d:.3}", .{
                @tagName(motion),
                name,
                servo.meanTimeToReferenceLoss(),
                servo.reference_losses,
                servo.starts,
                servo.meanReward(),
            });
        }
    }

    // The teacher on the dance.
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    const starts: []usize = try robot_track.evenStarts(gpa, &task.clip, 60);
    defer gpa.free(starts);
    for (rules, rule_names, 0..) |rule, name, r| {
        run.check.termination = rule;
        var teacher: Planner.Options = d5_teacher;
        // Ours: the teacher's own warning (T4b). The paper's rule is all gradual limits: its margin is the point.
        teacher.warning = if (r == 0) teacher_warning else rule;
        var planner: Planner = try .init(gpa, &run, &task.imported, teacher);
        defer planner.deinit();
        var frames: usize = 0;
        var held_to_cap: usize = 0;
        for (starts) |from| {
            const held: usize = try planner.survive(&task.clip, from, planner_cap);
            frames += held;
            if (held >= planner_cap or from + held + 2 >= task.clip.frame_count) {
                held_to_cap += 1;
            }
        }
        report.print("\n  F3b dance_5_15, teacher, {s} rule: {d:.2} s on average over {d} starts, " ++
            "{d} held to the cap or the clip's end", .{
            name,
            _f32(frames) / _f32(starts.len) / 60.0,
            starts.len,
            held_to_cap,
        });
    }
    report.print("\n", .{});
}

test "robot_geno: F3 - the servo alone, with and without velocity feedforward" {
    // Velocity feedforward: does the servo last clearly longer when it damps toward the reference's velocity instead
    // of toward zero? An earlier measure said no on survival (1.74 vs 1.73 s, the old rule) though each step's lag
    // fell 14.3 -> 4.8 mm at the fastest frame - "the limit is balance". Asked again with the judge and the task's rule
    // as they are now: mean time to failure, the share reaching the end, and the gated reward, which lag costs
    // directly.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const starts: []usize = try robot_track.evenStarts(gpa, &task.clip, 30);
    defer gpa.free(starts);
    for ([_]bool{ false, true }) |feedforward| {
        var judged_task: robot_track.Task = tracking_task;
        judged_task.gains.velocity_feedforward = feedforward;
        const servo: robot_track.Judgement = try robot_track.judge(gpa, &task.imported.model, &task.clip, .{
            .action_scale = supertrack_action_scale,
            .task = judged_task,
            .body_names = task.imported.names,
        }, starts, null);
        report.print("\n  F3 servo alone, {s}: falls every {d:.2} s, {d}/{d} to the end; loses the reference every" ++
            " {d:.2} s; reward {d:.3}", .{
            if (feedforward) "velocity feedforward" else "zero-velocity damping",
            servo.meanTimeToFailure(),
            servo.reached_end,
            servo.starts,
            servo.meanTimeToReferenceLoss(),
            servo.meanReward(),
        });
    }
    report.print("\n", .{});
}

test "robot_geno: T3 revisit - what would end the teacher's rise from the floor?" {
    // T4b's suspicion: the teacher rises well from the floor only when free to cross an EVENT limit - so the task's
    // rule may end a slow-but-real get-up. Run the teacher that rises (event limits out of its warning) from the
    // three floor starts for 4 s, and JUDGE silently with the task's whole rule every frame without stopping: at
    // the first frame the rule would end the run - which limits are crossed, by how much, and for contact, which
    // bodies are down while the reference holds them up, and how high. The head's best height says whether the
    // rise itself happened.
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing (a crash aside), so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .getup);
    defer task.deinit();
    const clip: *const dance.Clip = &task.clip;
    const names: []const []const u8 = task.imported.names;
    const head: usize = for (names, 0..) |name, body| {
        if (eql(u8, name, "Head")) {
            break body;
        }
    } else return error.NoHead;
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    var teacher: Planner.Options = d5_teacher;
    teacher.warning = blk: {
        var free: robot_track.Termination = teacher_warning;
        free.worst_body = 1.0e30;
        free.unexpected_contact = 1.0e30;
        break :blk free;
    };
    var planner: Planner = try .init(gpa, &run, &task.imported, teacher);
    defer planner.deinit();
    const limits: robot_track.Termination = run.check.termination;
    const info = @typeInfo(robot_track.Termination).@"struct";
    const cap: usize = 240;
    for ([_]usize{ 509, 530, 554 }) |from| {
        try run.start(clip, from);
        @memset(planner.applied, 0.0);
        planner.phase = 0;
        @memset(planner.nominal, 0.0);
        var head_best: f32 = 0.0;
        var judged_lost_at: ?usize = null;
        var f: usize = from + 1;
        while (f <= from + cap) : (f += 1) {
            _ = try planner.step(clip, f);
            head_best = @max(head_best, run.data.body_positions[head][2]);
            if (judged_lost_at != null or !run.lost(clip, f)) {
                continue;
            }
            judged_lost_at = f;
            const e: robot_track.TrackingError = run.check.last;
            report.print("\n  T3 revisit from {d}: the task's rule would end it after {d:.2} s (frame {d}) -", .{
                from,
                _f32(f - from) / 60.0,
                f,
            });
            inline for (info.field_names, info.field_types) |name, field_type| {
                if (field_type == f32 and @field(e, name) > @field(limits, name)) {
                    report.print(" {s} {d:.2} > {d:.2};", .{ name, @field(e, name), @field(limits, name) });
                }
            }
            // For contact: the bodies down (and not exempt) that the reference holds above the limit.
            for (run.check.sim_state.lowest, run.check.ref_state.lowest, 0..) |sim_low, ref_low, b| {
                const touching: bool = sim_low < robot_track.contact_band;
                if (touching and ref_low < rbt.no_shape_height and ref_low > limits.unexpected_contact) {
                    report.print(" [{s} down, reference's {d:.2} m up]", .{ names[b], ref_low });
                }
            }
        }
        if (judged_lost_at == null) {
            report.print("\n  T3 revisit from {d}: the task's rule never ends it in {d:.1} s", .{
                from,
                _f32(cap) / 60.0,
            });
        }
        report.print(" - head up to {d:.2} m", .{head_best});
    }
    report.print("\n", .{});
}

test "robot_geno: T4b - the teacher's early warning without the event limits" {
    // The teacher's early warning, measured on the drift's two yardsticks with `d5_teacher` as it is (its warning is
    // `teacher_warning`: a margin on the gradual limits, none on the event limits - leaving the event limits out
    // altogether gave the lift back, 0.77 / 0.90 / 1.12 m, but the dance 1.13 s, the servo's):
    // the dance JUDGED BY THE TASK'S WHOLE RULE (D1's four starts, cap 5 s - T4 had 1.37 s with the event limits in
    // the warning), and the floor lift (ON.2.1h's three starts, 4 s - T4 had 0.62 / 0.63 / 0.66 m; Sep 26, before
    // T2/T3, 0.75 / 0.91 / 1.19 m).
    const options = @import("build_options");
    if (!(comptime @hasDecl(options, "slow_tests") and options.slow_tests)) {
        return error.SkipZigTest;
    }
    // A MEASUREMENT: it asserts nothing but its own setup, so it runs when its table is asked for -
    // `-Dslow-tests -Dtest-report` - and not on every slow run, which would print nothing. See
    // `report.requested`.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance);
    defer task.deinit();
    var run: ServoRun = undefined;
    try run.init(gpa, &task.imported, floor_friction);
    defer run.deinit();
    try expect(std.meta.eql(run.check.termination, task_termination)); // judged by the whole rule
    var planner: Planner = try .init(gpa, &run, &task.imported, d5_teacher);
    defer planner.deinit();
    var frames: usize = 0;
    report.print("\n  T4b dance, the whole rule judging:", .{});
    for (planner_starts) |from| {
        const held: usize = try planner.survive(&task.clip, from, planner_cap);
        frames += held;
        report.print(" {d:.2} s from {d};", .{ _f32(held) / 60.0, from });
    }
    report.print(" mean {d:.2} s", .{_f32(frames) / _f32(planner_starts.len) / 60.0});
    try floorLift(gpa, "T4b lift", &.{
        .{
            .name = "d5_teacher, warning without the event limits",
            .every_joint = false,
            .armature = standing_armature,
            .height_weight = 1.0,
            .up_weight = 0.3,
            .axis = true,
            .posture = true,
        },
    });
}

test "robot_geno: FailureCheck's error IS the fleet's - every field, velocities included" {
    // "One failure criterion through one function" is only true if FailureCheck measures exactly what the fleet
    // measures. A fleet character stepped a few frames; the error computed as the fleet computes it (its state,
    // its reference at the state's frame) and through FailureCheck must agree in EVERY field. Until Sep 26 the
    // check posed only the reference's positions, so its velocity terms read whatever the judge last held.
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        // The full task: this test compares the ERROR the check computes with the fleet's, which no part of the
        // task changes - and a parity test should run the configuration everything else runs.
        .task = tracking_task,
        .body_names = task.imported.names,
    });
    defer fleet.deinit();
    const idle: []f32 = try gpa.alloc(f32, robot_track.actionSize(m));
    defer gpa.free(idle);
    @memset(idle, 0.0);
    for (0..5) |_| {
        _ = fleet.step(idle);
    }
    var sim: robot_track.State = try .init(gpa, m.body_count);
    defer sim.deinit(gpa);
    var reference: robot_track.State = try .init(gpa, m.body_count);
    defer reference.deinit(gpa);
    var probe: rbt.Data = try .init(gpa, m);
    defer probe.deinit();
    // The fleet's step, by hand: its state, its contact exemption (the feet, resolved by name at init), its
    // reference, its error.
    robot_track.stateOf(m, &fleet.data[0], &sim);
    robot_track.exemptFromContact(&sim, fleet.contact_exempt);
    fleet.referenceStateInto(&task.clip, fleet.frame[0], &probe, &reference);
    const fleets: robot_track.TrackingError =
        robot_track.trackingErrorWithHead(sim, reference, fleet.root, fleet.head, fleet.root_up);
    var check: FailureCheck = try .init(gpa, m, task.imported.names);
    defer check.deinit(gpa);
    _ = check.lost(m, &fleet.data[0], &task.clip, fleet.frame[0]);
    const mine: robot_track.TrackingError = check.last;
    // EVERY field, by walking the struct - a list written out here went stale the day a field was added.
    var worst: f32 = 0.0;
    const info = @typeInfo(robot_track.TrackingError).@"struct";
    inline for (info.field_names) |name| {
        worst = @max(worst, @abs(@field(fleets, name) - @field(mine, name)));
    }
    report.print("\n  FailureCheck vs the fleet: every field of the error at most {e:.2} apart " ++
        "(velocity {d:.4} vs {d:.4})\n", .{
        worst,
        fleets.velocity,
        mine.velocity,
    });
    try expect(worst < 1.0e-5);
}

test "teacher_warning: a margin on the gradual limits, none on the event limits" {
    // The early warning's known answer, on the warning AS THE TEACHER APPLIES IT (scaled by its danger): every gradual
    // limit is the task's times the margin; the worst-body and contact limits land back on the task's own values.
    // Walking the struct, so a limit added to the task later is covered too.
    const applied: robot_track.Termination = teacher_warning.scaled(teacher_danger);
    const info = @typeInfo(robot_track.Termination).@"struct";
    inline for (info.field_names, info.field_types) |name, field_type| {
        if (field_type != f32) {
            continue;
        }
        const is_event_limit: bool = comptime eql(u8, name, "worst_body") or
            eql(u8, name, "unexpected_contact");
        const want: f32 = if (is_event_limit)
            @field(task_termination, name)
        else
            @field(task_termination, name) * teacher_danger;
        try expect(@abs(@field(applied, name) - want) <= 1.0e-6 * @max(1.0, @abs(want)));
    }
    try expect(std.meta.eql(d5_teacher.warning.?, teacher_warning));
    try expect(d5_teacher.danger == teacher_danger);
}

test "tracking_task: the gravity gate and the failure rule; servo_task differs in exactly those" {
    // The whole task's known answer. `tracking_task` is what trains and judges Geno, so it must be the gated
    // reward and the task's termination - the two things the drifted call sites had lost. `servo_task` is the
    // D-phase condition: the same servo, floor and rest, and the DEFAULT reward and limits, nothing else changed.
    // (Since T3 the failure rule includes WHICH bodies may touch the floor - Geno's feet - which only the contact
    // limit reads, so it belongs to the rule `servo_task` leaves out. The head and the contact term's feet are named
    // with it: robot facts that only the head term and the imagined reward read.)
    try expect(std.meta.eql(tracking_task.weights, task_weights));
    try expect(std.meta.eql(tracking_task.termination, task_termination));
    try expect(std.meta.eql(tracking_task.gains, servo_gains));
    try expect(tracking_task.floor_friction == floor_friction and tracking_task.rest_on_floor);

    const defaults: robot_track.Task = .{};
    try expect(std.meta.eql(servo_task.weights, defaults.weights));
    try expect(std.meta.eql(servo_task.termination, defaults.termination));
    var servo_task_with_the_gates: robot_track.Task = servo_task;
    servo_task_with_the_gates.weights = task_weights;
    servo_task_with_the_gates.termination = task_termination;
    servo_task_with_the_gates.contact_exempt = tracking_task.contact_exempt;
    servo_task_with_the_gates.head_body = tracking_task.head_body;
    servo_task_with_the_gates.contact_feet = tracking_task.contact_feet;
    try expect(std.meta.eql(servo_task_with_the_gates, tracking_task));
    try expect(tracking_task.contact_exempt.len == foot_bodies.len);
}

test "robot_geno: the copy turned around - the get-up read back is the flow's own take; a limp fall, a start" {
    // The get-up's capture copied onto the ragdoll (`copyClip`), every frame's positions read back into a take on the
    // flow's skeleton (`takeOfRagdollPoses`), beside the take the flow reads from the same file (`readTake`): every
    // joint's turn alike up to float rounding, the hips where the file has them; and prepared both ways, the flow's
    // frames alike within the capture's own stretch - what the flow is given of a simulated body is what it learned.
    // Then a limp fall from the take's first frame (`limpFall`): Geno on the floor, nearly still, and the window of
    // his fall a frame of the flow's (`flowPoseOfRagdoll`) whose head, decoded on the flow's skeleton, is where his
    // is. Geno is built as a trainer builds him: the standing armature on his ball joints, his physics options.
    const gpa: Allocator = testing_allocator;
    const model_text: []const u8 = assets.geno_xml.bytes();
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, model_text, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = standing_armature;
        }
    }
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, physicsOptions());
    defer imported.deinit();
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    // The get-up's text: copied onto Geno as the clips are, and read as the flow reads a take (`readTake`).
    const bytes: []const u8 = assets.fall_and_get_up_bvh.bytes();
    var capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, bytes, null);
    defer capture.deinit();
    var clip: dance.Clip = try copyClip(gpa, &imported, bind, capture);
    defer clip.deinit();
    var direct: character_flow.Take = try character_flow.readTake(gpa, bytes, .{});
    defer direct.deinit(gpa);
    var copier: Copier = try .init(gpa, &imported, bind, capture);
    defer copier.deinit(gpa);
    // The capture itself as the joints' rest: the joints no body carries keep its turns, which it never changes.
    var read_back: character_flow.Take =
        try takeOfRagdollPoses(gpa, copier, capture, direct.skeleton, clip.targets, clip.nq, capture.frame_time);
    defer read_back.deinit(gpa);
    try expectEqual(direct.frame_count, read_back.frame_count);
    const joint_count: usize = direct.skeleton.jointCount();
    var frame: usize = 0;
    while (frame < direct.frame_count) : (frame += 7) {
        for (0..joint_count) |joint| {
            const index: usize = direct.at(frame, joint);
            const alike: f32 = @abs(dot4(direct.local_rotations[index], read_back.local_rotations[index]));
            try expect(alike > 1 - 1.0e-5);
        }
        const root_index: usize = direct.at(frame, 0);
        const root_gap: Vec = direct.local_positions[root_index] - read_back.local_positions[root_index];
        try expect(@sqrt(dot3(root_gap, root_gap)) < 1.0e-4);
    }
    // Prepared both ways, the flow's frames alike: within the capture's stretch of its limbs, a few millimetres - the
    // contacts aside, a verdict on a toe's speed that the stretch can tip on a frame at its edge.
    var prepared_direct: character_flow.PreparedTake = try character_flow.prepareTake(gpa, direct, .{});
    defer prepared_direct.deinit(gpa);
    var prepared_back: character_flow.PreparedTake = try character_flow.prepareTake(gpa, read_back, .{});
    defer prepared_back.deinit(gpa);
    const layout: character_flow.PoseLayout = .ofSkeleton(prepared_direct.skeleton);
    const pose_width: usize = layout.width();
    const pose_direct: []f32 = try gpa.alloc(f32, pose_width);
    defer gpa.free(pose_direct);
    const pose_back: []f32 = try gpa.alloc(f32, pose_width);
    defer gpa.free(pose_back);
    const middle: usize = direct.frame_count / 2;
    character_flow.writePoseVector(prepared_direct, middle, pose_direct);
    character_flow.writePoseVector(prepared_back, middle, pose_back);
    const contacts_first: usize = layout.rangeOf(.contacts).first;
    var largest_gap: f32 = 0;
    for (pose_direct[0..contacts_first], pose_back[0..contacts_first]) |number_direct, number_back| {
        largest_gap = @max(largest_gap, @abs(number_direct - number_back));
    }
    try expect(largest_gap < 0.05);
    // A present pose: the last three seconds up to the middle frame, as a simulated body's recent past - read back
    // into the flow's normalised frame (`flowPoseOfRagdoll`), against the same stretch of the file's take prepared on
    // its own and its last frame normalised alike. Both stretches end at the filters' one-sided edge.
    const preparation: character_flow.Preparation = .{};
    const window_frames: usize = 90;
    const window_first: usize = middle + 1 - window_frames;
    const window_joints: usize = window_frames * joint_count;
    const direct_window: character_flow.Take = .{
        .skeleton = direct.skeleton,
        .frame_count = window_frames,
        .frame_seconds = direct.frame_seconds,
        .local_positions = direct.local_positions[window_first * joint_count ..][0..window_joints],
        .local_rotations = direct.local_rotations[window_first * joint_count ..][0..window_joints],
    };
    var prepared_window: character_flow.PreparedTake = try character_flow.prepareTake(gpa, direct_window, preparation);
    defer prepared_window.deinit(gpa);
    const whole_count: usize = direct.frame_count;
    const ranges = [1]character_flow.TakeRange{.{ .prepared = &prepared_direct, .first = 0, .count = whole_count }};
    var statistics: character_flow.PoseStatistics = try .ofRanges(gpa, &ranges);
    defer statistics.deinit(gpa);
    character_flow.writePoseVector(prepared_window, window_frames - 1, pose_direct);
    const window_qpos: []const f32 = clip.targets[window_first * clip.nq ..][0 .. window_frames * clip.nq];
    const normalised_back: []f32 = try gpa.alloc(f32, pose_width);
    defer gpa.free(normalised_back);
    try flowPoseOfRagdoll(
        gpa,
        copier,
        capture,
        direct.skeleton,
        window_qpos,
        clip.nq,
        capture.frame_time,
        preparation,
        statistics,
        normalised_back,
    );
    statistics.denormalise(normalised_back, pose_back);
    var largest_window_gap: f32 = 0;
    for (pose_direct[0..contacts_first], pose_back[0..contacts_first]) |number_direct, number_back| {
        try expect(isFinite(number_back));
        largest_window_gap = @max(largest_window_gap, @abs(number_direct - number_back));
    }
    try expect(largest_window_gap < 0.05);
    // A limp fall from the take's first frame, shoved: on the floor at its end - the head under half a metre - and
    // nearly still; its window, read into the flow's frame, finite.
    const model: *const rbt.Model = &imported.model;
    var data: rbt.Data = try .init(gpa, model);
    defer data.deinit();
    const fall: LimpFall = .{};
    const fall_window: []f32 = try gpa.alloc(f32, fall.window_frames * model.coordinate_count);
    defer gpa.free(fall_window);
    var generator: Random.DefaultPrng = .init(11);
    try limpFall(model, &data, &clip, 1, fall, generator.random(), capture.frame_time, fall_window);
    rbt.forward(model, &data);
    const head_body: u32 = imported.bodyIndex("Head") orelse return error.NoHeadBody;
    const head_height: f32 = data.body_positions[head_body][2];
    const root_velocity: Vec = vec(data.joint_velocities[0], data.joint_velocities[1], data.joint_velocities[2]);
    const root_speed: f32 = @sqrt(dot3(root_velocity, root_velocity));
    report.print("  a limp fall: the head at {d:.3} m after {d:.0} s, the root at {d:.3} m/s\n", .{
        head_height,
        fall.seconds,
        root_speed,
    });
    try expect(head_height < 0.5);
    try expect(root_speed < 0.5);
    for (fall_window) |number| {
        try expect(isFinite(number));
    }
    try flowPoseOfRagdoll(
        gpa,
        copier,
        capture,
        direct.skeleton,
        fall_window,
        model.coordinate_count,
        capture.frame_time,
        preparation,
        statistics,
        normalised_back,
    );
    for (normalised_back) |number| {
        try expect(isFinite(number));
    }
    // The fall's frame decoded as a rollout's first frame is (`character_flow.startPoseFrame`), the bones placed by
    // forward kinematics on the flow's skeleton: its head where his is - the copy turned around keeps a lying body
    // lying, whatever the flow's code then makes of it.
    const prepared_skeleton: character_flow.Skeleton = prepared_direct.skeleton;
    const bone_count: usize = prepared_skeleton.jointCount();
    var start_frame: character_flow.PoseFrame = try .init(gpa, bone_count);
    defer start_frame.deinit(gpa);
    character_flow.startPoseFrame(statistics, normalised_back, pose_back, &start_frame);
    const global_positions: []Vec = try gpa.alloc(Vec, bone_count);
    defer gpa.free(global_positions);
    const global_rotations: []Quat = try gpa.alloc(Quat, bone_count);
    defer gpa.free(global_rotations);
    const parents: []const i32 = prepared_skeleton.parents;
    const local_positions: []const Vec = start_frame.local_positions;
    const local_rotations: []const Quat = start_frame.local_rotations;
    character_flow.forwardKinematics(parents, local_positions, local_rotations, global_positions, global_rotations);
    const head_joint: usize = prepared_skeleton.jointNamed("Head") orelse return error.NoHeadJoint;
    const read_head_height: f32 = global_positions[head_joint][1];
    report.print("  the fall read back as the flow's frame: the head at {d:.3} m, Geno's at {d:.3} m\n", .{
        read_head_height,
        head_height,
    });
    try expect(@abs(read_head_height - head_height) < 0.1);
}

/// A CHARACTER's DECISION, PAIRED (N1d's check of `robot_track.Fleet.decisionBackward`): character 0 put back where the
/// decision began - its state and Newton's warm start, its physics-rate filter's state, its reference's clock - then
/// moved to the start asked, the decision taken (`decideRecorded`), and what it ends with paired with its cotangents:
/// the positions along their tangents from the unperturbed decision's end, the velocities, the action given, the
/// filter's state after - and what his joints spent on the way, at its price. A decision whose steps' solves kept other
/// rows active than the unperturbed one's is refused: it straddles a jump no derivative describes.
const DecisionProbe = struct {
    fleet: *robot_track.Fleet,
    start: *const rbt.State,
    start_clock: rbt.ReferenceClock,
    shares: robot_track.DecisionShares,
    record: *robot_track.DecisionRecord,
    unperturbed: *const robot_track.DecisionRecord,
    reference_end: []const f32,
    end: robot_track.DecisionEndCotangents,
    tangent: []f32,

    /// Character 0 put back where the decision began - its state and Newton's warm start, its reference's clock - then
    /// moved to the start asked: `positions`, `velocities`, the filter's state `applied_before`.
    fn putBack(
        probe: *const DecisionProbe,
        positions: []const f32,
        velocities: []const f32,
        applied_before: []const f32,
    ) void {
        const fleet: *robot_track.Fleet = probe.fleet;
        const d: *rbt.Data = &fleet.data[0];
        const width: usize = fleet.action_width;
        probe.start.restore(d);
        @memcpy(d.joint_positions, positions);
        @memcpy(d.joint_velocities, velocities);
        d.stage = .stale;
        @memcpy(fleet.applied_actions[0..width], applied_before);
        fleet.placePlayhead(0, probe.start_clock.head);
        fleet.placements[0] = probe.start_clock.placement;
        fleet.blends[0] = probe.start_clock.blend;
    }

    /// The decision from the start (`positions`, `velocities`, the filter's state `applied_before`), choosing
    /// `chosen` after `given_before`, paired with the cotangents at its end.
    fn paired(
        probe: *const DecisionProbe,
        positions: []const f32,
        velocities: []const f32,
        chosen: []const f32,
        given_before: []const f32,
        applied_before: []const f32,
    ) !f32 {
        const fleet: *robot_track.Fleet = probe.fleet;
        const m: *const rbt.Model = fleet.m;
        const d: *rbt.Data = &fleet.data[0];
        const width: usize = fleet.action_width;
        probe.putBack(positions, velocities, applied_before);
        fleet.body_efforts[0] = .{};
        try fleet.decideRecorded(0, chosen, given_before, probe.shares, probe.record);
        for (probe.record.steps, probe.unperturbed.steps) |step_record, unperturbed_step| {
            const rows: u32 = unperturbed_step.row_count;
            try expectEqual(rows, step_record.row_count);
            try expect(eql(bool, unperturbed_step.active_rows[0..rows], step_record.active_rows[0..rows]));
        }
        rbt.differentiatePos(m, probe.tangent, probe.reference_end, d.joint_positions, 1.0);
        var total: f32 = 0;
        for (probe.end.positions, probe.tangent) |weight, moved| {
            total += weight * moved;
        }
        for (probe.end.velocities, d.joint_velocities) |weight, velocity| {
            total += weight * velocity;
        }
        for (probe.end.given, probe.record.given) |weight, given| {
            total += weight * given;
        }
        for (probe.end.applied, fleet.applied_actions[0..width]) |weight, applied| {
            total += weight * applied;
        }
        const spent: rbt.BodyEffort = fleet.body_efforts[0];
        const price: rbt.BodyEffort = probe.end.effort;
        total += price.work * spent.work + price.torque_squares * spent.torque_squares +
            price.acceleration_squares * spent.acceleration_squares + price.pull_squares * spent.pull_squares;
        return total;
    }
};

/// WHERE AND HOW N1D's DECISION IS TAKEN (`expectDecisionBackward`).
const DecidedOn = struct {
    /// The columns he stands on; null, the floor.
    ground: ?robot_ground.Field = null,
    /// What his leader's helping hand gives him all along, a share of his weight along the world's axes.
    pushed: Vec = splat(0),
    /// The force that takes him along, and how far he stands from his leader as it does.
    help: robot_track.Help = .{},
    away: Vec = splat(0),
    /// What a unit of each of his effort's sums is worth. Where one is worth something, nothing else is: not what the
    /// decision ends with, whose derivatives would hide the effort's.
    effort: rbt.BodyEffort = .{},
    /// By how many octaves a stiffness of 1 raises the frequency of a limb's springs.
    stiffness_octaves: f32 = (robot_track.Gains{}).stiffness_octaves,
    /// How far the slope and the differences may lie apart, as a share of an input's largest. The solve's f32 rounding
    /// is the floor: the filter's state before, its derivatives the smallest at 0.2, agrees within 0.26 % of its
    /// largest where every other input agrees within 0.15 % (measured at this seed).
    within: f32 = 5.0e-3,
};

/// N1D's DECISION WALKED BACKWARDS AND HELD AGAINST DIFFERENCES.
fn expectDecisionBackward(on: DecidedOn) !void {
    const gpa: Allocator = testing_allocator;
    const ground: ?robot_ground.Field = on.ground;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    task.clip.helps = try task.clip.gpa.alloc(Vec, task.clip.frame_count);
    @memset(task.clip.helps, on.pushed);
    const m: *rbt.Model = &task.imported.model;
    m.opt.constraint_inertia = .reference_pose;
    m.opt.solver.max_iterations = 100;
    m.opt.solver.line_search_iterations = 50;
    m.opt.solver.tolerance = 1.0e-10;
    var task_options: robot_track.Task = .{};
    task_options.gains.max_acceleration = 1.0e6;
    task_options.gains.stiffness_octaves = on.stiffness_octaves;
    task_options.ground = ground;
    task_options.help = on.help;
    task_options.help.leaders_share = 1;
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        .decide_every = 2,
        .limb_stiffness = true,
        .action_filter = 0.8,
        .stiffness_filter = 0.6,
        .task = task_options,
    });
    defer fleet.deinit();
    if (ground != null) {
        fleet.ground_places[0].steepness = 1;
    }
    fleet.startAt(0, 0, 120);
    const d: *rbt.Data = &fleet.data[0];
    if (ground != null) {
        // Rested on the higher columns he would touch no other: let down until the lower ones carry him too.
        _ = rbt.liftFreeRoot(m, d, -0.006);
    }
    if (length3(on.away) > 0) {
        inline for (0..3) |axis| {
            d.joint_positions[axis] += on.away[axis];
        }
        d.stage = .stale;
    }
    const width: usize = fleet.action_width;
    const joint_numbers: usize = rbt.actionSize(m);
    const dof_count: usize = m.dof_count;
    const coordinate_count: usize = m.coordinate_count;
    // Two balls' boxes, tight in their first lane round where the body stands.
    var boxed: [2]u32 = undefined;
    var boxes_made: usize = 0;
    for (0..m.joint_count) |joint| {
        if (boxes_made == boxed.len) {
            break;
        }
        if (m.joint_type[joint] != .ball) {
            continue;
        }
        const center: Quat = rbt.readJointCoordinates(m, joint, d.joint_positions).ballOrientation();
        fleet.rotation_boxes[joint] = .{ .center = center, .low = vec(-0.02, -1.0, -1.0), .high = vec(0.02, 1.0, 1.0) };
        boxed[boxes_made] = @intCast(joint);
        boxes_made += 1;
    }
    var prng: Random.DefaultPrng = .init(83);
    const random: Random = prng.random();
    const ActionDraw = struct {
        /// An action at random: the joints' offsets at `offset_spread`, the limbs' stiffnesses at `stiffness_spread`.
        fn fill(
            action: []f32,
            joints: usize,
            rng: Random,
            offset_spread: f32,
            stiffness_spread: f32,
        ) void {
            for (action, 0..) |*number, index| {
                const spread: f32 = if (index < joints) offset_spread else stiffness_spread;
                number.* = spread * rng.floatNorm(f32);
            }
        }
    };
    const vectors_needed: usize = 20;
    var vectors: [vectors_needed][]f32 = undefined;
    var made: usize = 0;
    defer {
        for (vectors[0..made]) |vector| {
            gpa.free(vector);
        }
    }
    const lengths = [vectors_needed]usize{
        width,            width,            width,     width,     width,
        width,            width,            width,     width,     coordinate_count,
        coordinate_count, coordinate_count, dof_count, dof_count, dof_count,
        dof_count,        dof_count,        dof_count, dof_count, dof_count,
    };
    for (&vectors, lengths) |*vector, length| {
        vector.* = try gpa.alloc(f32, length);
        made += 1;
    }
    const chosen: []f32 = vectors[0];
    const given_before: []f32 = vectors[1];
    const applied_before: []f32 = vectors[2];
    const end_given_bar: []f32 = vectors[3];
    const end_applied_bar: []f32 = vectors[4];
    const chosen_bar: []f32 = vectors[5];
    const given_before_bar: []f32 = vectors[6];
    const applied_before_bar: []f32 = vectors[7];
    const moved_action: []f32 = vectors[8];
    const start_positions: []f32 = vectors[9];
    const reference_end: []f32 = vectors[10];
    const moved_positions: []f32 = vectors[11];
    const start_velocities: []f32 = vectors[12];
    const end_position_bar: []f32 = vectors[13];
    const end_velocity_bar: []f32 = vectors[14];
    const position_bar: []f32 = vectors[15];
    const velocity_bar: []f32 = vectors[16];
    const tangent: []f32 = vectors[17];
    const direction: []f32 = vectors[18];
    const moved_velocities: []f32 = vectors[19];
    ActionDraw.fill(chosen, joint_numbers, random, 0.5, 0.3);
    ActionDraw.fill(given_before, joint_numbers, random, 0.3, 0.3);
    ActionDraw.fill(applied_before, joint_numbers, random, 0.3, 0.3);
    ActionDraw.fill(end_given_bar, joint_numbers, random, 1.0, 1.0);
    ActionDraw.fill(end_applied_bar, joint_numbers, random, 1.0, 1.0);
    for (end_position_bar, end_velocity_bar) |*position_weight, *velocity_weight| {
        position_weight.* = random.floatNorm(f32);
        velocity_weight.* = random.floatNorm(f32);
    }
    const counts_effort: bool = on.effort.work != 0 or on.effort.torque_squares != 0 or
        on.effort.acceleration_squares != 0 or on.effort.pull_squares != 0;
    if (counts_effort) {
        for ([_][]f32{ end_position_bar, end_velocity_bar, end_given_bar, end_applied_bar }) |end_bar| {
            @memset(end_bar, 0);
        }
    }
    // The start, kept: the state with Newton's warm start, the filter's state, the reference's clock.
    @memcpy(fleet.applied_actions[0..width], applied_before);
    var start: rbt.State = try .init(gpa, m);
    defer start.deinit();
    start.save(d);
    @memcpy(start_positions, d.joint_positions);
    @memcpy(start_velocities, d.joint_velocities);
    const start_clock: rbt.ReferenceClock = fleet.clockOf(0);
    const shares: robot_track.DecisionShares = .{ .offsets = 0.25, .stiffnesses = 0.5 };
    // The unperturbed decision, recorded; where it ends.
    var unperturbed: robot_track.DecisionRecord = try .init(gpa, m, width, 2);
    defer unperturbed.deinit(gpa);
    var record: robot_track.DecisionRecord = try .init(gpa, m, width, 2);
    defer record.deinit(gpa);
    try fleet.decideRecorded(0, chosen, given_before, shares, &unperturbed);
    @memcpy(reference_end, d.joint_positions);
    const end_velocities: []f32 = try gpa.dupe(f32, d.joint_velocities);
    defer gpa.free(end_velocities);
    // The boxes hold: each boxed ball's first lane past its 0.02 rad at the decision's first step.
    var held_balls: usize = 0;
    for (boxed[0..boxes_made]) |joint| {
        const unheld: []f32 = moved_positions;
        const first_step: robot_track.DecisionRecord.StepRecord = unperturbed.steps[0];
        const first_offsets: []const f32 = first_step.applied[0..joint_numbers];
        rbt.applyAction(m, first_step.reference_pose, first_offsets, fleet.options.action_scale, tangent, unheld);
        const rotation: Quat = rbt.readJointCoordinates(m, joint, unheld).ballOrientation();
        const box: rbt.RotationBox = fleet.rotation_boxes[joint].?;
        const lanes: Vec = rbt.rotationVectorOf(qmul(conjugate(box.center), rotation));
        held_balls += @intFromBool(@abs(lanes[0]) > 0.02);
    }
    try expect(held_balls >= 1);
    // The record replays its decision to the bit.
    var lowest_contact: f32 = inf(f32);
    var highest_contact: f32 = -inf(f32);
    var at_edges: usize = 0;
    for (unperturbed.steps, 0..) |step_record, physics_step| {
        try fleet.stepStartRemade(0, unperturbed.frame_time, step_record, 0);
        for (d.contacts[0..d.contact_count]) |contact| {
            lowest_contact = @min(lowest_contact, contact.position[2]);
            highest_contact = @max(highest_contact, contact.position[2]);
            at_edges += @intFromBool(contact.slide != null);
        }
        rbt.step(m, d);
        const is_last: bool = physics_step + 1 == unperturbed.steps.len;
        const next_step: usize = @min(physics_step + 1, unperturbed.steps.len - 1);
        const next_positions: []const f32 = if (is_last) reference_end else unperturbed.steps[next_step].positions;
        const next_velocities: []const f32 = if (is_last) end_velocities else unperturbed.steps[next_step].velocities;
        try expectEqualSlices(f32, next_positions, d.joint_positions);
        try expectEqualSlices(f32, next_velocities, d.joint_velocities);
    }
    if (ground != null) {
        report.print("\n  N1d on uneven ground: contacts from {d:.4} m to {d:.4} m, {d} at an edge", .{
            lowest_contact,
            highest_contact,
            at_edges,
        });
        try expect(highest_contact - lowest_contact > 0.002);
        try expect(at_edges > 0);
    }
    // The backward.
    var scratch: robot_track.DecisionAdjointScratch = try .init(gpa, m, width);
    defer scratch.deinit(gpa);
    const at_end: robot_track.DecisionEndCotangents = .{
        .positions = end_position_bar,
        .velocities = end_velocity_bar,
        .given = end_given_bar,
        .applied = end_applied_bar,
        .effort = on.effort,
    };
    try fleet.decisionBackward(0, &unperturbed, shares, at_end, &scratch, .{
        .positions = position_bar,
        .velocities = velocity_bar,
        .chosen = chosen_bar,
        .given_before = given_before_bar,
        .applied_before = applied_before_bar,
    });
    const probe: DecisionProbe = .{
        .fleet = fleet,
        .start = &start,
        .start_clock = start_clock,
        .shares = shares,
        .record = &record,
        .unperturbed = &unperturbed,
        .reference_end = reference_end,
        .end = at_end,
        .tangent = tangent,
    };
    // Central differences along random directions, input by input, each extrapolated from steps of h and 3h - the
    // contacts curve the decision in the positions, and Newton's f32 rounding (some 2.5e-4 m/s^2 of a*, N1c) is a
    // large share of a small derivative's difference at a small step: the velocities' and the actions' derivatives are
    // a hundred times the positions' smaller, so their steps are a hundred times larger.
    const Input = enum { positions, velocities, chosen, given_before, applied_before };
    const directions_each: usize = 3;
    const position_step: f32 = 1.0e-4;
    const other_step: f32 = 1.0e-2;
    var all_agree: bool = true;
    for ([_]Input{ .positions, .velocities, .chosen, .given_before, .applied_before }) |input| {
        const input_length: usize = switch (input) {
            .positions, .velocities => dof_count,
            .chosen, .given_before, .applied_before => width,
        };
        const exact_bar: []const f32 = switch (input) {
            .positions => position_bar,
            .velocities => velocity_bar,
            .chosen => chosen_bar,
            .given_before => given_before_bar,
            .applied_before => applied_before_bar,
        };
        var exacts: [directions_each]f32 = undefined;
        var differences: [directions_each]f32 = undefined;
        for (&exacts, &differences) |*exact, *difference| {
            const along: []f32 = direction[0..input_length];
            var length_squared: f32 = 0;
            for (along) |*component| {
                component.* = random.floatNorm(f32);
                length_squared += component.* * component.*;
            }
            exact.* = 0;
            for (along, exact_bar[0..input_length]) |*component, bar| {
                component.* /= @sqrt(length_squared);
                exact.* += component.* * bar;
            }
            const step_size: f32 = if (input == .positions) position_step else other_step;
            var central: [2]f32 = undefined;
            for (&central, [2]f32{ step_size, 3.0 * step_size }) |*one, size| {
                var sides: [2]f32 = undefined;
                for (&sides, [2]f32{ 1.0, -1.0 }) |*side, sign| {
                    @memcpy(moved_positions, start_positions);
                    @memcpy(moved_velocities, start_velocities);
                    var moved_chosen: []const f32 = chosen;
                    var moved_given_before: []const f32 = given_before;
                    var moved_applied_before: []const f32 = applied_before;
                    switch (input) {
                        .positions => rbt.integratePos(m, moved_positions, along, sign * size),
                        .velocities => for (moved_velocities, along) |*velocity, component| {
                            velocity.* += sign * size * component;
                        },
                        .chosen, .given_before, .applied_before => {
                            const base: []const f32 = switch (input) {
                                .chosen => chosen,
                                .given_before => given_before,
                                else => applied_before,
                            };
                            for (moved_action, base, along) |*number, at, component| {
                                number.* = at + sign * size * component;
                            }
                            switch (input) {
                                .chosen => moved_chosen = moved_action,
                                .given_before => moved_given_before = moved_action,
                                else => moved_applied_before = moved_action,
                            }
                        },
                    }
                    side.* = try probe.paired(
                        moved_positions,
                        moved_velocities,
                        moved_chosen,
                        moved_given_before,
                        moved_applied_before,
                    );
                }
                one.* = (sides[0] - sides[1]) / (2.0 * size);
            }
            difference.* = (9.0 * central[0] - central[1]) / 8.0;
        }
        var largest: f32 = 0;
        for (differences) |value| {
            largest = @max(largest, @abs(value));
        }
        report.print("\n  N1d {t}: exact {d:.5} {d:.5} {d:.5}, differences {d:.5} {d:.5} {d:.5}", .{
            input,
            exacts[0],
            exacts[1],
            exacts[2],
            differences[0],
            differences[1],
            differences[2],
        });
        all_agree = all_agree and largest > 1.0e-3;
        for (exacts, differences) |exact, difference| {
            all_agree = all_agree and @abs(difference - exact) <= on.within * largest;
        }
    }
    try expect(all_agree);
}

test "robot_geno: a decision backwards - the state, the choice and the actions before, by the fleet's decision (N1d)" {
    // Geno on the dance's floor, 2 s into its 5-15 s stretch, the decision as the nights' trainer makes it: the choice
    // blended into the action given before at 0.25 (the offsets) and 0.5 (the limbs' stiffnesses), two physics steps,
    // the physics-rate filter at 0.8 and 0.6, the limbs' stiffness on, the floor's contacts, the servo's bound out of
    // reach; the solve converged (a hundred rounds), so the implicit function theorem holds. Two balls' boxes drawn
    // tight round their start in one lane - 0.02 rad - and wide in the others, so their targets are held in that lane
    // and free in the rest. The backward's cotangents against central differences of `decideRecorded` itself along
    // random directions in each of the decision's inputs - the positions (along their tangents, extrapolated from h and
    // 3h as the floor's step test does), the velocities, the choice, the action given before and the filter's state
    // before - every step's active rows the same across each difference (`DecisionProbe`). And the record replays its
    // decision to the bit (`stepStartRemade`, then `rbt.step`).
    try expectDecisionBackward(.{});
}

test "robot_geno: what his body spends backwards - work, torque and trembling, on springs whose stiffness has a say" {
    // N1d once more, worth nothing but what it costs his body (`rbt.BodyEffort`), counted at each physics step - the
    // part of a chunk's l that asks him to go softly (`robot_dynaflow.AuxWeights.torque`, `power` and `acceleration`):
    // each of the three alone. His limbs' stiffnesses reach three octaves (`rbt.ServoLaw`).
    //
    // THE WORK HAS CORNERS, one where an axis passes from giving work to braking, and a difference that steps over one
    // reads a slope between the two sides'. With the work signed, so without them, every input agrees within 0.5 %
    // (tried Dec 27, 2026); with them the worst direction here is 1.8 % off. The torques' squares are a sum of a
    // hundred times what a step changes, so their differences keep fewer digits: 0.7 %.
    const Priced = struct { price: rbt.BodyEffort, within: f32 };
    const each_alone = [_]Priced{
        .{ .price = .{ .work = 0.1 }, .within = 3.0e-2 },
        .{ .price = .{ .torque_squares = 1.0e-5 }, .within = 1.0e-2 },
        .{ .price = .{ .acceleration_squares = 1.0e-5 }, .within = 1.0e-2 },
    };
    for (each_alone) |one| {
        try expectDecisionBackward(.{ .effort = one.price, .stiffness_octaves = 3, .within = one.within });
    }
}

test "robot_geno: a force that takes him along, backwards - its pull, its turn, its hold on his joints, its price" {
    // N1d once more, 9 cm from his leader and drawn after it as a game draws him (`robot_walker.Settings.help`): each
    // part of the force alone, then all of them, then all with the pull at its limit. And the price of the pull alone
    // (`robot_dynaflow.AuxWeights.pull`).
    //
    // WHERE HALF OF HIS JOINTS' AIM IS HIS LEADER's, what the filter's state before and his speeds do to the decision
    // is half as large, and the solve's rounding is what it was: at this seed they agree within 0.7 % of their largest,
    // where the choice, which goes through the same blend of poses, agrees within 0.2 %.
    const away: Vec = vec(-0.08, 0.04, 0);
    const pull: robot_track.Help = .{ .most_share = 4, .lifts_share = 0.2, .turning_frequency = 1.0e-3 };
    const turn: robot_track.Help = .{ .most_share = 4, .lifts_share = 0.2, .frequency = 1.0e-3 };
    const joints: robot_track.Help = .{ .joints_share = 0.5 };
    const all: robot_track.Help = .{ .most_share = 4, .lifts_share = 0.2, .joints_share = 0.5 };
    var at_the_limit: robot_track.Help = all;
    at_the_limit.most_share = 0.2;
    at_the_limit.lever = 100;
    // With a free play he is past it, 9 cm away for 5, and goes faster or slower than his leader than it lets him.
    var free: robot_track.Help = pull;
    free.rest_metres = 0.05;
    free.rest_speed = 0.1;
    for ([_]robot_track.Help{ pull, turn, joints, all, at_the_limit, free }) |help| {
        const within: f32 = if (help.joints_share > 0) 1.0e-2 else 5.0e-3;
        try expectDecisionBackward(.{ .help = help, .away = away, .within = within });
    }
    var bounded: robot_track.Help = all;
    bounded.pull_bound = 0.3;
    for ([_]robot_track.Help{ all, bounded }) |help| {
        try expectDecisionBackward(.{ .help = help, .away = away, .effort = .{ .pull_squares = 1 }, .within = 1.5e-2 });
    }
}

test "robot_geno: a force that helps him holds him by a share of his weight, and lets who keeps up alone" {
    const gpa: Allocator = testing_allocator;
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, assets.geno_xml.bytes(), null);
    defer document.deinit();
    var described: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer described.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &described, physicsOptions());
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var stance: codecs.bvh.Data = try codecs.bvh.parse(gpa, stance_bvh.bytes(), null);
    defer stance.deinit();
    var on_the_floor: dance.Clip = try heldClip(gpa, &imported, bind, stance, 10.0, 1.0 / 60.0);
    defer on_the_floor.deinit();
    var high_up: dance.Clip = try heldClip(gpa, &imported, bind, stance, 10.0, 1.0 / 60.0);
    defer high_up.deinit();
    for (0..high_up.frame_count) |frame| {
        high_up.targets[frame * high_up.nq + 2] += 40;
    }
    // The same, going on at a walk; long enough for four seconds from any frame an episode begins at.
    var going: dance.Clip = try heldClip(gpa, &imported, bind, stance, 20.0, 1.0 / 60.0);
    defer going.deinit();
    for (0..going.frame_count) |frame| {
        going.targets[frame * going.nq] += 1.5 * _f32(frame) / 60;
        going.targets[frame * going.nq + 2] += 40;
    }
    const nothing_chosen: []f32 = try gpa.alloc(f32, robot_track.actionSize(m));
    defer gpa.free(nothing_chosen);
    @memset(nothing_chosen, 0);
    const gravity: f32 = 9.81;
    const dt: f32 = m.opt.timestep;
    const half_a_second: usize = @round(0.5 / dt);
    // FORTY METRES UP, nothing but gravity and the force acts on him. Held in the air by half his weight at the most,
    // he falls at half the pace; not helped, or toward hips the force does not go to, as anything falls. How hard he
    // was helped is his decisions', of two steps each.
    const Falling = struct { help: robot_track.Help, share_of_gravity: f32 };
    for ([_]Falling{
        .{ .help = .{}, .share_of_gravity = 1 },
        .{ .help = .{ .most_share = 0.5 }, .share_of_gravity = 0.5 },
        .{ .help = .{ .most_share = 0.5, .none_under = 100, .all_over = 101 }, .share_of_gravity = 1 },
    }) |falling| {
        const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&high_up}, .{
            .envs = 1,
            .capacity = 16,
            .restarts_episodes = false,
            .decide_every = 2,
            .task = .{ .gains = servo_gains, .help = falling.help },
        });
        defer fleet.deinit();
        var speeds: [2]f32 = undefined;
        for (&speeds) |*speed| {
            for (0..half_a_second / 2) |_| {
                _ = fleet.step(nothing_chosen);
            }
            speed.* = fleet.data[0].joint_velocities[2];
        }
        const gained: f32 = speeds[0] - speeds[1];
        try expectApproxEqRel(falling.share_of_gravity * gravity * 0.5, gained, 0.01);
        try expectApproxEqAbs(1 - falling.share_of_gravity, fleet.helped_shares[0], 0.001);
    }
    // A FORCE THAT TAKES HALF OF A FLEET ALONG holds every second twenty of them, and the others fall as anything does.
    {
        const nothing_for_all: []f32 = try gpa.alloc(f32, 40 * robot_track.actionSize(m));
        defer gpa.free(nothing_for_all);
        @memset(nothing_for_all, 0);
        const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&high_up}, .{
            .envs = 40,
            .capacity = 640,
            .restarts_episodes = false,
            .decide_every = 2,
            .task = .{ .gains = servo_gains, .help = .{ .most_share = 0.5, .taken_share = 0.5 } },
        });
        defer fleet.deinit();
        const decisions: usize = 6;
        for (0..decisions) |_| {
            _ = fleet.step(nothing_for_all);
        }
        for (fleet.data, fleet.helped_shares, 0..) |*character, helped_share, env| {
            const is_taken_along: bool = env >= 20;
            const falls_at: f32 = -gravity * _f32(2 * decisions) * dt;
            const speed: f32 = character.joint_velocities[2];
            if (is_taken_along) {
                try expect(speed > 0.6 * falls_at);
            } else {
                try expectApproxEqRel(falls_at, speed, 0.01);
            }
            try expectApproxEqAbs(@as(f32, if (is_taken_along) 0.5 else 0), helped_share, 0.001);
        }
    }
    // HIS LEADER's OWN HELPING HAND, a push that the clip names: he gets as much of it as is asked for, along the floor
    // as well as up, and every part of him alike, so that no joint of his is bent by it.
    {
        const names: []Vec = try gpa.alloc(Vec, high_up.frame_count);
        @memset(names, vec(0.1, -0.2, 0.3));
        high_up.helps = names;
        const pushed_share: f32 = 0.5;
        const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&high_up}, .{
            .envs = 1,
            .capacity = 16,
            .restarts_episodes = false,
            .task = .{ .gains = servo_gains, .help = .{ .leaders_share = pushed_share } },
        });
        defer fleet.deinit();
        const alone: *robot_track.Fleet = try .init(gpa, m, &.{&high_up}, .{
            .envs = 1,
            .capacity = 16,
            .restarts_episodes = false,
            .task = .{ .gains = servo_gains },
        });
        defer alone.deinit();
        for (0..half_a_second) |_| {
            _ = fleet.step(nothing_chosen);
            _ = alone.step(nothing_chosen);
        }
        const pushed: *const rbt.Data = &fleet.data[0];
        const left_alone: *const rbt.Data = &alone.data[0];
        inline for (0..3) |axis| {
            const gained: f32 = pushed.joint_velocities[axis] - left_alone.joint_velocities[axis];
            const asked: f32 = pushed_share * names[0][axis] * gravity * 0.5;
            try expectApproxEqAbs(asked, gained, 0.01);
        }
        for (pushed.joint_velocities[3..], left_alone.joint_velocities[3..]) |one, other| {
            try expectApproxEqAbs(other, one, 0.001);
        }
        try expectApproxEqAbs(pushed_share * length3(names[0]), fleet.helped_shares[0], 1.0e-5);
        try expectEqual(@as(f32, 0), alone.helped_shares[0]);
    }
    // Held by as much as it takes, by one who goes on, and begun a foot aside, too fast and turning: he comes to be
    // where he should be, no step behind, turned as he should be, and as far below as the spring gives way under his
    // weight, g (1/w + dt)^2 - its step is taken at its own end.
    {
        const help: robot_track.Help = .{ .most_share = 5 };
        const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&going}, .{
            .envs = 1,
            .capacity = 16,
            .restarts_episodes = false,
            .task = .{ .gains = servo_gains, .help = help },
        });
        defer fleet.deinit();
        const d: *rbt.Data = &fleet.data[0];
        d.joint_positions[0] += 0.3;
        d.joint_velocities[0] += 1;
        d.joint_velocities[3] += 2;
        d.stage = .stale;
        for (0..8 * half_a_second) |_| {
            _ = fleet.step(nothing_chosen);
        }
        try expect(fleet.frame[0] + 1 < going.frame_count);
        const held: []const f32 = going.pose(fleet.frame[0]);
        const own: []const f32 = d.joint_positions;
        const spring_seconds: f32 = 1 / (2 * pi * help.frequency) + dt;
        const gives_way: f32 = gravity * spring_seconds * spring_seconds;
        try expectApproxEqAbs(held[0], own[0], 0.002);
        try expectApproxEqAbs(held[1], own[1], 0.002);
        try expectApproxEqAbs(held[2] - gives_way, own[2], 0.002);
        var turned_alike: f32 = 0;
        for (held[3..7], own[3..7]) |held_turn, own_turn| {
            turned_alike += held_turn * own_turn;
        }
        try expectApproxEqAbs(1, @abs(turned_alike), 0.0001);
        try expectApproxEqAbs(1, fleet.helped_shares[0], 0.001);
    }
    // ON THE FLOOR, where the servo alone cannot keep him on his feet: helped by a third of his weight at the most,
    // which is too little to carry him, he stands.
    for ([_]robot_track.Help{ .{}, .{ .most_share = 0.3 } }) |help| {
        var standing: robot_track.Task = tracking_task;
        standing.help = help;
        const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&on_the_floor}, .{
            .envs = 1,
            .capacity = 16,
            .restarts_episodes = false,
            .task = standing,
            .body_names = imported.names,
        });
        defer fleet.deinit();
        var helped_sum: f32 = 0;
        const steps: usize = 16 * half_a_second;
        for (0..steps) |_| {
            _ = fleet.step(nothing_chosen);
            helped_sum += fleet.helped_shares[0];
        }
        const height_share: f32 = fleet.data[0].joint_positions[2] / on_the_floor.pose(0)[2];
        const helped_share: f32 = helped_sum / _f32(steps);
        report.print("  helped by at most {d} of his weight: his hips at {d:.3} of their height, helped by {d:.3}\n", .{
            help.most_share,
            height_share,
            helped_share,
        });
        if (help.isOn()) {
            try expect(height_share > 0.95);
        } else {
            try expect(height_share < 0.5);
        }
    }
}

test "robot_geno: his leader's helping hand pushes him by his centre of mass, and its backward is its own gradient" {
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, assets.geno_xml.bytes(), null);
    defer document.deinit();
    var described: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer described.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &described, physicsOptions());
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    const d: *rbt.Data = &data;
    const dofs: usize = m.dof_count;
    var prng: Random.DefaultPrng = .init(5);
    const random: Random = prng.random();
    // Turned and bent at every joint, so that no two of his frames agree.
    const bent: []f32 = try arena.alloc(f32, dofs);
    for (bent) |*rate| {
        rate.* = 0.4 * random.floatNorm(f32);
    }
    rbt.integratePos(m, d.joint_positions, bent, 1);
    d.stage = .stale;
    rbt.forward(m, d);
    const dense: []f32 = try arena.alloc(f32, dofs * dofs);
    const forces: []f32 = try arena.alloc(f32, dofs);
    const weight: f32 = rbt.characterWeight(m);
    const pushed: Vec = vec(0.2, -0.1, 0.15);
    // THE PUSH: that share of his weight, that way, and turning nobody about his centre of mass.
    @memset(forces, 0);
    robot_track.Help.giveLeaders(m, d, pushed, dense, forces);
    const pull: Vec = vec(forces[0], forces[1], forces[2]);
    try expectApproxEqAbs(0, length3(pull / splat(weight) - pushed), 1.0e-5);
    const lever: Vec = d.subtree_centres_of_mass[1] - d.body_positions[1];
    const about_hips: Vec = rotate(conjugate(d.body_orientations[1]), cross(lever, pull));
    try expectApproxEqAbs(0, length3(vec(forces[3], forces[4], forces[5]) - about_hips) / weight, 1.0e-4);
    // ITS BACKWARD: how the forces, each weighed by a number, change with his pose, against their own differences.
    const force_bar: []f32 = try arena.alloc(f32, dofs);
    for (force_bar) |*bar| {
        bar.* = random.floatNorm(f32);
    }
    var scratch: rbt.StepAdjointScratch = try .init(gpa, m);
    defer scratch.deinit(gpa);
    const position_bar: []f32 = try arena.alloc(f32, dofs);
    @memset(position_bar, 0);
    robot_track.Help.leadersBackward(m, d, pushed, force_bar, &scratch, position_bar);
    const start: []const f32 = try arena.dupe(f32, d.joint_positions);
    const direction: []f32 = try arena.alloc(f32, dofs);
    const small: f32 = 0.01;
    for (0..4) |_| {
        var exact: f32 = 0;
        for (direction, position_bar) |*component, bar| {
            component.* = random.floatNorm(f32);
            exact += component.* * bar;
        }
        var sides: [2]f32 = .{ 0, 0 };
        for (&sides, [2]f32{ small, -small }) |*side, distance| {
            @memcpy(d.joint_positions, start);
            rbt.integratePos(m, d.joint_positions, direction, distance);
            d.stage = .stale;
            rbt.forward(m, d);
            @memset(forces, 0);
            robot_track.Help.giveLeaders(m, d, pushed, dense, forces);
            for (forces, force_bar) |force, bar| {
                side.* += force * bar;
            }
        }
        const difference: f32 = (sides[0] - sides[1]) / (2 * small);
        report.print("  his leader's push backwards: {d:.3}, by differences {d:.3}\n", .{ exact, difference });
        try expect(@abs(difference) > 1);
        try expectApproxEqAbs(difference, exact, 0.01 * @abs(difference) + 0.1);
    }
}

test "robot_geno: held by a share to his leader's pose, his joints settle that far from what his network commands" {
    const gpa: Allocator = testing_allocator;
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, assets.geno_xml.bytes(), null);
    defer document.deinit();
    var described: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer described.deinit();
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &described, physicsOptions());
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    var bind: Posed = try readPose(gpa, bind_bvh);
    defer bind.deinit(gpa);
    var stance: codecs.bvh.Data = try codecs.bvh.parse(gpa, stance_bvh.bytes(), null);
    defer stance.deinit();
    // His leader, forty metres up, where nothing touches anybody and the pull holds his hips, turns every joint about
    // each of its axes, four tenths of a radian a second.
    const frame_time: f32 = 1.0 / 60.0;
    var turning: dance.Clip = try heldClip(gpa, &imported, bind, stance, 2.0, frame_time);
    defer turning.deinit();
    const turn: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(turn);
    @memset(turn[0..6], 0);
    @memset(turn[6..], 0.4);
    for (0..turning.frame_count) |frame| {
        const pose: []f32 = turning.targets[frame * turning.nq ..][0..turning.nq];
        pose[2] += 40;
        rbt.integratePos(m, pose, turn, _f32(frame) * frame_time);
    }
    // What his network commands: every joint at the end of its range, which is where his leader's comes to.
    const commanded: []f32 = try gpa.alloc(f32, robot_track.actionSize(m));
    defer gpa.free(commanded);
    @memset(commanded, 1);
    // How far each of his joints is from his leader's, held by nothing, by half and whole.
    const shares: [3]f32 = .{ 0, 0.5, 1 };
    const apart: []f32 = try gpa.alloc(f32, shares.len * m.dof_count);
    defer gpa.free(apart);
    for (shares, 0..) |share, index| {
        const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&turning}, .{
            .envs = 1,
            .capacity = 16,
            .restarts_episodes = false,
            .command = .pose,
            .task = .{ .gains = servo_gains, .help = .{ .most_share = 5, .joints_share = share } },
        });
        defer fleet.deinit();
        fleet.startAt(0, 0, 1);
        while (fleet.frame[0] < 60) {
            _ = fleet.step(commanded);
        }
        const own: []const f32 = fleet.data[0].joint_positions;
        rbt.differentiatePos(m, apart[index * m.dof_count ..][0..m.dof_count], turning.pose(fleet.frame[0]), own, 1);
    }
    const alone: []const f32 = apart[0..m.dof_count];
    const by_half: []const f32 = apart[m.dof_count..][0..m.dof_count];
    const by_all: []const f32 = apart[2 * m.dof_count ..][0..m.dof_count];
    var compared: usize = 0;
    var worst_half: f32 = 0;
    var worst_held: f32 = 0;
    for (alone[6..], by_half[6..], by_all[6..]) |way, half_way, held_way| {
        worst_held = @max(worst_held, @abs(held_way));
        if (@abs(way) > 0.2) {
            compared += 1;
            worst_half = @max(worst_half, @abs(half_way / way - 0.5));
        }
    }
    report.print("  held by half: {d} joints' ways at half to {d:.4}; held whole: within {d:.4} rad\n", .{
        compared,
        worst_half,
        worst_held,
    });
    try expectEqual(m.dof_count - 6, compared);
    try expect(worst_half < 0.02);
    try expect(worst_held < 0.006);
}

test "robot_geno: a decision backwards under his leader's helping hand - a push that stays as it is while he moves" {
    // N1d once more, pushed along the floor and up by a third of his weight (`robot_track.Help.leaders_share`). What
    // the push asks of his root's turn and of every joint depends on how he stands, which the backward has to know.
    try expectDecisionBackward(.{ .pushed = vec(0.25, -0.15, 0.1) });
}

test "robot_geno: a decision backwards on uneven ground - his feet on columns of two heights" {
    // N1d once more, his feet on a board of columns a third of a metre wide, every other one 4 mm higher: they touch
    // tops of two heights in the same step.
    var heights: [64]f32 = undefined;
    for (&heights, 0..) |*height, index| {
        const is_high: bool = (index / 8 + index % 8) % 2 == 1;
        height.* = if (is_high) 0.004 else 0;
    }
    try expectDecisionBackward(.{ .ground = .{ .side_bits = 3, .heights = &heights } });
}

test "robot_geno: on uneven ground whose steps have not grown a fleet is a fleet on the floor, to the bit" {
    // Two fleets on the dance, the same actions at random for a second: one on the floor, one on a field of hills
    // whose steps have not grown (`robot_ground.Place.steepness` 0).
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const hills: robot_ground.Hills = .{};
    const heights: []f32 = try hills.make(gpa);
    defer gpa.free(heights);
    const grounds = [2]?robot_ground.Field{ null, .{ .side_bits = hills.side_bits, .heights = heights } };
    var fleets: [2]*robot_track.Fleet = undefined;
    var made: usize = 0;
    defer {
        for (fleets[0..made]) |fleet| {
            fleet.deinit();
        }
    }
    for (&fleets, grounds) |*fleet, ground| {
        var task_options: robot_track.Task = .{};
        task_options.ground = ground;
        fleet.* = try robot_track.Fleet.init(gpa, &task.imported.model, &.{&task.clip}, .{
            .envs = 3,
            .capacity = 16,
            .decide_every = 2,
            .limb_stiffness = true,
            .task = task_options,
        });
        made += 1;
    }
    var prng: Random.DefaultPrng = .init(5);
    const random: Random = prng.random();
    const actions: []f32 = try gpa.alloc(f32, 3 * fleets[0].action_width);
    defer gpa.free(actions);
    for (0..60) |_| {
        for (actions) |*action| {
            action.* = 0.3 * random.floatNorm(f32);
        }
        for (fleets) |fleet| {
            _ = fleet.step(actions);
        }
        for (fleets[0].data, fleets[1].data) |*on_the_floor, *on_land| {
            try expectEqualSlices(f32, on_the_floor.joint_positions, on_land.joint_positions);
            try expectEqualSlices(f32, on_the_floor.joint_velocities, on_land.joint_velocities);
        }
        try expectEqualSlices(f32, fleets[0].rewards, fleets[1].rewards);
    }
}

/// A DECISION BACKWARDS COMMANDED BY POSE, in form `command` (dynaflow_plan.md's DF2; robotgpu_plan.md's D21 for
/// `.own_pose`): N1d's decision (`DecisionProbe`) with each joint's numbers a place in its range
/// (`rbt.poseCommandTargets`, the boxes the clip's own), reached along the decision's ramp - three physics steps at
/// shares of a third, a half and the rest (`rbt.poseRampShare`) - from the body's own pose a move added to the start
/// pose's own command first (`Fleet.askedAction`). The commands asked are drawn round the start pose's own
/// (`rbt.poseCommandsOf`), inside 0.9 of every range - from the own pose, the moves that ask them - but one boxed
/// ball's first lane is asked at 2.5 in every action: held at its range's end, it is the one held number
/// (`rbt.poseCommandHeldNumbers`) and its cotangent is zero. The record replays its decision to the bit
/// (`stepStartRemade`'s pose branch against `driveOnce`'s), and the backward's cotangents in the start's positions,
/// the choice, the action given before and the filter's state agree with central differences of `decideRecorded`,
/// N1d's form and bar - the positions', from the own pose, carrying the start pose's reach through its command
/// (`rbt.poseCommandsOfBackward`). Then a command of nothing arrives, on the decision's last step, at every range's
/// middle - or, from the own pose, at the start pose's own command: the body held as it is.
fn expectPoseCommandedDecisionBackward(command: robot_track.CommandForm) !void {
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    m.opt.constraint_inertia = .reference_pose;
    m.opt.solver.max_iterations = 100;
    m.opt.solver.line_search_iterations = 50;
    m.opt.solver.tolerance = 1.0e-10;
    var task_options: robot_track.Task = .{};
    task_options.gains.max_acceleration = 1.0e6;
    const decision_steps: u32 = 3;
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        .decide_every = decision_steps,
        .limb_stiffness = true,
        .stiffness_filter = 0.6,
        .command = command,
        .task = task_options,
    });
    defer fleet.deinit();
    fleet.startAt(0, 0, 120);
    const d: *rbt.Data = &fleet.data[0];
    const width: usize = fleet.action_width;
    const joint_numbers: usize = rbt.actionSize(m);
    const dof_count: usize = m.dof_count;
    const reach: f32 = fleet.options.action_scale;
    // The lane held: the first boxed ball's first number.
    var held_lane: ?usize = null;
    for (0..m.joint_count) |joint| {
        const range: rbt.PoseCommandRange = rbt.poseCommandRange(m, fleet.rotation_boxes, joint, reach);
        if (m.joint_type[joint] == .ball and range.held) {
            held_lane = m.joint_first_dof[joint] - rbt.rootDofCount(m);
            break;
        }
    }
    const lane: usize = held_lane orelse return error.SkipZigTest;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const start_commands: []const f32 = try arena.dupe(f32, fleet.applied_actions[0..width]);
    const chosen: []f32 = try arena.alloc(f32, width);
    const given_before: []f32 = try arena.alloc(f32, width);
    const applied_before: []f32 = try arena.alloc(f32, width);
    var prng: Random.DefaultPrng = .init(89);
    const random: Random = prng.random();
    // From the ranges' middle the given numbers are the commands asked; from the body's own pose, the moves from the
    // start pose's command that ask them. The filter's state is a command applied in both forms.
    const commands_from_own_pose: bool = command == .own_pose;
    const drawn_actions = [_][]f32{ chosen, given_before, applied_before };
    const spreads = [_]f32{ 0.1, 0.05, 0.05 };
    const drawn_as_moves = [_]bool{ commands_from_own_pose, commands_from_own_pose, false };
    for (drawn_actions, spreads, drawn_as_moves) |action, spread, as_move| {
        for (action, start_commands, 0..) |*number, start_number, index| {
            const is_joint: bool = index < joint_numbers;
            const drawn_joint: f32 = clamp(start_number + spread * random.floatNorm(f32), -0.9, 0.9);
            const given_joint: f32 = if (as_move) drawn_joint - start_number else drawn_joint;
            number.* = if (is_joint) given_joint else 0.3 * random.floatNorm(f32);
        }
        action[lane] = 2.5;
    }
    const end_given_bar: []f32 = try arena.alloc(f32, width);
    const end_applied_bar: []f32 = try arena.alloc(f32, width);
    const end_position_bar: []f32 = try arena.alloc(f32, dof_count);
    const end_velocity_bar: []f32 = try arena.alloc(f32, dof_count);
    for ([_][]f32{ end_given_bar, end_applied_bar, end_position_bar, end_velocity_bar }) |weights| {
        for (weights) |*weight| {
            weight.* = random.floatNorm(f32);
        }
    }
    // The held lane reaches the end only through its targets, which hold: the actions' own weights there are zero.
    end_given_bar[lane] = 0;
    end_applied_bar[lane] = 0;
    // The start, kept; the unperturbed decision, recorded, and where it ends.
    @memcpy(fleet.applied_actions[0..width], applied_before);
    var start: rbt.State = try .init(gpa, m);
    defer start.deinit();
    start.save(d);
    const start_positions: []const f32 = try arena.dupe(f32, d.joint_positions);
    const start_velocities: []const f32 = try arena.dupe(f32, d.joint_velocities);
    const start_clock: rbt.ReferenceClock = fleet.clockOf(0);
    const shares: robot_track.DecisionShares = .{ .offsets = 0.5, .stiffnesses = 0.5 };
    var unperturbed: robot_track.DecisionRecord = try .init(gpa, m, width, decision_steps);
    defer unperturbed.deinit(gpa);
    var record: robot_track.DecisionRecord = try .init(gpa, m, width, decision_steps);
    defer record.deinit(gpa);
    try fleet.decideRecorded(0, chosen, given_before, shares, &unperturbed);
    const reference_end: []const f32 = try arena.dupe(f32, d.joint_positions);
    const end_velocities: []const f32 = try arena.dupe(f32, d.joint_velocities);
    // One number held at every step - the lane asked past its range's end.
    for (unperturbed.steps) |step_record| {
        const applied_joints: []const f32 = step_record.applied[0..joint_numbers];
        const held_numbers: u32 = rbt.poseCommandHeldNumbers(m, fleet.rotation_boxes, reach, applied_joints);
        try expectEqual(1, held_numbers);
    }
    // The record replays its decision to the bit.
    for (unperturbed.steps, 0..) |step_record, physics_step| {
        try fleet.stepStartRemade(0, unperturbed.frame_time, step_record, 0);
        rbt.step(m, d);
        const is_last: bool = physics_step + 1 == unperturbed.steps.len;
        const next_step: usize = @min(physics_step + 1, unperturbed.steps.len - 1);
        const next_positions: []const f32 = if (is_last) reference_end else unperturbed.steps[next_step].positions;
        const next_velocities: []const f32 = if (is_last) end_velocities else unperturbed.steps[next_step].velocities;
        try expectEqualSlices(f32, next_positions, d.joint_positions);
        try expectEqualSlices(f32, next_velocities, d.joint_velocities);
    }
    // The backward.
    const chosen_bar: []f32 = try arena.alloc(f32, width);
    const given_before_bar: []f32 = try arena.alloc(f32, width);
    const applied_before_bar: []f32 = try arena.alloc(f32, width);
    const position_bar: []f32 = try arena.alloc(f32, dof_count);
    const velocity_bar: []f32 = try arena.alloc(f32, dof_count);
    var scratch: robot_track.DecisionAdjointScratch = try .init(gpa, m, width);
    defer scratch.deinit(gpa);
    const at_end: robot_track.DecisionEndCotangents = .{
        .positions = end_position_bar,
        .velocities = end_velocity_bar,
        .given = end_given_bar,
        .applied = end_applied_bar,
    };
    try fleet.decisionBackward(0, &unperturbed, shares, at_end, &scratch, .{
        .positions = position_bar,
        .velocities = velocity_bar,
        .chosen = chosen_bar,
        .given_before = given_before_bar,
        .applied_before = applied_before_bar,
    });
    try expect(chosen_bar[lane] == 0 and given_before_bar[lane] == 0 and applied_before_bar[lane] == 0);
    const probe: DecisionProbe = .{
        .fleet = fleet,
        .start = &start,
        .start_clock = start_clock,
        .shares = shares,
        .record = &record,
        .unperturbed = &unperturbed,
        .reference_end = reference_end,
        .end = at_end,
        .tangent = try arena.alloc(f32, dof_count),
    };
    // Central differences along random directions, each extrapolated from steps of h and 3h, as N1d's - the positions
    // moved along their tangents (`rbt.integratePos`) at three hundredths of the actions' step: at N1d's hundredth the
    // solve's f32 rounding left the positions' differences up to 0.8% from the backward in both forms (measured Dec 19
    // at this seed), at three times it within 0.4%.
    const Input = enum { positions, chosen, given_before, applied_before };
    const direction: []f32 = try arena.alloc(f32, @max(width, dof_count));
    const moved_action: []f32 = try arena.alloc(f32, width);
    const moved_positions: []f32 = try arena.alloc(f32, start_positions.len);
    const position_step: f32 = 3.0e-4;
    const action_step: f32 = 1.0e-2;
    var all_agree: bool = true;
    for ([_]Input{ .positions, .chosen, .given_before, .applied_before }) |input| {
        const input_length: usize = if (input == .positions) dof_count else width;
        const base: []const f32 = switch (input) {
            .positions, .chosen => chosen,
            .given_before => given_before,
            .applied_before => applied_before,
        };
        const exact_bar: []const f32 = switch (input) {
            .positions => position_bar,
            .chosen => chosen_bar,
            .given_before => given_before_bar,
            .applied_before => applied_before_bar,
        };
        const step_size: f32 = if (input == .positions) position_step else action_step;
        var exacts: [3]f32 = undefined;
        var differences: [3]f32 = undefined;
        for (&exacts, &differences) |*exact, *difference| {
            const along: []f32 = direction[0..input_length];
            var length_squared: f32 = 0;
            for (along) |*component| {
                component.* = random.floatNorm(f32);
                length_squared += component.* * component.*;
            }
            exact.* = 0;
            for (along, exact_bar[0..input_length]) |*component, bar| {
                component.* /= @sqrt(length_squared);
                exact.* += component.* * bar;
            }
            var central: [2]f32 = undefined;
            for (&central, [2]f32{ step_size, 3.0 * step_size }) |*one, size| {
                var sides: [2]f32 = undefined;
                for (&sides, [2]f32{ 1.0, -1.0 }) |*side, sign| {
                    @memcpy(moved_positions, start_positions);
                    if (input == .positions) {
                        rbt.integratePos(m, moved_positions, along, sign * size);
                    } else {
                        for (moved_action, base, along) |*number, at, component| {
                            number.* = at + sign * size * component;
                        }
                    }
                    const moved_chosen: []const f32 = if (input == .chosen) moved_action else chosen;
                    const moved_given_before: []const f32 = if (input == .given_before) moved_action else given_before;
                    const moved_applied: []const f32 = if (input == .applied_before) moved_action else applied_before;
                    side.* = try probe.paired(
                        moved_positions,
                        start_velocities,
                        moved_chosen,
                        moved_given_before,
                        moved_applied,
                    );
                }
                one.* = (sides[0] - sides[1]) / (2.0 * size);
            }
            difference.* = (9.0 * central[0] - central[1]) / 8.0;
        }
        var largest: f32 = 0;
        for (differences) |value| {
            largest = @max(largest, @abs(value));
        }
        report.print("\n  DF2 {t} {t}: exact {d:.5} {d:.5} {d:.5}, differences {d:.5} {d:.5} {d:.5}", .{
            command,
            input,
            exacts[0],
            exacts[1],
            exacts[2],
            differences[0],
            differences[1],
            differences[2],
        });
        const bar: f32 = 5.0e-3;
        all_agree = all_agree and largest > 1.0e-3;
        for (exacts, differences) |exact, difference| {
            all_agree = all_agree and @abs(difference - exact) <= bar * largest;
        }
    }
    try expect(all_agree);
    // A command of nothing, from the start: the decision's ramp arrives on its last step at every range's middle - or,
    // from the body's own pose, at the start pose's own command, the body held where it stands.
    const nothing: []f32 = try arena.alloc(f32, width);
    @memset(nothing, 0);
    probe.putBack(start_positions, start_velocities, applied_before);
    try fleet.decideRecorded(0, nothing, nothing, shares, &record);
    const arrived: []const f32 = record.steps[record.steps.len - 1].applied[0..joint_numbers];
    const start_pose_commands: []f32 = try arena.alloc(f32, joint_numbers);
    rbt.poseCommandsOf(m, fleet.rotation_boxes, reach, start_positions, start_pose_commands);
    for (arrived, start_pose_commands) |arrived_number, start_number| {
        const aimed_at: f32 = if (commands_from_own_pose) start_number else 0;
        try expectApproxEqAbs(aimed_at, arrived_number, 1.0e-6);
    }
}

test "robot_geno: a decision backwards commanded by pose - the joints' ranges and the ramp (DF2)" {
    try expectPoseCommandedDecisionBackward(.pose);
}

test "robot_geno: a decision backwards commanded from the body's own pose - the start pose's reach (D21)" {
    try expectPoseCommandedDecisionBackward(.own_pose);
}

/// A WINDOW's DECISIONS, PAIRED (N2's check of `robot_track.Fleet.windowBackward`): character 0 put back where the
/// window began, as `DecisionProbe` puts it, its decisions taken again from the choices asked - each on its own record,
/// each step's solve keeping the unperturbed window's active rows - and the window's objective returned: SuperMimic's
/// tracking after each decision, discounted from the first (`trackingGradient`'s total).
const WindowProbe = struct {
    fleet: *robot_track.Fleet,
    start: *const rbt.State,
    start_clock: rbt.ReferenceClock,
    shares: robot_track.DecisionShares,
    discount: f32,
    records: []robot_track.DecisionRecord,
    unperturbed: []const robot_track.DecisionRecord,
    tracking: *robot_track.TrackingAdjointScratch,
    position_scratch: []f32,
    velocity_scratch: []f32,

    /// The window from the start (`positions`, `velocities`, the filter's state `applied_before`), choosing each
    /// decision's row of `choices` after `given_before`: its discounted tracking.
    fn paired(
        probe: *const WindowProbe,
        positions: []const f32,
        velocities: []const f32,
        choices: []const f32,
        given_before: []const f32,
        applied_before: []const f32,
    ) !f32 {
        const fleet: *robot_track.Fleet = probe.fleet;
        const d: *rbt.Data = &fleet.data[0];
        const width: usize = fleet.action_width;
        probe.start.restore(d);
        @memcpy(d.joint_positions, positions);
        @memcpy(d.joint_velocities, velocities);
        d.stage = .stale;
        @memcpy(fleet.applied_actions[0..width], applied_before);
        fleet.placePlayhead(0, probe.start_clock.head);
        fleet.placements[0] = probe.start_clock.placement;
        fleet.blends[0] = probe.start_clock.blend;
        var objective: f32 = 0;
        var given_last: []const f32 = given_before;
        for (probe.records, probe.unperturbed, 0..) |*record, *unperturbed, decision| {
            const chosen: []const f32 = choices[decision * width ..][0..width];
            try fleet.decideRecorded(0, chosen, given_last, probe.shares, record);
            for (record.steps, unperturbed.steps) |step_record, unperturbed_step| {
                const rows: u32 = unperturbed_step.row_count;
                try expectEqual(rows, step_record.row_count);
                try expect(eql(bool, unperturbed_step.active_rows[0..rows], step_record.active_rows[0..rows]));
            }
            const tracked: f32 =
                fleet.trackingGradient(0, probe.tracking, probe.position_scratch, probe.velocity_scratch);
            objective += pow(probe.discount, _f32(decision)) * tracked;
            given_last = record.given;
        }
        return objective;
    }
};

test "robot_geno: a window's action gradient - SuperMimic's tracking after each decision, back through them (N2)" {
    // Geno as N1d's test takes it - the dance's floor 2 s into its 5-15 s stretch, the solve converged so that the
    // implicit function theorem holds, the choice blended at 0.25 and 0.5, the physics-rate filter at 0.8 and 0.6 -
    // now three decisions of random choices: the window's objective, the tracking after each decision discounted at
    // the policy's 0.983 (`resident.Options.policy_discount`), its gradient by each decision's tracking gradient
    // (`trackingGradient`: SuperMimic's backward, then the bodies' states to q and v) carried back through the
    // decisions (`windowBackward`). Against central differences of the decisions taken again (`WindowProbe`), along
    // random directions in: every choice at once; the first decision's alone, whose gradient crosses every carry; the
    // start's state, the action given before it and the filter's state - each extrapolated from h and 3h as N1d's.
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    m.opt.constraint_inertia = .reference_pose;
    m.opt.solver.max_iterations = 100;
    m.opt.solver.line_search_iterations = 50;
    m.opt.solver.tolerance = 1.0e-10;
    var task_options: robot_track.Task = .{};
    task_options.gains.max_acceleration = 1.0e6;
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        .decide_every = 2,
        .limb_stiffness = true,
        .action_filter = 0.8,
        .stiffness_filter = 0.6,
        .task = task_options,
    });
    defer fleet.deinit();
    fleet.startAt(0, 0, 120);
    const d: *rbt.Data = &fleet.data[0];
    const width: usize = fleet.action_width;
    const joint_numbers: usize = rbt.actionSize(m);
    const dof_count: usize = m.dof_count;
    const coordinate_count: usize = m.coordinate_count;
    const decision_count: usize = 3;
    const discount: f32 = 0.983;
    const shares: robot_track.DecisionShares = .{ .offsets = 0.25, .stiffnesses = 0.5 };
    var prng: Random.DefaultPrng = .init(89);
    const random: Random = prng.random();
    // Every buffer the test reads or writes, by its length.
    const Buffer = enum {
        choices,
        choices_bar,
        moved_choices,
        given_before,
        applied_before,
        given_before_bar,
        applied_before_bar,
        moved_action,
        start_positions,
        moved_positions,
        start_velocities,
        moved_velocities,
        position_bar,
        velocity_bar,
        end_positions,
        end_velocities,
        position_scratch,
        velocity_scratch,
        direction,
    };
    var buffers: std.EnumArray(Buffer, []f32) = .initUndefined();
    var made: usize = 0;
    defer {
        for (buffers.values[0..made]) |buffer| {
            gpa.free(buffer);
        }
    }
    for (std.enums.values(Buffer)) |buffer| {
        const buffer_length: usize = switch (buffer) {
            .choices, .choices_bar, .moved_choices, .direction => decision_count * width,
            .given_before, .applied_before, .given_before_bar, .applied_before_bar, .moved_action => width,
            .start_positions, .moved_positions => coordinate_count,
            .end_positions, .end_velocities => decision_count * dof_count,
            else => dof_count,
        };
        buffers.set(buffer, try gpa.alloc(f32, buffer_length));
        made += 1;
    }
    const choices: []f32 = buffers.get(.choices);
    const given_before: []f32 = buffers.get(.given_before);
    const applied_before: []f32 = buffers.get(.applied_before);
    for (choices, 0..) |*number, index| {
        const is_offset: bool = index % width < joint_numbers;
        number.* = (if (is_offset) @as(f32, 0.5) else 0.3) * random.floatNorm(f32);
    }
    for (given_before, applied_before) |*given, *applied| {
        given.* = 0.3 * random.floatNorm(f32);
        applied.* = 0.3 * random.floatNorm(f32);
    }
    // The start, kept: the state with Newton's warm start, the filter's state, the reference's clock.
    @memcpy(fleet.applied_actions[0..width], applied_before);
    var start: rbt.State = try .init(gpa, m);
    defer start.deinit();
    start.save(d);
    const start_positions: []f32 = buffers.get(.start_positions);
    const start_velocities: []f32 = buffers.get(.start_velocities);
    @memcpy(start_positions, d.joint_positions);
    @memcpy(start_velocities, d.joint_velocities);
    const start_clock: rbt.ReferenceClock = fleet.clockOf(0);
    // The unperturbed window, recorded, each decision's tracking gradient at its end.
    var records: [decision_count]robot_track.DecisionRecord = undefined;
    var unperturbed: [decision_count]robot_track.DecisionRecord = undefined;
    var records_made: usize = 0;
    defer {
        for (records[0..records_made], unperturbed[0..records_made]) |*record, *kept| {
            record.deinit(gpa);
            kept.deinit(gpa);
        }
    }
    for (&records, &unperturbed) |*record, *kept| {
        record.* = try robot_track.DecisionRecord.init(gpa, m, width, 2);
        kept.* = robot_track.DecisionRecord.init(gpa, m, width, 2) catch |err| {
            record.deinit(gpa);
            return err;
        };
        records_made += 1;
    }
    var tracking: robot_track.TrackingAdjointScratch = try .init(gpa, m);
    defer tracking.deinit(gpa);
    const end_positions: []f32 = buffers.get(.end_positions);
    const end_velocities: []f32 = buffers.get(.end_velocities);
    var given_last: []const f32 = given_before;
    var tracked_objective: f32 = 0;
    for (&unperturbed, 0..) |*kept, decision| {
        try fleet.decideRecorded(0, choices[decision * width ..][0..width], given_last, shares, kept);
        const end_position_row: []f32 = end_positions[decision * dof_count ..][0..dof_count];
        const end_velocity_row: []f32 = end_velocities[decision * dof_count ..][0..dof_count];
        const tracked: f32 = fleet.trackingGradient(0, &tracking, end_position_row, end_velocity_row);
        // The character tracks: SuperMimic's total, 5 at most - four body terms at 1, two root terms at 0.5 - above
        // half of it after every decision.
        try expect(tracked > 2.5);
        tracked_objective += pow(discount, _f32(decision)) * tracked;
        given_last = kept.given;
    }
    // The backward.
    var window: robot_track.WindowAdjointScratch = try .init(gpa, m, width);
    defer window.deinit(gpa);
    const choices_bar: []f32 = buffers.get(.choices_bar);
    const position_bar: []f32 = buffers.get(.position_bar);
    const velocity_bar: []f32 = buffers.get(.velocity_bar);
    const given_before_bar: []f32 = buffers.get(.given_before_bar);
    const applied_before_bar: []f32 = buffers.get(.applied_before_bar);
    const no_efforts: []const rbt.BodyEffort = &.{};
    try fleet.windowBackward(
        0,
        &unperturbed,
        end_positions,
        end_velocities,
        no_efforts,
        discount,
        shares,
        &window,
        choices_bar,
        .{
            .positions = position_bar,
            .velocities = velocity_bar,
            .given_before = given_before_bar,
            .applied_before = applied_before_bar,
        },
    );
    const probe: WindowProbe = .{
        .fleet = fleet,
        .start = &start,
        .start_clock = start_clock,
        .shares = shares,
        .discount = discount,
        .records = &records,
        .unperturbed = &unperturbed,
        .tracking = &tracking,
        .position_scratch = buffers.get(.position_scratch),
        .velocity_scratch = buffers.get(.velocity_scratch),
    };
    // The window taken again unperturbed gives the objective it gave.
    const replayed: f32 = try probe.paired(start_positions, start_velocities, choices, given_before, applied_before);
    try expectEqual(tracked_objective, replayed);
    const Input = enum { choices, first_choice, positions, velocities, given_before, applied_before };
    const directions_each: usize = 2;
    // The steps as N1d's, but the filter's state's: it reaches the window at a fifth of the given action's share
    // (1 - 0.8), so its derivatives are five times smaller and an f32 step of 1e-2 leaves them at the objective's
    // rounding (a few ulps of J, some 12, over 2h: 8e-5) - five times the step, five times above it.
    const position_step: f32 = 1.0e-4;
    const other_step: f32 = 1.0e-2;
    const filter_step: f32 = 5.0e-2;
    const moved_positions: []f32 = buffers.get(.moved_positions);
    const moved_velocities: []f32 = buffers.get(.moved_velocities);
    const moved_choices: []f32 = buffers.get(.moved_choices);
    const moved_action: []f32 = buffers.get(.moved_action);
    const direction: []f32 = buffers.get(.direction);
    var all_agree: bool = true;
    for (std.enums.values(Input)) |input| {
        const input_length: usize = switch (input) {
            .choices => decision_count * width,
            .first_choice, .given_before, .applied_before => width,
            .positions, .velocities => dof_count,
        };
        const exact_bar: []const f32 = switch (input) {
            .choices, .first_choice => choices_bar,
            .positions => position_bar,
            .velocities => velocity_bar,
            .given_before => given_before_bar,
            .applied_before => applied_before_bar,
        };
        var exacts: [directions_each]f32 = undefined;
        var differences: [directions_each]f32 = undefined;
        for (&exacts, &differences) |*exact, *difference| {
            const along: []f32 = direction[0..input_length];
            var length_squared: f32 = 0;
            for (along) |*component| {
                component.* = random.floatNorm(f32);
                length_squared += component.* * component.*;
            }
            exact.* = 0;
            for (along, exact_bar[0..input_length]) |*component, bar| {
                component.* /= @sqrt(length_squared);
                exact.* += component.* * bar;
            }
            const step_size: f32 = switch (input) {
                .positions => position_step,
                .applied_before => filter_step,
                else => other_step,
            };
            var central: [2]f32 = undefined;
            for (&central, [2]f32{ step_size, 3.0 * step_size }) |*one, size| {
                var sides: [2]f32 = undefined;
                for (&sides, [2]f32{ 1.0, -1.0 }) |*side, sign| {
                    @memcpy(moved_positions, start_positions);
                    @memcpy(moved_velocities, start_velocities);
                    @memcpy(moved_choices, choices);
                    var moved_given_before: []const f32 = given_before;
                    var moved_applied_before: []const f32 = applied_before;
                    switch (input) {
                        .choices, .first_choice => for (moved_choices[0..input_length], along) |*number, component| {
                            number.* += sign * size * component;
                        },
                        .positions => rbt.integratePos(m, moved_positions, along, sign * size),
                        .velocities => for (moved_velocities, along) |*velocity, component| {
                            velocity.* += sign * size * component;
                        },
                        .given_before, .applied_before => {
                            const base: []const f32 = if (input == .given_before) given_before else applied_before;
                            for (moved_action, base, along) |*number, at, component| {
                                number.* = at + sign * size * component;
                            }
                            if (input == .given_before) {
                                moved_given_before = moved_action;
                            } else {
                                moved_applied_before = moved_action;
                            }
                        },
                    }
                    side.* = try probe.paired(
                        moved_positions,
                        moved_velocities,
                        moved_choices,
                        moved_given_before,
                        moved_applied_before,
                    );
                }
                one.* = (sides[0] - sides[1]) / (2.0 * size);
            }
            difference.* = (9.0 * central[0] - central[1]) / 8.0;
        }
        var largest: f32 = 0;
        for (differences) |value| {
            largest = @max(largest, @abs(value));
        }
        report.print("\n  N2 window {t}: exact {d:.5} {d:.5}, differences {d:.5} {d:.5}", .{
            input,
            exacts[0],
            exacts[1],
            differences[0],
            differences[1],
        });
        const bar: f32 = 5.0e-3;
        all_agree = all_agree and largest > 1.0e-3;
        for (exacts, differences) |exact, difference| {
            all_agree = all_agree and @abs(difference - exact) <= bar * largest;
        }
    }
    try expect(all_agree);
}

/// A LEARNER's HALF OF A WINDOW, FOR ITS TESTS (`gradient.Window`): the action each character was given last, which its
/// next choice is blended into at the decision's shares and which an ended episode forgets - as the resident learner
/// keeps it.
const WindowGiven = struct {
    given: []f32,
    width: usize,
    joint_numbers: usize,
    shares: robot_track.DecisionShares,

    /// Character `character`'s action.
    fn of(kept: WindowGiven, character: usize) []f32 {
        return kept.given[character * kept.width ..][0..kept.width];
    }

    /// `chosen` blended into character `character`'s action (`rbt.givenAtDecision`).
    fn give(
        kept: WindowGiven,
        character: usize,
        chosen: []const f32,
    ) void {
        for (kept.of(character), chosen, 0..) |*given, choice, number| {
            given.* = rbt.givenAtDecision(choice, given.*, kept.shares.of(number, kept.joint_numbers));
        }
    }

    /// A choice drawn as N2's test draws one: the joints' offsets at half a unit, the stiffnesses at 0.3.
    fn draw(
        kept: WindowGiven,
        random: Random,
        chosen: []f32,
    ) void {
        for (chosen, 0..) |*number, index| {
            const is_offset: bool = index < kept.joint_numbers;
            number.* = (if (is_offset) @as(f32, 0.5) else 0.3) * random.floatNorm(f32);
        }
    }
};

test "robot_geno: a window of the fleet's own steps - kept, cut where episodes end, walked back (N4a)" {
    // Three characters on the dance, their physics in two tasks on threads, episodes capped at three decisions, so a
    // window of four decisions holds, for each, a piece of three and a piece of one. A twin fleet takes the same
    // actions and is never recorded or walked back. Checked, in order:
    //
    //     the pieces      every episode ended at its third decision and nowhere else
    //     the put-back    the backward leaves each character's state and Newton's warm start as they stood, and the
    //                     fleet's next decision lands where the twin's does, to the bit
    //     the gradients   each piece's are `windowBackward`'s over the same records (N2's function), to the bit - the
    //                     objective here the discounted tracking alone
    //     the records     a first decision taken again by `decideRecorded` from its saved start writes the record the
    //                     fleet's step wrote, and its end's tracking and soft termination, with their gradients, are
    //                     the ones the step kept
    //     the targets     PODS's, taken from the policy alone - here half of each choice, the other half standing for
    //                     its exploration: each is the policy alone moved up its choice's gradient at the rate, their
    //                     root mean square distance from the policy alone is the step asked, none further than
    //                     sqrt(2 x decisions) x 3 steps (`Window.makeTargets`)
    const gpa: Allocator = testing_allocator;
    var threaded: Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    // The model as the backward takes it (N2's test): each row's inertia the reference pose's, the solve converged.
    m.opt.constraint_inertia = .reference_pose;
    m.opt.solver.max_iterations = 100;
    m.opt.solver.line_search_iterations = 50;
    m.opt.solver.tolerance = 1.0e-10;
    var task_options: robot_track.Task = .{};
    task_options.gains.max_acceleration = 1.0e6;
    const character_count: usize = 3;
    const task_count: usize = 2;
    const episode_cap: u32 = 3;
    const fleet_options: robot_track.Fleet.Options = .{
        .envs = character_count,
        .capacity = 16,
        .decide_every = 2,
        .limb_stiffness = true,
        .action_filter = 0.8,
        .stiffness_filter = 0.6,
        .task = task_options,
        .physics_threads = task_count,
        .max_steps = episode_cap,
    };
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&task.clip}, fleet_options);
    defer fleet.deinit();
    const twin: *robot_track.Fleet = try .init(gpa, m, &.{&task.clip}, fleet_options);
    defer twin.deinit();
    fleet.physics_io = threaded.io();
    twin.physics_io = threaded.io();
    const start_frames: [character_count]usize = .{ 120, 150, 200 };
    for (start_frames, 0..) |frame, character| {
        fleet.startAt(character, 0, frame);
        twin.startAt(character, 0, frame);
    }
    const width: usize = fleet.action_width;
    const dof_count: usize = m.dof_count;
    const decision_count: u32 = 4;
    const discount: f32 = 0.983;
    const shares: robot_track.DecisionShares = .{ .offsets = 0.25, .stiffnesses = 0.5 };
    const window_sizes: gradient.Sizes = .{
        .characters = character_count,
        .action_width = width,
        .condition_width = 0,
        .physics_steps = fleet.options.decide_every,
        .tasks = task_count,
    };
    const window_options: gradient.Options = .{
        .decisions = decision_count,
        .discount = discount,
        .counts_survival = false,
    };
    var window: gradient.Window = try .init(gpa, m, window_sizes, window_options);
    defer window.deinit();
    // Each character's start, kept for the records' check: its state, its reference's clock, its filter's state.
    var starts: [character_count]rbt.State = undefined;
    var starts_made: usize = 0;
    defer {
        for (starts[0..starts_made]) |*start| {
            start.deinit();
        }
    }
    var start_clocks: [character_count]rbt.ReferenceClock = undefined;
    for (&starts, &start_clocks, 0..) |*start, *clock, character| {
        start.* = try rbt.State.init(gpa, m);
        starts_made += 1;
        start.save(&fleet.data[character]);
        clock.* = fleet.clockOf(character);
    }
    const start_applied: []f32 = try gpa.dupe(f32, fleet.applied_actions);
    defer gpa.free(start_applied);
    // The window, as a learner rolls it.
    var prng: Random.DefaultPrng = .init(97);
    const random: Random = prng.random();
    const given: []f32 = try gpa.alloc(f32, character_count * width);
    defer gpa.free(given);
    @memset(given, 0);
    const chosen: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(chosen);
    const policy_alone: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(policy_alone);
    const alone_share: f32 = 0.5;
    const kept: WindowGiven = .{
        .given = given,
        .width = width,
        .joint_numbers = rbt.actionSize(m),
        .shares = shares,
    };
    window.begin();
    for (0..decision_count) |decision| {
        for (0..character_count) |character| {
            kept.draw(random, chosen);
            for (policy_alone, chosen) |*alone, choice| {
                alone.* = alone_share * choice;
            }
            window.keepChoice(decision, character, .{
                .policy_alone = policy_alone,
                .chosen = chosen,
                .given_before = kept.of(character),
                .goal = &.{},
                .state = &.{},
            });
            kept.give(character, chosen);
        }
        fleet.recording = window.recordingOf(decision);
        _ = fleet.step(given);
        fleet.recording = null;
        _ = twin.step(given);
        window.keepEnds(decision, fleet.dones);
        // The pieces: every episode ended at the cap, its third decision.
        const ends_here: bool = decision + 1 == episode_cap;
        for (fleet.dones, 0..) |ended, character| {
            try expectEqual(ends_here, ended);
            if (ended) {
                @memset(kept.of(character), 0);
            }
        }
    }
    // The put-back: the backward leaves every character where it stood.
    const stood_positions: []f32 = try gpa.alloc(f32, character_count * m.coordinate_count);
    defer gpa.free(stood_positions);
    const stood_velocities: []f32 = try gpa.alloc(f32, 2 * character_count * dof_count);
    defer gpa.free(stood_velocities);
    for (0..character_count) |character| {
        const d: *const rbt.Data = &fleet.data[character];
        @memcpy(stood_positions[character * m.coordinate_count ..][0..m.coordinate_count], d.joint_positions);
        @memcpy(stood_velocities[2 * character * dof_count ..][0..dof_count], d.joint_velocities);
        @memcpy(stood_velocities[(2 * character + 1) * dof_count ..][0..dof_count], d.warmstart_accelerations);
    }
    try window.backward(fleet, shares, null);
    try expectEqual(@as(f32, 0), window.aliveValue());
    for (0..character_count) |character| {
        const d: *const rbt.Data = &fleet.data[character];
        const positions: []const f32 = stood_positions[character * m.coordinate_count ..][0..m.coordinate_count];
        const velocities: []const f32 = stood_velocities[2 * character * dof_count ..][0..dof_count];
        const warm_start: []const f32 = stood_velocities[(2 * character + 1) * dof_count ..][0..dof_count];
        try expect(eql(f32, positions, d.joint_positions));
        try expect(eql(f32, velocities, d.joint_velocities));
        try expect(eql(f32, warm_start, d.warmstart_accelerations));
        try expect(d.stage.atLeast(.velocity));
    }
    // And the fleet's next decision lands where the twin's does, which never walked back.
    for (0..character_count) |character| {
        kept.draw(random, chosen);
        kept.give(character, chosen);
    }
    _ = fleet.step(given);
    _ = twin.step(given);
    for (fleet.data[0..character_count], twin.data[0..character_count]) |*walked, *never_walked| {
        try expect(eql(f32, walked.joint_positions, never_walked.joint_positions));
        try expect(eql(f32, walked.joint_velocities, never_walked.joint_velocities));
    }
    // The gradients: each piece's are `windowBackward`'s over the same records.
    var adjoint: robot_track.WindowAdjointScratch = try .init(gpa, m, width);
    defer adjoint.deinit(gpa);
    const piece_numbers: []f32 = try gpa.alloc(f32, decision_count * (2 * dof_count + width) + 2 * (dof_count + width));
    defer gpa.free(piece_numbers);
    const end_positions: []f32 = piece_numbers[0 .. decision_count * dof_count];
    const end_velocities: []f32 = piece_numbers[decision_count * dof_count ..][0 .. decision_count * dof_count];
    const choices_bar: []f32 = piece_numbers[2 * decision_count * dof_count ..][0 .. decision_count * width];
    const start_numbers: []f32 = piece_numbers[decision_count * (2 * dof_count + width) ..];
    var piece_records: [decision_count]robot_track.DecisionRecord = undefined;
    const pieces: [2][2]usize = .{ .{ 0, episode_cap }, .{ episode_cap, decision_count - episode_cap } };
    for (0..character_count) |character| {
        for (pieces) |piece| {
            const first: usize = piece[0];
            const count: usize = piece[1];
            for (0..count) |step| {
                const row: usize = window.rowOf(first + step, character);
                piece_records[step] = window.records[row];
                const tracking_positions: []const f32 = window.tracking_positions[row * dof_count ..][0..dof_count];
                const tracking_velocities: []const f32 = window.tracking_velocities[row * dof_count ..][0..dof_count];
                @memcpy(end_positions[step * dof_count ..][0..dof_count], tracking_positions);
                @memcpy(end_velocities[step * dof_count ..][0..dof_count], tracking_velocities);
            }
            try fleet.windowBackward(
                character,
                piece_records[0..count],
                end_positions[0 .. count * dof_count],
                end_velocities[0 .. count * dof_count],
                &.{},
                discount,
                shares,
                &adjoint,
                choices_bar[0 .. count * width],
                .{
                    .positions = start_numbers[0..dof_count],
                    .velocities = start_numbers[dof_count..][0..dof_count],
                    .given_before = start_numbers[2 * dof_count ..][0..width],
                    .applied_before = start_numbers[2 * dof_count + width ..][0..width],
                },
            );
            for (0..count) |step| {
                const row: usize = window.rowOf(first + step, character);
                const walked: []const f32 = window.gradients[row * width ..][0..width];
                try expect(eql(f32, choices_bar[step * width ..][0..width], walked));
            }
        }
    }
    // The records: a first decision taken again from its start is the record the fleet's step wrote.
    var replayed: robot_track.DecisionRecord = try .init(gpa, m, width, fleet.options.decide_every);
    defer replayed.deinit(gpa);
    var tracking: robot_track.TrackingAdjointScratch = try .init(gpa, m);
    defer tracking.deinit(gpa);
    const no_action: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(no_action);
    @memset(no_action, 0);
    const position_bar: []f32 = start_numbers[0..dof_count];
    const velocity_bar: []f32 = start_numbers[dof_count..][0..dof_count];
    for (0..character_count) |character| {
        const row: usize = window.rowOf(0, character);
        const stepped: *const robot_track.DecisionRecord = &window.records[row];
        starts[character].restore(&fleet.data[character]);
        @memcpy(fleet.applied_actions[character * width ..][0..width], start_applied[character * width ..][0..width]);
        fleet.placePlayhead(character, start_clocks[character].head);
        fleet.placements[character] = start_clocks[character].placement;
        fleet.blends[character] = start_clocks[character].blend;
        try fleet.decideRecorded(character, stepped.chosen, no_action, shares, &replayed);
        try expect(eql(f32, stepped.numbers, replayed.numbers));
        try expectEqual(stepped.frame_time, replayed.frame_time);
        for (stepped.steps, replayed.steps) |stepped_step, replayed_step| {
            const rows: u32 = stepped_step.row_count;
            try expectEqual(rows, replayed_step.row_count);
            try expect(eql(bool, stepped_step.active_rows[0..rows], replayed_step.active_rows[0..rows]));
        }
        const tracked: f32 = fleet.trackingGradient(character, &tracking, position_bar, velocity_bar);
        try expectEqual(window.tracking[row], tracked);
        try expect(eql(f32, window.tracking_positions[row * dof_count ..][0..dof_count], position_bar));
        try expect(eql(f32, window.tracking_velocities[row * dof_count ..][0..dof_count], velocity_bar));
        const fallen: f32 = fleet.softTerminationGradient(character, &tracking, position_bar, velocity_bar);
        try expectEqual(window.termination[row], fallen);
        try expect(eql(f32, window.termination_positions[row * dof_count ..][0..dof_count], position_bar));
        try expect(eql(f32, window.termination_velocities[row * dof_count ..][0..dof_count], velocity_bar));
        // The character tracks: SuperMimic's total above half of its 5, its fall far off.
        try expect(tracked > 2.5);
        try expect(fallen < 0.01);
    }
    // The targets: the policy alone - half the choice the fleet took - moved up the choice's gradient at the rate; a
    // root mean square of the step from the policy alone, none further than sqrt(2 x decisions) x 3 steps.
    const statistics: gradient.Statistics = window.makeTargets();
    try expect(statistics.target_rate > 0);
    try expectEqual(@as(u32, character_count), statistics.episodes_ended);
    var distance_squares: f64 = 0;
    var furthest: f32 = 0;
    for (window.records, 0..) |record, row| {
        const targets: []const f32 = window.targets[row * width ..][0..width];
        const kept_alone: []const f32 = window.policy_alone[row * width ..][0..width];
        const slopes: []const f32 = window.gradients[row * width ..][0..width];
        var squares: f32 = 0;
        for (targets, kept_alone, record.chosen, slopes) |target, alone, choice, slope| {
            try expectEqual(alone_share * choice, alone);
            try expectApproxEqAbs(alone + statistics.target_rate * slope, target, 1.0e-6);
            squares += (target - alone) * (target - alone);
        }
        distance_squares += squares;
        furthest = @max(furthest, @sqrt(squares));
    }
    const row_count: f64 = @floatFromInt(window.rowCount());
    const root_mean_square: f32 = @floatCast(@sqrt(distance_squares / row_count));
    const step_asked: f32 = window_options.target_step;
    try expectApproxEqRel(step_asked, root_mean_square, 1.0e-4);
    const furthest_bound: f32 = @sqrt(2.0 * _f32(decision_count)) * window_options.clip_ratio * step_asked;
    try expect(furthest <= furthest_bound * 1.0001);
    report.print("\n  N4a window: {d} choices clipped of {d}, their targets at most {d:.4} away (step {d:.3})", .{
        statistics.clipped,
        window.rowCount(),
        furthest,
        step_asked,
    });
    // D6's TARGETS FOR A CRITIC (`gradient.Window.valueTargets`): each character's window is a piece of three
    // decisions that ended with its episode, then a piece of one that ends with the window. With made-up values of
    // every decision's start and of each character's state where the window ends, each piece's targets are
    // `pieceValueTargets`' over that piece's own numbers - the first ending on the constant (`aliveValue`: 0 here,
    // the objective without survival), the second on the character's value at the window's end.
    const lambda: f32 = 0.7;
    const value_numbers: []f32 = try gpa.alloc(f32, 2 * window.rowCount() + character_count + 3 * decision_count);
    defer gpa.free(value_numbers);
    const start_values: []f32 = value_numbers[0..window.rowCount()];
    const value_targets: []f32 = value_numbers[window.rowCount()..][0..window.rowCount()];
    const end_values: []f32 = value_numbers[2 * window.rowCount() ..][0..character_count];
    const value_piece_numbers: []f32 = value_numbers[2 * window.rowCount() + character_count ..];
    for (start_values, 0..) |*value, row| {
        value.* = 10.0 + _f32(row);
    }
    for (end_values, 0..) |*value, character| {
        value.* = 50.0 + _f32(character);
    }
    window.valueTargets(start_values, end_values, lambda, value_targets);
    const constant_end: f32 = window.aliveValue();
    const piece_tracking: []f32 = value_piece_numbers[0..decision_count];
    const piece_after: []f32 = value_piece_numbers[decision_count..][0..decision_count];
    const piece_expected: []f32 = value_piece_numbers[2 * decision_count ..][0..decision_count];
    const no_terminations: [decision_count]f32 = @splat(0);
    for (0..character_count) |character| {
        for (0..episode_cap) |decision| {
            piece_tracking[decision] = window.tracking[window.rowOf(decision, character)];
            const is_last: bool = decision + 1 == episode_cap;
            piece_after[decision] = if (is_last) constant_end else start_values[window.rowOf(decision + 1, character)];
        }
        gradient.pieceValueTargets(
            piece_tracking[0..episode_cap],
            no_terminations[0..episode_cap],
            piece_after[0..episode_cap],
            constant_end,
            discount,
            lambda,
            piece_expected[0..episode_cap],
        );
        for (0..episode_cap) |decision| {
            try expectEqual(piece_expected[decision], value_targets[window.rowOf(decision, character)]);
        }
        const last_row: usize = window.rowOf(decision_count - 1, character);
        const last_piece_target: f32 = window.tracking[last_row] + discount * end_values[character];
        try expectApproxEqRel(last_piece_target, value_targets[last_row], 1.0e-6);
    }
    // F1 (robotgpu_plan.md v9): A DEVIATION END KEPT AS A TERMINATION is valued 0, where an episode cut by its cap is
    // valued at the window's constant of being alive - here not 0, the objective counting survival. Character 0's
    // first piece read both ways: its last target differs by the constant at the discount and that decision's
    // survival - and no other target, but the piece's earlier ones through it (lambda), moves.
    window.options.counts_survival = true;
    const alive_end: f32 = window.aliveValue();
    try expect(alive_end > 0);
    window.valueTargets(start_values, end_values, lambda, value_targets);
    const cut_targets: []f32 = try gpa.dupe(f32, value_targets);
    defer gpa.free(cut_targets);
    const piece_end_row: usize = window.rowOf(episode_cap - 1, 0);
    window.deviated[piece_end_row] = true;
    window.valueTargets(start_values, end_values, lambda, value_targets);
    const survival_after: f32 = 1.0 - window.termination[piece_end_row];
    const expected_gap: f32 = discount * survival_after * alive_end;
    try expect(expected_gap > 0);
    try expectApproxEqRel(expected_gap, cut_targets[piece_end_row] - value_targets[piece_end_row], 1.0e-5);
    for (cut_targets, value_targets, 0..) |cut, deviated, row| {
        const is_first_piece_of_zero: bool = row % character_count == 0 and row / character_count < episode_cap;
        if (!is_first_piece_of_zero) {
            try expectEqual(cut, deviated);
        }
    }
}

/// A VALUE LINEAR IN THE WINDOW's END STATE (D6's check of `gradient.EndValues`): `value` where the positions are
/// `reference_positions` and the velocities zero, moving by `position_slopes` along the positions' tangents away from
/// them and by `velocity_slopes` with the velocities - a critic a test can write down, its gradient known exactly.
/// `tangent` is scratch, nv.
const LinearEndValue = struct {
    value: f32,
    reference_positions: []const f32,
    position_slopes: []const f32,
    velocity_slopes: []const f32,
    tangent: []f32,

    fn at(end: LinearEndValue, m: *const rbt.Model, d: *const rbt.Data) f32 {
        rbt.differentiatePos(m, end.tangent, end.reference_positions, d.joint_positions, 1.0);
        var total: f32 = end.value;
        for (end.position_slopes, end.tangent) |slope, moved| {
            total += slope * moved;
        }
        for (end.velocity_slopes, d.joint_velocities) |slope, velocity| {
            total += slope * velocity;
        }
        return total;
    }
};

/// A WINDOW's OBJECTIVE WITH SURVIVAL, PAIRED (N4a's check of `gradient.Window.backward`): character 0 put back where
/// the window began, its decisions taken again from the choices asked (`decideRecorded`), each on a record of the
/// probe's own, and the objective returned - SuperMimic's equation 1 written out: each decision's tracking,
/// discounted, counted at the survival up to it, and `alive_value`, discounted past the last decision, at the
/// survival past it. A decision whose steps meet the floor is refused: the test is of a character in flight.
const SurvivalProbe = struct {
    fleet: *robot_track.Fleet,
    start: *const rbt.State,
    start_clock: rbt.ReferenceClock,
    start_applied: []const f32,
    no_action: []const f32,
    shares: robot_track.DecisionShares,
    discount: f32,
    alive_value: f32,
    records: []robot_track.DecisionRecord,
    tracking: *robot_track.TrackingAdjointScratch,
    position_scratch: []f32,
    velocity_scratch: []f32,
    /// A critic's value at the window's end in place of `alive_value`, where given (`LinearEndValue`).
    end_value: ?LinearEndValue = null,

    fn objective(probe: *const SurvivalProbe, choices: []const f32) !f32 {
        const fleet: *robot_track.Fleet = probe.fleet;
        const width: usize = fleet.action_width;
        probe.start.restore(&fleet.data[0]);
        @memcpy(fleet.applied_actions[0..width], probe.start_applied);
        fleet.placePlayhead(0, probe.start_clock.head);
        fleet.placements[0] = probe.start_clock.placement;
        fleet.blends[0] = probe.start_clock.blend;
        var total: f32 = 0;
        var alive: f32 = 1;
        var given_last: []const f32 = probe.no_action;
        for (probe.records, 0..) |*record, decision| {
            try fleet.decideRecorded(0, choices[decision * width ..][0..width], given_last, probe.shares, record);
            for (record.steps) |step_record| {
                try expectEqual(@as(u32, 0), step_record.row_count);
            }
            const positions: []f32 = probe.position_scratch;
            const velocities: []f32 = probe.velocity_scratch;
            const tracked: f32 = fleet.trackingGradient(0, probe.tracking, positions, velocities);
            const fallen: f32 = fleet.softTerminationGradient(0, probe.tracking, positions, velocities);
            total += alive * pow(probe.discount, _f32(decision)) * tracked;
            alive *= 1.0 - fallen;
            given_last = record.given;
        }
        const value: f32 = if (probe.end_value) |end| end.at(fleet.m, &fleet.data[0]) else probe.alive_value;
        total += alive * pow(probe.discount, _f32(probe.records.len)) * value;
        return total;
    }
};

/// THE SLOPES OF A WINDOW's OBJECTIVE ALONG RANDOM DIRECTIONS IN EVERY CHOICE AT ONCE (N4a's survival test, and D6's
/// value at the end): each direction a unit one drawn from `random`; the gradients' slope along it, and the objective's
/// central differences along it (`SurvivalProbe`), extrapolated from h and 3h as N2's.
const SurvivalSlopes = struct {
    choices: []const f32,
    direction: []f32,
    moved_choices: []f32,
    step_size: f32,

    fn measure(
        slopes: SurvivalSlopes,
        probe: *const SurvivalProbe,
        gradients: []const f32,
        random: Random,
        exacts: []f32,
        differences: []f32,
    ) !void {
        for (exacts, differences) |*exact, *difference| {
            var square_sum: f32 = 0;
            for (slopes.direction) |*component| {
                component.* = random.floatNorm(f32);
                square_sum += component.* * component.*;
            }
            exact.* = 0;
            for (slopes.direction, gradients) |*component, slope| {
                component.* /= @sqrt(square_sum);
                exact.* += component.* * slope;
            }
            var central: [2]f32 = undefined;
            for (&central, [2]f32{ slopes.step_size, 3.0 * slopes.step_size }) |*one, size| {
                var sides: [2]f32 = undefined;
                for (&sides, [2]f32{ 1.0, -1.0 }) |*side, sign| {
                    for (slopes.moved_choices, slopes.choices, slopes.direction) |*moved, choice, component| {
                        moved.* = choice + sign * size * component;
                    }
                    side.* = try probe.objective(slopes.moved_choices);
                }
                one.* = (sides[0] - sides[1]) / (2.0 * size);
            }
            difference.* = (9.0 * central[0] - central[1]) / 8.0;
        }
    }
};

test "robot_geno: a window's objective with survival - its slope in the choices is its gradient (N4a)" {
    // Geno lifted 0.29 m off the dance's floor - just past SuperMimic's fall height (0.262 m for Geno), so its soft
    // termination starts above a half and comes down through it as it drops: every survival weight and every
    // termination's gradient is at work - and in flight, where no contact row appears or leaves, so the differences
    // are of a smooth function.
    // Three decisions of random choices, kept in a window as one character's records (`decideRecorded`); the window's
    // backward gives the gradient of
    //
    //     J = sum_k c_k discount^k T_k + alive x discount^3 x V
    //
    // c_k the survival up to decision k, V the constant a character alive at the end is credited (`aliveValue`, held
    // at the unperturbed window's through the differences). Against central differences of the decisions taken again
    // (`SurvivalProbe`), along random directions in every choice at once, extrapolated from h and 3h as N2's.
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    m.opt.constraint_inertia = .reference_pose;
    m.opt.solver.max_iterations = 100;
    m.opt.solver.line_search_iterations = 50;
    m.opt.solver.tolerance = 1.0e-10;
    var task_options: robot_track.Task = .{};
    task_options.gains.max_acceleration = 1.0e6;
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        .decide_every = 2,
        .limb_stiffness = true,
        .action_filter = 0.8,
        .stiffness_filter = 0.6,
        .task = task_options,
    });
    defer fleet.deinit();
    fleet.startAt(0, 0, 120);
    const d: *rbt.Data = &fleet.data[0];
    const lift_metres: f32 = 0.29;
    d.joint_positions[2] += lift_metres;
    d.stage = .stale;
    rbt.forward(m, d);
    const width: usize = fleet.action_width;
    const dof_count: usize = m.dof_count;
    const decision_count: u32 = 3;
    const discount: f32 = 0.983;
    const shares: robot_track.DecisionShares = .{ .offsets = 0.25, .stiffnesses = 0.5 };
    var start: rbt.State = try .init(gpa, m);
    defer start.deinit();
    start.save(d);
    const start_clock: rbt.ReferenceClock = fleet.clockOf(0);
    const start_applied: []f32 = try gpa.dupe(f32, fleet.applied_actions[0..width]);
    defer gpa.free(start_applied);
    const window_sizes: gradient.Sizes = .{
        .characters = 1,
        .action_width = width,
        .condition_width = 0,
        .physics_steps = fleet.options.decide_every,
        .tasks = 1,
    };
    const window_options: gradient.Options = .{ .decisions = decision_count, .discount = discount };
    var window: gradient.Window = try .init(gpa, m, window_sizes, window_options);
    defer window.deinit();
    var prng: Random.DefaultPrng = .init(101);
    const random: Random = prng.random();
    const choice_count: usize = decision_count * width;
    // The choices, the choices moved, a direction; a zero action; two scratch rows of nv.
    const numbers: []f32 = try gpa.alloc(f32, 3 * choice_count + width + 2 * dof_count);
    defer gpa.free(numbers);
    const choices: []f32 = numbers[0..choice_count];
    const moved_choices: []f32 = numbers[choice_count..][0..choice_count];
    const direction: []f32 = numbers[2 * choice_count ..][0..choice_count];
    const no_action: []f32 = numbers[3 * choice_count ..][0..width];
    const position_scratch: []f32 = numbers[3 * choice_count + width ..][0..dof_count];
    const velocity_scratch: []f32 = numbers[3 * choice_count + width + dof_count ..][0..dof_count];
    @memset(no_action, 0);
    const drawer: WindowGiven = .{
        .given = &.{},
        .width = width,
        .joint_numbers = rbt.actionSize(m),
        .shares = shares,
    };
    for (0..decision_count) |decision| {
        drawer.draw(random, choices[decision * width ..][0..width]);
    }
    var tracking: robot_track.TrackingAdjointScratch = try .init(gpa, m);
    defer tracking.deinit(gpa);
    // The unperturbed window, kept as the fleet's step keeps one: each record, each end's tracking and soft
    // termination with their gradients.
    window.begin();
    var given_last: []const f32 = no_action;
    var unperturbed_objective: f32 = 0;
    var alive: f32 = 1;
    var terminations_at_work: u32 = 0;
    for (0..decision_count) |decision| {
        const row: usize = window.rowOf(decision, 0);
        const record: *robot_track.DecisionRecord = &window.records[row];
        try fleet.decideRecorded(0, choices[decision * width ..][0..width], given_last, shares, record);
        const tracking_positions: []f32 = window.tracking_positions[row * dof_count ..][0..dof_count];
        const tracking_velocities: []f32 = window.tracking_velocities[row * dof_count ..][0..dof_count];
        const termination_positions: []f32 = window.termination_positions[row * dof_count ..][0..dof_count];
        const termination_velocities: []f32 = window.termination_velocities[row * dof_count ..][0..dof_count];
        const tracked: f32 = fleet.trackingGradient(0, &tracking, tracking_positions, tracking_velocities);
        const fallen: f32 = fleet.softTerminationGradient(0, &tracking, termination_positions, termination_velocities);
        window.tracking[row] = tracked;
        window.termination[row] = fallen;
        window.keepEnds(decision, &.{false});
        unperturbed_objective += alive * pow(discount, _f32(decision)) * tracked;
        alive *= 1.0 - fallen;
        terminations_at_work += @intFromBool(fallen > 0.02 and fallen < 0.98);
        report.print("\n  N4a survival: decision {d} tracks {d:.3}, soft termination {d:.4}", .{
            decision,
            tracked,
            fallen,
        });
        given_last = record.given;
    }
    // The fall is at work at two decisions or more: the test is not of a character that tracks.
    try expect(terminations_at_work >= 2);
    try window.backward(fleet, shares, null);
    const alive_value: f32 = window.aliveValue();
    try expect(alive_value > 0);
    unperturbed_objective += alive * pow(discount, _f32(decision_count)) * alive_value;
    var probe_records: [decision_count]robot_track.DecisionRecord = undefined;
    var records_made: usize = 0;
    defer {
        for (probe_records[0..records_made]) |*record| {
            record.deinit(gpa);
        }
    }
    for (&probe_records) |*record| {
        record.* = try robot_track.DecisionRecord.init(gpa, m, width, fleet.options.decide_every);
        records_made += 1;
    }
    const probe: SurvivalProbe = .{
        .fleet = fleet,
        .start = &start,
        .start_clock = start_clock,
        .start_applied = start_applied,
        .no_action = no_action,
        .shares = shares,
        .discount = discount,
        .alive_value = alive_value,
        .records = &probe_records,
        .tracking = &tracking,
        .position_scratch = position_scratch,
        .velocity_scratch = velocity_scratch,
    };
    // The window taken again unperturbed gives the objective it gave.
    try expectEqual(unperturbed_objective, try probe.objective(choices));
    // THE STEP, ten times N2's. The fall's sigmoid is 0.021 m wide and what is lost past it is some 150, so a metre of
    // root height moves the objective by about 1800 - and an f32 root height near 1.2 m resolves 1.2e-7 m, 2e-4 of
    // objective. A unit direction over the 225 choices moves the root some 1e-4 m a unit: at N2's step of 1e-2 the
    // difference would be of a dozen such grains (measured: 2% and 8% off); at 1e-1 it is of a hundred and more, and
    // each choice still moves by under 0.03.
    const directions_each: usize = 2;
    const step_size: f32 = 1.0e-1;
    var exacts: [directions_each]f32 = undefined;
    var differences: [directions_each]f32 = undefined;
    const slopes: SurvivalSlopes = .{
        .choices = choices,
        .direction = direction,
        .moved_choices = moved_choices,
        .step_size = step_size,
    };
    try slopes.measure(&probe, window.gradients, random, &exacts, &differences);
    var largest: f32 = 0;
    for (differences) |value| {
        largest = @max(largest, @abs(value));
    }
    report.print("\n  N4a survival: exact {d:.5} {d:.5}, differences {d:.5} {d:.5}; objective {d:.4}, alive {d:.3}", .{
        exacts[0],
        exacts[1],
        differences[0],
        differences[1],
        unperturbed_objective,
        alive_value,
    });
    const bar: f32 = 5.0e-3;
    try expect(largest > 1.0e-3);
    for (exacts, differences) |exact, difference| {
        try expect(@abs(difference - exact) <= bar * largest);
    }
    // D6: A CRITIC's VALUE AT THE END. The same window valued where it ends by a value linear in the end state
    // (`LinearEndValue`), its gradient handed to the backward with it (`gradient.EndValues`) - against the objective
    // taken again with that value: the value's own gradient flows back through the three decisions from the last
    // one's end, counted at the survival past it. The slopes are sized so the value's share of the objective's slope
    // is of the tracking's order.
    _ = try probe.objective(choices);
    const end_data: *const rbt.Data = &fleet.data[0];
    const end_numbers: []f32 = try gpa.alloc(f32, 3 * dof_count + m.coordinate_count);
    defer gpa.free(end_numbers);
    const position_slopes: []f32 = end_numbers[0..dof_count];
    const velocity_slopes: []f32 = end_numbers[dof_count..][0..dof_count];
    const end_tangent: []f32 = end_numbers[2 * dof_count ..][0..dof_count];
    const end_positions: []f32 = end_numbers[3 * dof_count ..][0..m.coordinate_count];
    @memcpy(end_positions, end_data.joint_positions);
    for (position_slopes, velocity_slopes) |*position_slope, *velocity_slope| {
        position_slope.* = 20.0 * random.floatNorm(f32);
        velocity_slope.* = 2.0 * random.floatNorm(f32);
    }
    const linear: LinearEndValue = .{
        .value = alive_value,
        .reference_positions = end_positions,
        .position_slopes = position_slopes,
        .velocity_slopes = velocity_slopes,
        .tangent = end_tangent,
    };
    const end_value = [1]f32{linear.at(m, end_data)};
    try window.backward(fleet, shares, .{
        .values = &end_value,
        .positions = position_slopes,
        .velocities = velocity_slopes,
    });
    var valued_probe: SurvivalProbe = probe;
    valued_probe.end_value = linear;
    var valued_exacts: [directions_each]f32 = undefined;
    var valued_differences: [directions_each]f32 = undefined;
    try slopes.measure(&valued_probe, window.gradients, random, &valued_exacts, &valued_differences);
    var valued_largest: f32 = 0;
    for (valued_differences) |value| {
        valued_largest = @max(valued_largest, @abs(value));
    }
    report.print("\n  D6 a value at the end: exact {d:.5} {d:.5}, differences {d:.5} {d:.5}; the value {d:.3}\n", .{
        valued_exacts[0],
        valued_exacts[1],
        valued_differences[0],
        valued_differences[1],
        end_value[0],
    });
    try expect(valued_largest > 1.0e-3);
    for (valued_exacts, valued_differences) |exact, difference| {
        try expect(@abs(difference - exact) <= bar * valued_largest);
    }
}

test "robot_geno: a window commanded by pose - its objective's slope in the choices is its gradient (A2.3)" {
    // N4a's survival test - Geno lifted 0.29 m off the dance's floor, three decisions in flight, the soft termination
    // at work - with the fleet COMMANDED BY POSE (DF2): each joint's numbers a place in its range, the start's given
    // action the start pose's own command (`rbt.poseCommandsOf`, as `startEpisodeAt` sets it) and every choice drawn
    // round it. Run 24 trained away from its reference (robotgpu_plan.md v8's 2.2): before any other reading, does
    // the window's backward give the gradient of the objective the probe takes again - central differences along
    // random directions in every choice at once, N4a's bar?
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    m.opt.constraint_inertia = .reference_pose;
    m.opt.solver.max_iterations = 100;
    m.opt.solver.line_search_iterations = 50;
    m.opt.solver.tolerance = 1.0e-10;
    var task_options: robot_track.Task = .{};
    task_options.gains.max_acceleration = 1.0e6;
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        .decide_every = 2,
        .limb_stiffness = true,
        .action_filter = 0.8,
        .stiffness_filter = 0.6,
        .command = .pose,
        .task = task_options,
    });
    defer fleet.deinit();
    fleet.startAt(0, 0, 120);
    const d: *rbt.Data = &fleet.data[0];
    const lift_metres: f32 = 0.29;
    d.joint_positions[2] += lift_metres;
    d.stage = .stale;
    rbt.forward(m, d);
    const width: usize = fleet.action_width;
    const joint_numbers: usize = rbt.actionSize(m);
    const dof_count: usize = m.dof_count;
    const decision_count: u32 = 3;
    const discount: f32 = 0.983;
    const shares: robot_track.DecisionShares = .{ .offsets = 0.25, .stiffnesses = 0.5 };
    var start: rbt.State = try .init(gpa, m);
    defer start.deinit();
    start.save(d);
    const start_clock: rbt.ReferenceClock = fleet.clockOf(0);
    const start_applied: []f32 = try gpa.dupe(f32, fleet.applied_actions[0..width]);
    defer gpa.free(start_applied);
    const window_sizes: gradient.Sizes = .{
        .characters = 1,
        .action_width = width,
        .condition_width = 0,
        .physics_steps = fleet.options.decide_every,
        .tasks = 1,
    };
    const window_options: gradient.Options = .{ .decisions = decision_count, .discount = discount };
    var window: gradient.Window = try .init(gpa, m, window_sizes, window_options);
    defer window.deinit();
    var prng: Random.DefaultPrng = .init(101);
    const random: Random = prng.random();
    const choice_count: usize = decision_count * width;
    const numbers: []f32 = try gpa.alloc(f32, 3 * choice_count + width + 2 * dof_count);
    defer gpa.free(numbers);
    const choices: []f32 = numbers[0..choice_count];
    const moved_choices: []f32 = numbers[choice_count..][0..choice_count];
    const direction: []f32 = numbers[2 * choice_count ..][0..choice_count];
    const start_command: []f32 = numbers[3 * choice_count ..][0..width];
    const position_scratch: []f32 = numbers[3 * choice_count + width ..][0..dof_count];
    const velocity_scratch: []f32 = numbers[3 * choice_count + width + dof_count ..][0..dof_count];
    // The action given before the window: the start pose's own command, the stiffnesses at zero - what the fleet's
    // start applied (`startEpisodeAt`). Each choice drawn round it: the joints' numbers 0.1 a unit off it, the
    // stiffnesses as N2's draw them.
    @memcpy(start_command, start_applied);
    for (0..decision_count) |decision| {
        const choice: []f32 = choices[decision * width ..][0..width];
        for (choice, start_command, 0..) |*number, commanded, index| {
            const is_joint_number: bool = index < joint_numbers;
            number.* = if (is_joint_number) commanded + 0.1 * random.floatNorm(f32) else 0.3 * random.floatNorm(f32);
        }
    }
    var tracking: robot_track.TrackingAdjointScratch = try .init(gpa, m);
    defer tracking.deinit(gpa);
    window.begin();
    var given_last: []const f32 = start_command;
    var unperturbed_objective: f32 = 0;
    var alive: f32 = 1;
    var terminations_at_work: u32 = 0;
    for (0..decision_count) |decision| {
        const row: usize = window.rowOf(decision, 0);
        const record: *robot_track.DecisionRecord = &window.records[row];
        try fleet.decideRecorded(0, choices[decision * width ..][0..width], given_last, shares, record);
        const tracking_positions: []f32 = window.tracking_positions[row * dof_count ..][0..dof_count];
        const tracking_velocities: []f32 = window.tracking_velocities[row * dof_count ..][0..dof_count];
        const termination_positions: []f32 = window.termination_positions[row * dof_count ..][0..dof_count];
        const termination_velocities: []f32 = window.termination_velocities[row * dof_count ..][0..dof_count];
        const tracked: f32 = fleet.trackingGradient(0, &tracking, tracking_positions, tracking_velocities);
        const fallen: f32 = fleet.softTerminationGradient(0, &tracking, termination_positions, termination_velocities);
        window.tracking[row] = tracked;
        window.termination[row] = fallen;
        window.keepEnds(decision, &.{false});
        unperturbed_objective += alive * pow(discount, _f32(decision)) * tracked;
        alive *= 1.0 - fallen;
        terminations_at_work += @intFromBool(fallen > 0.02 and fallen < 0.98);
        given_last = record.given;
    }
    try expect(terminations_at_work >= 2);
    try window.backward(fleet, shares, null);
    const alive_value: f32 = window.aliveValue();
    unperturbed_objective += alive * pow(discount, _f32(decision_count)) * alive_value;
    var probe_records: [decision_count]robot_track.DecisionRecord = undefined;
    var records_made: usize = 0;
    defer {
        for (probe_records[0..records_made]) |*record| {
            record.deinit(gpa);
        }
    }
    for (&probe_records) |*record| {
        record.* = try robot_track.DecisionRecord.init(gpa, m, width, fleet.options.decide_every);
        records_made += 1;
    }
    const probe: SurvivalProbe = .{
        .fleet = fleet,
        .start = &start,
        .start_clock = start_clock,
        .start_applied = start_applied,
        .no_action = start_command,
        .shares = shares,
        .discount = discount,
        .alive_value = alive_value,
        .records = &probe_records,
        .tracking = &tracking,
        .position_scratch = position_scratch,
        .velocity_scratch = velocity_scratch,
    };
    try expectEqual(unperturbed_objective, try probe.objective(choices));
    const directions_each: usize = 2;
    const step_size: f32 = 1.0e-1;
    var exacts: [directions_each]f32 = undefined;
    var differences: [directions_each]f32 = undefined;
    const slopes: SurvivalSlopes = .{
        .choices = choices,
        .direction = direction,
        .moved_choices = moved_choices,
        .step_size = step_size,
    };
    try slopes.measure(&probe, window.gradients, random, &exacts, &differences);
    var largest: f32 = 0;
    for (differences) |value| {
        largest = @max(largest, @abs(value));
    }
    report.print("\n  A2.3 pose window: exact {d:.5} {d:.5}, differences {d:.5} {d:.5}; objective {d:.4}", .{
        exacts[0],
        exacts[1],
        differences[0],
        differences[1],
        unperturbed_objective,
    });
    const bar: f32 = 5.0e-3;
    try expect(largest > 1.0e-3);
    for (exacts, differences) |exact, difference| {
        try expect(@abs(difference - exact) <= bar * largest);
    }
}

test "robot_geno: the reward's joint-limit penalty in the tracking - its own value, its slope by differences (D16)" {
    // Geno at the dance's frame 120 with every boxed ball turned 1.6 rad about its first axis - past its box: the
    // tracking a window measures with the penalty counted (`robot_track.StepRecording.counts_joint_limit`) is the
    // tracking alone plus the reward's own penalty, read from the joints' coordinates
    // (`rbt.superMimicJointLimitExcess`) where the code reads the bodies; the velocities' gradient is the tracking's to
    // the bit; and the positions' gradients differ by the penalty's slope - central differences of the reward's
    // penalty along random directions in the positions' tangents (`rbt.integratePos`).
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    const fleet: *robot_track.Fleet = try .init(gpa, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        .decide_every = 2,
        .limb_stiffness = true,
    });
    defer fleet.deinit();
    fleet.startAt(0, 0, 120);
    const d: *rbt.Data = &fleet.data[0];
    const dof_count: usize = m.dof_count;
    const numbers: []f32 = try gpa.alloc(f32, 6 * dof_count + m.coordinate_count);
    defer gpa.free(numbers);
    const turn: []f32 = numbers[0..dof_count];
    const alone_positions: []f32 = numbers[dof_count..][0..dof_count];
    const alone_velocities: []f32 = numbers[2 * dof_count ..][0..dof_count];
    const counted_positions: []f32 = numbers[3 * dof_count ..][0..dof_count];
    const counted_velocities: []f32 = numbers[4 * dof_count ..][0..dof_count];
    const direction: []f32 = numbers[5 * dof_count ..][0..dof_count];
    const moved: []f32 = numbers[6 * dof_count ..][0..m.coordinate_count];
    @memset(turn, 0);
    var boxed_balls: u32 = 0;
    for (fleet.rotation_boxes, 0..) |maybe_box, joint| {
        const is_boxed_ball: bool = maybe_box != null and m.joint_type[joint] == .ball;
        if (is_boxed_ball) {
            turn[m.joint_first_dof[joint]] = 1.6;
            boxed_balls += 1;
        }
    }
    try expect(boxed_balls > 4);
    rbt.integratePos(m, d.joint_positions, turn, 1.0);
    d.stage = .stale;
    rbt.forward(m, d);
    var tracking: robot_track.TrackingAdjointScratch = try .init(gpa, m);
    defer tracking.deinit(gpa);
    const alone: f32 = fleet.trackingGradientCounting(0, &tracking, false, alone_positions, alone_velocities);
    const counted: f32 = fleet.trackingGradientCounting(0, &tracking, true, counted_positions, counted_velocities);
    const scales: robot_track.SuperMimicScales = fleet.options.task.super_mimic;
    const boxes: []const ?rbt.RotationBox = fleet.rotation_boxes;
    const share: f32 = scales.soft_limit_share;
    const excess: f32 = rbt.superMimicJointLimitExcess(m, boxes, d.joint_positions, share);
    try expect(excess > 0.5);
    const penalty: f32 = scales.joint_limit_weight * excess;
    try expectApproxEqAbs(penalty, counted - alone, 1.0e-3 * @abs(penalty));
    try expect(eql(f32, alone_velocities, counted_velocities));
    var prng: Random.DefaultPrng = .init(16);
    const random: Random = prng.random();
    const step_size: f32 = 1.0e-3;
    var largest: f32 = 0;
    for (0..4) |_| {
        for (direction) |*number| {
            number.* = random.floatNorm(f32);
        }
        @memcpy(moved, d.joint_positions);
        rbt.integratePos(m, moved, direction, step_size);
        const ahead: f32 = scales.joint_limit_weight * rbt.superMimicJointLimitExcess(m, boxes, moved, share);
        @memcpy(moved, d.joint_positions);
        rbt.integratePos(m, moved, direction, -step_size);
        const behind: f32 = scales.joint_limit_weight * rbt.superMimicJointLimitExcess(m, boxes, moved, share);
        const difference: f32 = (ahead - behind) / (2.0 * step_size);
        var exact: f32 = 0;
        for (direction, counted_positions, alone_positions) |along, with_limit, without| {
            exact += along * (with_limit - without);
        }
        try expectApproxEqAbs(difference, exact, 2.0e-2 * @max(@abs(difference), 1.0));
        largest = @max(largest, @abs(exact));
    }
    // The slopes are not near zero: the comparison had something to find.
    try expect(largest > 0.5);
}

test "robot_geno: the get-up take's lies by its root agree with its lies by its bodies' places alone (B562)" {
    // The whole fall-and-get-up on Geno, frame by frame. Where the body lies - its head at most the returns' probe's
    // share of its highest (`robot_track.ReturnProbe.lying_share`), as the probe's lying frames - its lie read two
    // ways: from the root's rotation and the task's facing at rest (`robot_track.clipLies`, what the report counts
    // by), and from the bodies' places alone, no facing assumed - the front the spine (the hips to Spine3) crossed
    // with the shoulders' line (left to right), its vertical part against a half as `robot_track.lieOf` reads it.
    // Standing, Geno facing -y with z up, that cross is up x right = z x -x = -y, the facing; lying on the back it
    // points up. The two must agree at every lying frame but those at a lie's edge - a front within 0.1 of the half,
    // where two readings a few degrees apart may part.
    const gpa: Allocator = testing_allocator;
    const task: *GenoTask = try GenoTask.init(gpa, .getup);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    const clip: *const dance.Clip = &task.clip;
    const lies: []robot_track.Lie = try robot_track.clipLies(gpa, m, clip, tracking_task.rest_facing);
    defer gpa.free(lies);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    const hips: u32 = task.imported.bodyIndex("Hips").?;
    const chest: u32 = task.imported.bodyIndex("Spine3").?;
    const left_shoulder: u32 = task.imported.bodyIndex("LeftShoulder").?;
    const right_shoulder: u32 = task.imported.bodyIndex("RightShoulder").?;
    const head: u32 = task.imported.bodyIndex("Head").?;
    // Each frame posed: the head's height, and the front's vertical part by the bodies' places.
    const per_frame: []f32 = try gpa.alloc(f32, 2 * clip.frame_count);
    defer gpa.free(per_frame);
    const head_heights: []f32 = per_frame[0..clip.frame_count];
    const fronts_up: []f32 = per_frame[clip.frame_count..];
    var highest_head: f32 = 0;
    for (head_heights, fronts_up, 0..) |*head_height, *front_up, frame| {
        @memcpy(data.joint_positions, clip.targets[frame * clip.nq ..][0..clip.nq]);
        rbt.kinematics(m, &data);
        head_height.* = data.body_positions[head][2];
        highest_head = @max(highest_head, head_height.*);
        const spine: Vec = normalize3(data.body_positions[chest] - data.body_positions[hips]);
        const shoulders: Vec = normalize3(data.body_positions[right_shoulder] - data.body_positions[left_shoulder]);
        const front: Vec = normalize3(cross(spine, shoulders));
        front_up.* = front[2];
    }
    const lying_height: f32 = (robot_track.ReturnProbe{}).lying_share * highest_head;
    const steep: f32 = 0.5;
    const edge: f32 = 0.1;
    var lying_frames: usize = 0;
    var at_edge: usize = 0;
    var parted: usize = 0;
    var by_lie: std.EnumArray(robot_track.Lie, usize) = .initFill(0);
    for (head_heights, fronts_up, lies) |head_height, front_up, lie| {
        if (head_height > lying_height) {
            continue;
        }
        lying_frames += 1;
        by_lie.getPtr(lie).* += 1;
        const by_places: robot_track.Lie = if (front_up > steep)
            .face_up
        else if (front_up < -steep)
            .face_down
        else
            .on_a_side;
        if (by_places == lie) {
            continue;
        }
        const is_at_edge: bool = @abs(@abs(front_up) - steep) < edge;
        at_edge += @intFromBool(is_at_edge);
        parted += @intFromBool(!is_at_edge);
    }
    report.print("\n  B562 the get-up's {d} lying frames: face up {d}, on a side {d}, face down {d}; {d} at an edge", .{
        lying_frames,
        by_lie.get(.face_up),
        by_lie.get(.on_a_side),
        by_lie.get(.face_down),
        at_edge,
    });
    try expect(lying_frames > 60);
    try expectEqual(@as(usize, 0), parted);
}
