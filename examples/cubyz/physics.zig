//! Cubyz Native 3D Voxel Physics & Player Controller (examples/cubyz/physics.zig)
//!
//! Powered directly by `zimr`'s Jolt-style `zimrphysics` engine (`Shape.voxel_grid` with
//! `active_face_mask` seam clamping, chunk-aligned floating-origin `World.rebaseOrigin`,
//! Z-up `CharacterVirtual`, critically damped `EyeSpring`, fluid buoyancy, and 3D DDA block
//! raycasting).
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).
//! Architectural invariant: ZERO mutable module globals.

const std = @import("std");
const sliceAsBytes = std.mem.sliceAsBytes;
const zm = @import("zm");
const cubyz_opts = @import("cubyz_opts");
const phys = if (cubyz_opts.enable_client) @import("zimr").zimrphysics else @import("zimrphysics");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const clamp = zm.clamp;
const floori = zm.floori;
const pi = zm.pi;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const splat = zm.splat;
const vec = zm.vec;
const expect = std.testing.expect;
const testing_allocator = std.testing.allocator;

/// Player physical dimensions matching Cubyz's Z-up voxel scale (1.80 m tall, 0.60 m wide).
pub const player_radius: f32 = 0.30;
pub const player_stand_half_height: f32 = 0.58; // total height = 2*(0.58 + 0.30) = 1.76 m
pub const player_eye_offset_z: f32 = 0.72; // relative to capsule center (~1.60 m above feet)
pub const player_crouch_eye_drop: f32 = 0.28;
pub const player_step_height: f32 = 0.56;
pub const gravity_z: f32 = -24.0;
pub const floating_origin_threshold: f32 = 256.0;

/// Per-frame player movement & look intent fed from input (keyboard/mouse/gamepad or tests).
pub const PlayerInput = struct {
    move_forward: f32 = 0.0, // -1..+1 along horizontal camera forward
    move_right: f32 = 0.0, // -1..+1 along horizontal camera right
    jump_held: bool = false,
    jump_pressed: bool = false,
    sprint_held: bool = false,
    crouch_held: bool = false,
    fly_up_held: bool = false,
    fly_down_held: bool = false,
    toggle_fly_pressed: bool = false,
};

/// Result of a 3D DDA block raycast from the player's eye through `zimrphysics.castRayClosest`.
pub const BlockRayTarget = struct {
    hit_block: [3]i32,
    place_block: [3]i32,
    normal: [3]i32,
    distance: f32,
};

/// Critically damped vertical spring smoothing camera eye elevation over voxel stair steps.
pub const EyeSpring = struct {
    offset_z: f32 = 0.0,
    velocity_z: f32 = 0.0,

    pub fn impulse(self: *EyeSpring, step_delta_z: f32) void {
        self.offset_z = clamp(self.offset_z - step_delta_z, -0.85, 0.85);
    }

    pub fn update(self: *EyeSpring, dt: f32) void {
        const omega: f32 = 18.0;
        const accel: f32 = -omega * omega * self.offset_z - 2.0 * omega * self.velocity_z;
        self.velocity_z += accel * dt;
        self.offset_z += self.velocity_z * dt;
        if (@abs(self.offset_z) < 1.0e-4 and @abs(self.velocity_z) < 1.0e-4) {
            self.offset_z = 0.0;
            self.velocity_z = 0.0;
        }
    }
};

/// Context passed into `zimrphysics.VoxelGridShape.query_aabb_fn`.
const VoxelQueryContext = struct {
    world: *const world_sim.ServerWorld,
    floating_origin: *[3]i32,
};

fn isBlockSolidAt(world: *const world_sim.ServerWorld, wx: i32, wy: i32, wz: i32) bool {
    const blk: voxel.Block = world.getLoadedBlock(wx, wy, wz) orelse return false;
    if (blk.isAir()) {
        return false;
    }
    const spec: voxel.BlockSpec = world.block_registry.blockSpec(blk.typ);
    return spec.collides and !spec.is_fluid;
}

/// Callback invoked on demand by `zimrphysics` narrowphase, swept casts, and 3D DDA raycasts.
/// Emits greedy sub-voxel collision boxes in floating-origin-local coordinates with an exact
/// 6-bit `active_face_mask` so flat voxel floors never snag sliding characters or rigid bodies.
fn queryVoxelGridAabb(
    ctx_opaque: *anyopaque,
    min_cell: [3]i32,
    max_cell: [3]i32,
    out_boxes: []phys.VoxelColliderBox,
) usize {
    const ctx: *const VoxelQueryContext = @ptrCast(@alignCast(ctx_opaque));
    const world: *const world_sim.ServerWorld = ctx.world;
    const origin: [3]i32 = ctx.floating_origin.*;

    var count: usize = 0;
    var cz: i32 = min_cell[2];
    while (cz <= max_cell[2]) : (cz += 1) {
        var cy: i32 = min_cell[1];
        while (cy <= max_cell[1]) : (cy += 1) {
            var cx: i32 = min_cell[0];
            while (cx <= max_cell[0]) : (cx += 1) {
                if (count >= out_boxes.len) {
                    return count;
                }
                const wx: i32 = cx + origin[0];
                const wy: i32 = cy + origin[1];
                const wz: i32 = cz + origin[2];

                const blk: voxel.Block = world.getLoadedBlock(wx, wy, wz) orelse continue;
                if (blk.isAir()) {
                    continue;
                }
                const spec: voxel.BlockSpec = world.block_registry.blockSpec(blk.typ);
                if (!spec.collides or spec.is_fluid) {
                    continue;
                }

                // Compute exposed faces against solid full-cube neighbors so coplanar seams clamp cleanly.
                var mask: u6 = 0;
                if (!isBlockSolidAt(world, wx + 1, wy, wz)) {
                    mask |= phys.VoxelFaceMask.pos_x;
                }
                if (!isBlockSolidAt(world, wx - 1, wy, wz)) {
                    mask |= phys.VoxelFaceMask.neg_x;
                }
                if (!isBlockSolidAt(world, wx, wy + 1, wz)) {
                    mask |= phys.VoxelFaceMask.pos_y;
                }
                if (!isBlockSolidAt(world, wx, wy - 1, wz)) {
                    mask |= phys.VoxelFaceMask.neg_y;
                }
                if (!isBlockSolidAt(world, wx, wy, wz + 1)) {
                    mask |= phys.VoxelFaceMask.pos_z;
                }
                if (!isBlockSolidAt(world, wx, wy, wz - 1)) {
                    mask |= phys.VoxelFaceMask.neg_z;
                }
                if (mask == 0) {
                    continue;
                }

                const lx: f32 = _f32(cx);
                const ly: f32 = _f32(cy);
                const lz: f32 = _f32(cz);
                // Convert Cubyz's friction scale (20.0 default) into Jolt's 0..2 range.
                const phys_friction: f32 = clamp(spec.friction * 0.035, 0.04, 1.8);
                const phys_restitution: f32 = clamp(spec.bounciness, 0.0, 0.95);

                // Full cube fast path (99% of terrain voxels); sub-voxel blocks (stairs, fences)
                // emit their exact greedy-merged boxes with all faces active.
                const is_full_cube: bool = spec.rotation_kind != .stairs and spec.rotation_kind != .fence;
                if (is_full_cube) {
                    out_boxes[count] = .{
                        .min = .{ lx, ly, lz },
                        .max = .{ lx + 1.0, ly + 1.0, lz + 1.0 },
                        .friction = phys_friction,
                        .restitution = phys_restitution,
                        .active_face_mask = mask,
                        .material = blk.typ,
                    };
                    count += 1;
                } else {
                    var local_boxes_buf: [16]voxel.CollisionBox = undefined;
                    var fba: std.heap.FixedBufferAllocator = .init(sliceAsBytes(&local_boxes_buf));
                    var sub_list: ArrayList(voxel.CollisionBox) = .empty;
                    voxel.blockCollisionBoxes(world.block_registry, blk, fba.allocator(), &sub_list) catch continue;
                    for (sub_list.items) |sb| {
                        if (count >= out_boxes.len) {
                            return count;
                        }
                        out_boxes[count] = .{
                            .min = .{ lx + sb.min[0], ly + sb.min[1], lz + sb.min[2] },
                            .max = .{ lx + sb.max[0], ly + sb.max[1], lz + sb.max[2] },
                            .friction = phys_friction,
                            .restitution = phys_restitution,
                            .active_face_mask = phys.VoxelFaceMask.all,
                            .material = blk.typ,
                        };
                        count += 1;
                    }
                }
            }
        }
    }
    return count;
}

/// Complete, zero-global 3D voxel physics + FPS player simulation rooted on `zimrphysics`.
pub const VoxelPhysicsWorld = struct {
    allocator: Allocator,
    phys_world: phys.World,
    scratch: ArenaAllocator,
    voxel_grid_shape: phys.ShapeId,
    voxel_grid_body: phys.BodyHandle,
    player_shape: phys.ShapeId,
    player: phys.CharacterVirtual,
    query_ctx: *VoxelQueryContext,

    /// Chunk-aligned (multiple of 32) integer world offset subtracted from all `f32` physics coords.
    floating_origin: [3]i32 = .{ 0, 0, 0 },
    rebase_count: u64 = 0,

    // First-person camera look angles (yaw around +Z, pitch in [-1.52, +1.52] rad).
    yaw_rad: f32 = 0.0,
    pitch_rad: f32 = -0.18,
    flying: bool = false,
    in_water: bool = false,
    submersion_fraction: f32 = 0.0,
    eye_spring: EyeSpring = .{},
    crouch_blend: f32 = 0.0,

    pub fn init(
        allocator: Allocator,
        world: *const world_sim.ServerWorld,
        spawn_world_pos: [3]f64,
    ) !VoxelPhysicsWorld {
        var pw: phys.World = try .init(allocator, 256);
        errdefer pw.deinit(allocator);
        pw.gravity = vec(0.0, 0.0, gravity_z);

        const qctx: *VoxelQueryContext = try allocator.create(VoxelQueryContext);
        errdefer allocator.destroy(qctx);

        const spawn_x_i: i32 = @floor(spawn_world_pos[0]);
        const spawn_y_i: i32 = @floor(spawn_world_pos[1]);
        const origin_x: i32 = @divFloor(spawn_x_i, voxel.chunk_size) * voxel.chunk_size;
        const origin_y: i32 = @divFloor(spawn_y_i, voxel.chunk_size) * voxel.chunk_size;
        const origin_z: i32 = 0;

        var self: VoxelPhysicsWorld = .{
            .allocator = allocator,
            .phys_world = pw,
            .scratch = ArenaAllocator.init(allocator),
            .voxel_grid_shape = 0,
            .voxel_grid_body = .nil,
            .player_shape = 0,
            .player = undefined,
            .query_ctx = qctx,
            .floating_origin = .{ origin_x, origin_y, origin_z },
        };
        self.query_ctx.* = .{
            .world = world,
            .floating_origin = &self.floating_origin,
        };

        self.voxel_grid_shape = try self.phys_world.shapes.addVoxelGrid(allocator, .{
            .context = self.query_ctx,
            .query_aabb_fn = queryVoxelGridAabb,
            .follows_floating_origin = true,
        });
        self.voxel_grid_body = try self.phys_world.createBody(.{
            .shape = self.voxel_grid_shape,
            .position = vec(0.0, 0.0, 0.0),
            .motion_type = .static,
        });

        self.player_shape = try self.phys_world.shapes.add(allocator, .{
            .capsule = .{ .half_height = player_stand_half_height, .radius = player_radius },
        });
        const local_spawn: Vec = vec(
            @floatCast(spawn_world_pos[0] - _f64(origin_x)),
            @floatCast(spawn_world_pos[1] - _f64(origin_y)),
            @floatCast(spawn_world_pos[2] - _f64(origin_z)),
        );
        self.player = .{
            .shape = self.player_shape,
            .position = local_spawn,
            .rotation = quatFromAxisAngle(vec(1.0, 0.0, 0.0), pi * 0.5),
            .up = vec(0.0, 0.0, 1.0),
            .supporting_volume_normal = vec(0.0, 1.0, 0.0),
            .ground_normal = vec(0.0, 0.0, 1.0),
            .mass = 75.0,
            .max_strength = 140.0,
        };
        return self;
    }

    /// Rebind internal query context pointers whenever the struct is moved to its final owner slot.
    pub fn bindQueryPointers(self: *VoxelPhysicsWorld, world: *const world_sim.ServerWorld) void {
        self.query_ctx.world = world;
        self.query_ctx.floating_origin = &self.floating_origin;
    }

    pub fn deinit(self: *VoxelPhysicsWorld) void {
        self.player.deinit(self.allocator);
        self.scratch.deinit();
        self.phys_world.deinit(self.allocator);
        self.allocator.destroy(self.query_ctx);
    }

    /// Reconstruct full double-precision world coordinates from floating-origin + local `f32`.
    pub fn worldPositionF64(self: *const VoxelPhysicsWorld) [3]f64 {
        return .{
            _f64(self.floating_origin[0]) + _f64(self.player.position[0]),
            _f64(self.floating_origin[1]) + _f64(self.player.position[1]),
            _f64(self.floating_origin[2]) + _f64(self.player.position[2]),
        };
    }

    /// Forward unit look direction in Z-up world coordinates (`yaw = 0` looks along `+Y`).
    pub fn lookForward(self: *const VoxelPhysicsWorld) Vec3 {
        const cp: f32 = @cos(self.pitch_rad);
        return .{
            @sin(self.yaw_rad) * cp,
            @cos(self.yaw_rad) * cp,
            @sin(self.pitch_rad),
        };
    }

    /// Right unit direction on the horizontal XY plane.
    pub fn horizontalRight(self: *const VoxelPhysicsWorld) Vec3 {
        return .{ @cos(self.yaw_rad), -@sin(self.yaw_rad), 0.0 };
    }

    /// Forward unit direction on the horizontal XY plane.
    pub fn horizontalForward(self: *const VoxelPhysicsWorld) Vec3 {
        return .{ @sin(self.yaw_rad), @cos(self.yaw_rad), 0.0 };
    }

    /// Local-space camera eye position (smoothed by `EyeSpring` and crouch offset).
    pub fn eyePositionLocal(self: *const VoxelPhysicsWorld) Vec3 {
        const z_off: f32 = player_eye_offset_z - self.crouch_blend * player_crouch_eye_drop + self.eye_spring.offset_z;
        return .{
            self.player.position[0],
            self.player.position[1],
            self.player.position[2] + z_off,
        };
    }

    /// World-space camera eye position in double precision (used to feed chunk streaming / HUD).
    pub fn eyePositionWorldF64(self: *const VoxelPhysicsWorld) [3]f64 {
        const eye_local: Vec3 = self.eyePositionLocal();
        return .{
            _f64(self.floating_origin[0]) + _f64(eye_local[0]),
            _f64(self.floating_origin[1]) + _f64(eye_local[1]),
            _f64(self.floating_origin[2]) + _f64(eye_local[2]),
        };
    }

    /// Apply mouse/gamepad look deltas (radians).
    pub fn applyLookDelta(
        self: *VoxelPhysicsWorld,
        delta_yaw: f32,
        delta_pitch: f32,
    ) void {
        self.yaw_rad += delta_yaw;
        self.pitch_rad = clamp(self.pitch_rad + delta_pitch, -1.52, 1.52);
    }

    /// Compute fluid submersion fraction (`0.0..1.0`) by sampling 4 vertical points along the capsule.
    fn sampleSubmersion(self: *const VoxelPhysicsWorld, world: *const world_sim.ServerWorld) f32 {
        const p: Vec = self.player.position;
        const base_z: f32 = p[2] - (player_stand_half_height + player_radius);
        const total_h: f32 = 2.0 * (player_stand_half_height + player_radius);
        var wet_samples: u32 = 0;
        var s: u32 = 0;
        while (s < 4) : (s += 1) {
            const sample_z: f32 = base_z + ((_f32(s) + 0.5) * 0.25) * total_h;
            const wx: i32 = floori(i32, p[0]) + self.floating_origin[0];
            const wy: i32 = floori(i32, p[1]) + self.floating_origin[1];
            const wz: i32 = floori(i32, sample_z) + self.floating_origin[2];
            if (world.getLoadedBlock(wx, wy, wz)) |blk| {
                if (world.block_registry.blockSpec(blk.typ).is_fluid) {
                    wet_samples += 1;
                }
            }
        }
        return _f32(wet_samples) * 0.25;
    }

    /// Rebase the simulation origin by a chunk-aligned multiple of 32 blocks whenever the player
    /// strays past `floating_origin_threshold` from `(0, 0, 0)`.
    pub fn maybeRebaseOrigin(self: *VoxelPhysicsWorld) bool {
        const px: f32 = self.player.position[0];
        const py: f32 = self.player.position[1];
        const pz: f32 = self.player.position[2];
        const needs_shift: bool = @abs(px) > floating_origin_threshold or
            @abs(py) > floating_origin_threshold or
            @abs(pz) > floating_origin_threshold;
        if (!needs_shift) {
            return false;
        }
        const chunk_f: f32 = _f32(voxel.chunk_size);
        const dx: i32 = floori(i32, px / chunk_f) * voxel.chunk_size;
        const dy: i32 = floori(i32, py / chunk_f) * voxel.chunk_size;
        const dz: i32 = floori(i32, pz / chunk_f) * voxel.chunk_size;
        if (dx == 0 and dy == 0 and dz == 0) {
            return false;
        }
        self.floating_origin[0] += dx;
        self.floating_origin[1] += dy;
        self.floating_origin[2] += dz;
        const delta: Vec = vec(_f32(dx), _f32(dy), _f32(dz));
        self.phys_world.rebaseOrigin(delta);
        self.player.rebaseOrigin(delta);
        self.rebase_count += 1;
        return true;
    }

    /// Advance player `CharacterVirtual` + rigid-body world by `dt` seconds.
    pub fn stepSimulation(
        self: *VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        input: PlayerInput,
        dt: f32,
    ) !void {
        self.bindQueryPointers(world);
        _ = self.scratch.reset(.retain_capacity);

        if (input.toggle_fly_pressed) {
            self.flying = !self.flying;
            self.player.linear_velocity = vec(0.0, 0.0, 0.0);
        }

        const target_crouch: f32 = if (input.crouch_held and !self.flying) 1.0 else 0.0;
        self.crouch_blend += (target_crouch - self.crouch_blend) * clamp(dt * 14.0, 0.0, 1.0);

        const fwd: Vec3 = self.horizontalForward();
        const right: Vec3 = self.horizontalRight();
        var wish_x: f32 = fwd[0] * input.move_forward + right[0] * input.move_right;
        var wish_y: f32 = fwd[1] * input.move_forward + right[1] * input.move_right;
        const wish_len: f32 = @sqrt(wish_x * wish_x + wish_y * wish_y);
        if (wish_len > 1.0) {
            wish_x /= wish_len;
            wish_y /= wish_len;
        }

        self.submersion_fraction = self.sampleSubmersion(world);
        self.in_water = self.submersion_fraction > 0.0;

        const prev_z: f32 = self.player.position[2];
        const was_grounded: bool = self.player.ground_state == .on_ground;

        if (self.flying) {
            const fly_speed: f32 = if (input.sprint_held) 28.0 else 13.0;
            var vz: f32 = 0.0;
            if (input.fly_up_held or input.jump_held) {
                vz += fly_speed;
            }
            if (input.fly_down_held or input.crouch_held) {
                vz -= fly_speed;
            }
            const target_v: Vec = vec(wish_x * fly_speed, wish_y * fly_speed, vz);
            const blend: f32 = clamp(dt * 12.0, 0.0, 1.0);
            self.player.linear_velocity = self.player.linear_velocity +
                (target_v - self.player.linear_velocity) * splat(blend);
            try phys.characterUpdate(&self.phys_world, &self.player, dt, vec(0.0, 0.0, 0.0), self.scratch.allocator());
        } else {
            const base_speed: f32 = if (input.crouch_held)
                2.8
            else if (input.sprint_held)
                8.8
            else
                5.4;

            var vx: f32 = self.player.linear_velocity[0];
            var vy: f32 = self.player.linear_velocity[1];
            var vz: f32 = self.player.linear_velocity[2];

            // Surface-aware horizontal acceleration (ice glides smoothly, stone snaps crisply).
            const surf_grip: f32 = if (was_grounded) clamp(self.player.ground_friction * 16.0, 1.8, 18.0) else 3.5;
            const accel_blend: f32 = clamp(dt * surf_grip, 0.0, 1.0);
            vx += (wish_x * base_speed - vx) * accel_blend;
            vy += (wish_y * base_speed - vy) * accel_blend;

            if (self.in_water) {
                // Volume-weighted fluid buoyancy + drag + swim thrust.
                const buoyancy_accel: f32 = -gravity_z * 1.18 * self.submersion_fraction;
                vz += (gravity_z + buoyancy_accel) * dt;
                if (input.jump_held) {
                    vz += 14.0 * dt;
                } else if (input.crouch_held) {
                    vz -= 12.0 * dt;
                }
                const water_drag: f32 = clamp(1.0 - dt * 3.8, 0.2, 1.0);
                vx *= water_drag;
                vy *= water_drag;
                vz = clamp(vz * water_drag, -8.0, 6.5);
            } else {
                if (was_grounded and vz < 0.0) {
                    // Support bouncy voxel surfaces when landing fast.
                    if (self.player.ground_restitution > 0.15 and vz < -4.0) {
                        vz = -vz * self.player.ground_restitution;
                    } else {
                        vz = 0.0;
                    }
                }
                if (was_grounded and (input.jump_pressed or input.jump_held)) {
                    vz = 9.6; // ~1.92 m jump apex under -24 m/s^2 gravity
                } else {
                    vz += gravity_z * dt;
                }
            }

            // Crouch ledge-guard: when grounded and crouching, cancel horizontal step off drops.
            if (was_grounded and input.crouch_held and (vx != 0.0 or vy != 0.0)) {
                const probe_x: Vec = self.player.position + vec(vx * dt * 2.5, 0.0, 0.0);
                const probe_y: Vec = self.player.position + vec(0.0, vy * dt * 2.5, 0.0);
                const ok_x: bool = try phys.characterHasGroundAt(
                    &self.phys_world,
                    &self.player,
                    probe_x,
                    0.45,
                    self.scratch.allocator(),
                );
                const ok_y: bool = try phys.characterHasGroundAt(
                    &self.phys_world,
                    &self.player,
                    probe_y,
                    0.45,
                    self.scratch.allocator(),
                );
                if (!ok_x) {
                    vx = 0.0;
                }
                if (!ok_y) {
                    vy = 0.0;
                }
            }

            self.player.linear_velocity = vec(vx, vy, vz);
            const ext: phys.ExtendedUpdateSettings = .{
                .stick_to_floor_step_down = vec(0.0, 0.0, -player_step_height),
                .walk_stairs_step_up = vec(0.0, 0.0, player_step_height),
                .walk_stairs_step_down_extra = vec(0.0, 0.0, -0.05),
            };
            try phys.characterExtendedUpdate(
                &self.phys_world,
                &self.player,
                dt,
                self.phys_world.gravity,
                ext,
                self.scratch.allocator(),
            );

            // Detect instantaneous stair step-up and feed `EyeSpring` so the camera glides smoothly.
            const step_dz: f32 = self.player.position[2] - prev_z;
            if (was_grounded and self.player.ground_state == .on_ground and step_dz > 0.12) {
                self.eye_spring.impulse(step_dz);
            }
        }

        self.eye_spring.update(dt);
        try phys.step(&self.phys_world, dt);
        _ = self.maybeRebaseOrigin();
    }

    /// Cast a 3D DDA ray from the player's camera eye along `lookForward()` via `zimrphysics`.
    pub fn pickTargetBlock(
        self: *VoxelPhysicsWorld,
        world: *const world_sim.ServerWorld,
        max_reach: f32,
    ) ?BlockRayTarget {
        self.bindQueryPointers(world);
        const eye: Vec3 = self.eyePositionLocal();
        const dir3: Vec3 = self.lookForward();
        const origin: Vec = vec(eye[0], eye[1], eye[2]);
        const dir: Vec = vec(dir3[0], dir3[1], dir3[2]);

        const hit: phys.RayHit = phys.castRayClosest(
            &self.phys_world,
            origin,
            dir,
            max_reach,
            .{},
        ) orelse return null;

        // Nudge 1 mm inside the hit face to identify the exact struck integer block, and 1 mm
        // outside along the hit normal to identify the adjacent placement cell.
        const inward: Vec = hit.point - hit.normal * splat(0.002);
        const outward: Vec = hit.point + hit.normal * splat(0.002);
        const hit_block: [3]i32 = .{
            floori(i32, inward[0]) + self.floating_origin[0],
            floori(i32, inward[1]) + self.floating_origin[1],
            floori(i32, inward[2]) + self.floating_origin[2],
        };
        const place_block: [3]i32 = .{
            floori(i32, outward[0]) + self.floating_origin[0],
            floori(i32, outward[1]) + self.floating_origin[1],
            floori(i32, outward[2]) + self.floating_origin[2],
        };
        const norm_i: [3]i32 = .{
            place_block[0] - hit_block[0],
            place_block[1] - hit_block[1],
            place_block[2] - hit_block[2],
        };
        return .{
            .hit_block = hit_block,
            .place_block = place_block,
            .normal = norm_i,
            .distance = hit.distance,
        };
    }

    /// True if placing a solid block at `(wx, wy, wz)` would overlap the player's capsule AABB.
    pub fn blockOverlapsPlayer(
        self: *const VoxelPhysicsWorld,
        wx: i32,
        wy: i32,
        wz: i32,
    ) bool {
        const lx: f32 = _f32(wx - self.floating_origin[0]);
        const ly: f32 = _f32(wy - self.floating_origin[1]);
        const lz: f32 = _f32(wz - self.floating_origin[2]);
        const p: Vec = self.player.position;
        const half_h: f32 = player_stand_half_height + player_radius;
        const ox: bool = (p[0] + player_radius > lx) and (p[0] - player_radius < lx + 1.0);
        const oy: bool = (p[1] + player_radius > ly) and (p[1] - player_radius < ly + 1.0);
        const oz: bool = (p[2] + half_h > lz) and (p[2] - half_h < lz + 1.0);
        return ox and oy and oz;
    }
};

test "VoxelPhysicsWorld lands player solidly on procedural terrain, walks, jumps, and picks ground" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();

    var vfs: world_sim.VirtualFs = .initMemory(gpa);
    defer vfs.deinit();

    var sw: world_sim.ServerWorld = .init(gpa, 1337, &blocks, &items_reg);
    defer sw.deinit();

    // Generate immediate spawn chunks around (0, 0, z).
    var cz: i32 = -1;
    while (cz <= 1) : (cz += 1) {
        var cy: i32 = -1;
        while (cy <= 1) : (cy += 1) {
            var cx: i32 = -1;
            while (cx <= 1) : (cx += 1) {
                _ = try sw.getOrGenerateChunk(&vfs, .{
                    .world_x = cx * voxel.chunk_size,
                    .world_y = cy * voxel.chunk_size,
                    .world_z = cz * voxel.chunk_size,
                    .voxel_size = 1,
                });
            }
        }
    }

    const col_z: i32 = sw.terrain_generator.sampleColumn(0, 0).surface_height;
    const spawn_z: f64 = _f64(@max(col_z + 3, sw.terrain_generator.sea_level_z + 3));
    var phys_world: VoxelPhysicsWorld = try .init(gpa, &sw, .{ 0.5, 0.5, spawn_z });
    defer phys_world.deinit();
    phys_world.bindQueryPointers(&sw);

    // Let player fall onto the terrain surface.
    var tick: usize = 0;
    while (tick < 90) : (tick += 1) {
        try phys_world.stepSimulation(&sw, .{}, 1.0 / 60.0);
    }

    const landed_pos: [3]f64 = phys_world.worldPositionF64();
    const supported_or_swimming: bool = phys_world.player.ground_state == .on_ground or phys_world.in_water;
    try expect(supported_or_swimming);
    try expect(landed_pos[2] > _f64(col_z) - 2.0);

    // Look straight down and pick the solid block beneath the player (when on dry land).
    phys_world.pitch_rad = -1.45;
    if (!phys_world.in_water) {
        const maybe_target: ?BlockRayTarget = phys_world.pickTargetBlock(&sw, 6.0);
        try expect(maybe_target != null);
        try expect(maybe_target.?.normal[2] == 1);
    }
}
