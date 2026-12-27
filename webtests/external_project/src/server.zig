//! External-check fixture: a program without a window (`project.addHostProgram`), whose module is tested too
//! (`project.addModuleTest`). What it imports of zimr comes with a host module (`project.addHostModule`); the option is
//! this project's.

const std = @import("std");
const Allocator = std.mem.Allocator;
const expect = std.testing.expect;
const testing_allocator = std.testing.allocator;
const net_core = @import("net_core");
const physics = @import("zimrphysics");
const server_options = @import("server_options");
const zm = @import("zm");
const vec = zm.vec;

/// How high a ball is, `seconds` after it was let go at `metres`.
fn heightOfBall(gpa: Allocator, metres: f32, seconds: f32) !f32 {
    var world: physics.World = try .init(gpa, 8);
    defer world.deinit(gpa);
    world.gravity = vec(0.0, 0.0, -9.81);
    const ball: physics.BodyHandle = try world.createBody(.{
        .shape = try world.shapes.add(gpa, .{ .sphere = .{ .radius = 0.1 } }),
        .position = vec(0.0, 0.0, metres),
        .motion_type = .dynamic,
    });
    const step_seconds: f32 = 1.0 / 60.0;
    var time: f32 = 0.0;
    while (time < seconds) : (time += step_seconds) {
        try physics.step(&world, step_seconds);
    }
    return physics.getPosition(&world, ball)[2];
}

pub fn main(init: std.process.Init) !void {
    var room_text: [16]u8 = undefined;
    std.log.info("room {s}: half a second later the ball is {d} m high", .{
        net_core.generateRoomName(7, &room_text),
        try heightOfBall(init.gpa, server_options.drop_metres, 0.5),
    });
}

test "half a second of falling is a metre and a quarter" {
    const height: f32 = try heightOfBall(testing_allocator, server_options.drop_metres, 0.5);
    try expect(height < 5.0 - 1.1 and height > 5.0 - 1.4);
}
