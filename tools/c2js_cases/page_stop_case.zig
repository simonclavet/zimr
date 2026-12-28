//! The program of `page_stop_test.cjs`: it stops in several ways, and its page has to say why and where. The test finds
//! the lines by the comments `stops here` and `called here`, so that it has them from this file and not from the page.
const std = @import("std");

/// The page's log, as `platform.current.log` reaches it in a zimr app.
extern "env" fn logError(text: [*]const u8, text_len: usize) void;

/// As zimr's own (`stopThePage` in `src/zimr.zig`): the words into the log, then the stop.
fn stopThePage(message: []const u8, _: ?usize) noreturn {
    var line: [256]u8 = undefined;
    const text: []const u8 = std.fmt.bufPrint(&line, "panic: {s}", .{message}) catch "panic: (too long)";
    logError(text.ptr, text.len);
    @trap();
}

pub const panic = std.debug.FullPanic(stopThePage);

const few: [3]u32 = .{ 3, 5, 8 };

noinline fn pick(index: u32) u32 {
    return few[index] *% 2; // stops here: wrong index
}

export fn readPast(index: u32) u32 {
    const first: u32 = pick(0);
    return first +% pick(index); // called here: wrong index
}

/// The browser's own refusal: the panic has no part in it, and there is no call where it stops.
export fn readOutside(address: u32) u32 {
    const far: *const volatile u32 = @ptrFromInt(address);
    return far.*; // stops here: memory
}
