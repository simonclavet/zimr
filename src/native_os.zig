//! THE NATIVE HOST'S OPERATING-SYSTEM SERVICES - what the Vulkan host asks of the operating system besides a window:
//!
//!     the Vulkan loader   the library every Vulkan program opens first, and its one exported entry point,
//!                         `vkGetInstanceProcAddr`, through which every other command is fetched
//!     environment         the variables that steer the host (`ZIMR_GPU`, `ZIMR_VK_VALIDATE`)
//!     a monotonic clock   milliseconds that never run backwards, as the browser's `performance.now()` gives them
//!     the machine         the processor's name, who keeps it busy, whether a laptop is plugged in: what a measurement
//!                         has to say beside its numbers (`processorName`, `processorUse`, `isOnBattery`)
//!     saved values        a program's small persistent state, one file each under the user's application data
//!     files by path       read, write whole, test, delete, make folders, list them; the program's own folder
//!     child programs      start another program, know when and how it ended, stop it
//!     a long run          the computer kept awake, the program out of power throttling, the console's QuickEdit
//!                         off: what a run left alone for hours needs (`keepComputerAwake`)
//!     the date and time   now, as a person reads it - local on Windows, UTC elsewhere (`dateAndTimeNow`)
//!
//! Each service has a Windows version, through `win32.zig`, and a Linux version, through the C library - which a
//! Linux program using Vulkan links anyway, since the Vulkan loader itself is a C library that `dlopen` loads. The
//! choice is made at compile time: the other platform's branch is never analyzed, so a Linux build references no
//! Win32 function and a Windows build no C-library one.
//!
//! The window is not here: it is Win32's on Windows and X11's on Linux (`native_window.zig`). A host without one runs
//! headless, drawing into textures - which is how the host's tests run on Linux, on Mesa's software Vulkan driver.

const builtin = @import("builtin");
const std = @import("std");
const vk = @import("vk.zig");
const win32 = @import("win32.zig");

const span = std.mem.span;
const Io = std.Io;
const asBytes = std.mem.asBytes;
const bufPrint = std.fmt.bufPrint;
const doNotOptimizeAway = std.mem.doNotOptimizeAway;
const endsWith = std.mem.endsWith;
const indexOfScalar = std.mem.indexOfScalar;
const isPrint = std.ascii.isPrint;
const parseFloat = std.fmt.parseFloat;
const sliceTo = std.mem.sliceTo;
const tokenizeScalar = std.mem.tokenizeScalar;
const trim = std.mem.trim;

const host = @import("host.zig");
const Allocator = std.mem.Allocator;
const allocPrint = std.fmt.allocPrint;
const ArrayList = std.ArrayList;

const is_windows: bool = builtin.os.tag == .windows;

// ---- The Vulkan loader ----

pub const VulkanLibrary = struct {
    /// The opened library: Win32's module handle, or the handle `dlopen` returned.
    handle: *anyopaque,
    /// `vkGetInstanceProcAddr`, the one command the host takes from the loader by name; every other is looked up
    /// through it. The operating system hands it out untyped; it gets its Vulkan type here, once.
    get_instance_proc_address: vk.PfnGetInstanceProcAddr,
};

pub const VulkanLibraryError = error{
    /// The loader library is not installed: no Vulkan driver on this machine.
    VulkanNotInstalled,
    /// The library loaded but does not export `vkGetInstanceProcAddr`.
    VulkanLoaderIncomplete,
};

/// The names the Vulkan loader is opened by with `dlopen`, tried in order: on Linux `libvulkan.so.1`, the loader's
/// ABI-versioned name, present wherever a Vulkan driver is installed (the unversioned `libvulkan.so` comes only with
/// development packages); on Android `libvulkan.so`, the system's own; on macOS the Vulkan SDK's loader,
/// `libvulkan.1.dylib`, then MoltenVK itself, `libMoltenVK.dylib`, which a program can carry beside it.
const vulkan_library_names: []const [:0]const u8 = if (builtin.target.abi.isAndroid())
    &.{"libvulkan.so"}
else switch (builtin.target.os.tag) {
    .macos, .ios => &.{ "libvulkan.1.dylib", "libMoltenVK.dylib" },
    else => &.{"libvulkan.so.1"},
};

/// The Vulkan loader. On Windows `vulkan-1.dll` (`win32.openVulkanLibrary`); elsewhere the first of
/// `vulkan_library_names` that opens.
pub fn openVulkanLibrary() VulkanLibraryError!VulkanLibrary {
    if (comptime is_windows) {
        const library: win32.VulkanLibrary = try win32.openVulkanLibrary();
        return .{ .handle = library.module, .get_instance_proc_address = @ptrCast(library.get_instance_proc_address) };
    }
    // LAZY: a symbol is resolved when first used, not all at load - the loader exports far more than one program calls.
    const handle: *anyopaque = for (vulkan_library_names) |library_name| {
        if (std.c.dlopen(library_name, .{ .LAZY = true })) |opened| {
            break opened;
        }
    } else return error.VulkanNotInstalled;
    const entry: *anyopaque = std.c.dlsym(handle, "vkGetInstanceProcAddr") orelse {
        _ = std.c.dlclose(handle);
        return error.VulkanLoaderIncomplete;
    };
    // A function's address is aligned as the target's code is - to 4 bytes on ARM64 (macOS, Android) - where `dlsym`'s
    // untyped pointer promises 1: the alignment is asserted, not assumed.
    return .{ .handle = handle, .get_instance_proc_address = @ptrCast(@alignCast(entry)) };
}

pub fn closeVulkanLibrary(library: VulkanLibrary) void {
    if (comptime is_windows) {
        win32.closeVulkanLibrary(.{
            .module = @ptrCast(library.handle),
            .get_instance_proc_address = @ptrCast(library.get_instance_proc_address),
        });
        return;
    }
    _ = std.c.dlclose(library.handle);
}

// ---- Environment ----

/// The environment variable `name`'s value as UTF-8, copied into `buffer`: null when it is not set or does not fit.
pub fn environmentVariable(comptime name: []const u8, buffer: []u8) ?[]const u8 {
    if (comptime is_windows) {
        return win32.environmentVariable(name, buffer);
    }
    // Elsewhere the environment is read through the C library's `getenv`. A build that links no C library - the host's
    // test builds on Linux - has none, and sees no variable set; every native program links it.
    if (comptime !builtin.link_libc) {
        return null;
    }
    const value: [*:0]const u8 = std.c.getenv(name ++ "\x00") orelse return null;
    const text: []const u8 = span(value);
    if (text.len > buffer.len) {
        return null;
    }
    @memcpy(buffer[0..text.len], text);
    return buffer[0..text.len];
}

// ---- The clock ----

/// A clock reading in milliseconds, from its whole seconds and its nanoseconds - each system's `timespec` fields
/// widened to `i64` by the caller.
fn millisecondsOf(whole_seconds: i64, nanoseconds_part: i64) f64 {
    const seconds: f64 = @floatFromInt(whole_seconds);
    const nanoseconds: f64 = @floatFromInt(nanoseconds_part);
    return seconds * 1000.0 + nanoseconds / 1_000_000.0;
}

/// A monotonic clock in milliseconds: Windows' performance counter, Linux's `CLOCK_MONOTONIC`, or any other system's
/// through its C library - each unaffected by changes to the wall-clock time, and each starting at an arbitrary point,
/// so only differences mean anything.
pub fn monotonicMilliseconds() f64 {
    if (comptime is_windows) {
        return win32.monotonicMilliseconds();
    }
    if (comptime builtin.os.tag == .linux) {
        // Linux's clock through its system call, not the C library's wrapper: a build that does not link libc - a
        // test root such as the sound tests' - cannot call the C library at all. Android is Linux here.
        var linux_now: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(std.os.linux.CLOCK.MONOTONIC, &linux_now);
        return millisecondsOf(@intCast(linux_now.sec), @intCast(linux_now.nsec));
    }
    // Every other system - macOS first - through its C library, which such a system always links: macOS offers
    // no other way to its kernel.
    var now: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &now);
    return millisecondsOf(@intCast(now.sec), @intCast(now.nsec));
}

// ---- The program's priority ----

/// The C library's `setpriority`, as every Unix but Linux offers it here: a build that links no C library on Linux
/// goes to the kernel's own call instead (`lowerProgramPriority`).
extern "c" fn setpriority(which: c_int, who: c_uint, priority: c_int) c_int;

/// LOWERS THIS PROGRAM's PRIORITY below the machine's other programs: the operating system's scheduler then gives a
/// core to any of their threads that wants one before it gives it to this program's, so a long computation takes
/// the time the others leave, and the user working beside it is not slowed. Windows: the process's priority class,
/// below normal (`SetPriorityClass`, `BELOW_NORMAL_PRIORITY_CLASS`) - between every program's normal class and the
/// idle one, so the program still runs before the machine's idle chores. Linux and the other Unixes: a niceness of
/// 10 for the process (`setpriority`), what the `nice` command gives by default. Whether it was lowered.
pub fn lowerProgramPriority() bool {
    if (comptime is_windows) {
        const process: win32.HANDLE = win32.GetCurrentProcess();
        return win32.SetPriorityClass(process, win32.BELOW_NORMAL_PRIORITY_CLASS) != 0;
    }
    // `which` = the process (0, PRIO_PROCESS), `who` = this one (0); the niceness, from -20 (first) to 19 (last).
    const of_process: c_int = 0;
    const this_process: c_uint = 0;
    const niceness: c_int = 10;
    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        const niceness_bits: usize = @intCast(niceness);
        const answer: usize = linux.syscall3(.setpriority, @intCast(of_process), this_process, niceness_bits);
        return linux.errno(answer) == .SUCCESS;
    }
    return setpriority(of_process, this_process, niceness) == 0;
}

// ---- A program left alone for hours ----
//
// A training run is started and left: overnight, its screen locked or dark, nobody at the computer. Three of
// Windows' ways of serving a person at the computer would then stop it or slow it, and each is turned off for this
// program alone:
//
//     sleep              after a stretch with no input, the computer sleeps, and every program with it
//     power throttling   a process whose session is locked or whose window is hidden runs on slow cores
//     QuickEdit          a click in a console window pauses every program writing to it, until the selection ends
//
// A locked session and a dark screen stop no computation: the GPU works on behind them. Linux has none of the three:
// its sleep is the desktop's choice, outside the program; its scheduler does not slow a process for its window; and
// its terminals never pause a program for a selection.

/// KEEPS THE COMPUTER AWAKE until `letComputerSleep`, its screen still free to turn off and its session to lock.
/// Windows: `SetThreadExecutionState` with `ES_SYSTEM_REQUIRED`, and `ES_CONTINUOUS` so that the request lasts
/// rather than restarting the idle timer once - without `ES_DISPLAY_REQUIRED`, which would keep the screen lit. The
/// request is the calling thread's, and ends with it. Elsewhere nothing. Whether a request was made.
pub fn keepComputerAwake() bool {
    if (comptime is_windows) {
        const awake: u32 = win32.ES_CONTINUOUS | win32.ES_SYSTEM_REQUIRED;
        // The state before the call; 0 when the call failed.
        const previous_state: u32 = win32.SetThreadExecutionState(awake);
        return previous_state != 0;
    }
    return false;
}

/// Ends `keepComputerAwake`'s request: the computer sleeps again as its settings say.
pub fn letComputerSleep() void {
    if (comptime is_windows) {
        _ = win32.SetThreadExecutionState(win32.ES_CONTINUOUS);
    }
}

/// TAKES THIS PROGRAM OUT OF WINDOWS' POWER THROTTLING (`win32.PROCESS_POWER_THROTTLING_STATE`): its execution speed
/// and its timer requests are never throttled, so that a run behind a locked screen keeps the speed it has with the
/// user at the computer. Asked for both first; for the speed alone where the system refuses the timer's flag, as
/// Windows 10 did before its 2021 versions. Elsewhere nothing. Whether it was taken out.
pub fn optOutOfPowerThrottling() bool {
    if (comptime is_windows) {
        const process: win32.HANDLE = win32.GetCurrentProcess();
        const speed: win32.DWORD = win32.PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
        const timers: win32.DWORD = win32.PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
        // Each behaviour named in the control mask and left out of the state mask: never throttled.
        var state: win32.PROCESS_POWER_THROTTLING_STATE = .{
            .Version = win32.PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            .ControlMask = speed | timers,
            .StateMask = 0,
        };
        const state_size: win32.DWORD = @sizeOf(win32.PROCESS_POWER_THROTTLING_STATE);
        const throttling: win32.PROCESS_INFORMATION_CLASS = win32.ProcessPowerThrottling;
        const both_set: bool = win32.SetProcessInformation(process, throttling, &state, state_size) != 0;
        if (both_set) {
            return true;
        }
        state.ControlMask = speed;
        return win32.SetProcessInformation(process, throttling, &state, state_size) != 0;
    }
    return false;
}

// ---- The machine that something is measured on ----

/// The processor's answer to the question `leaf` (the `cpuid` instruction): its registers a, b, c and d.
fn askProcessor(leaf: u32) [4]u32 {
    var a: u32 = undefined;
    var b: u32 = undefined;
    var c: u32 = undefined;
    var d: u32 = undefined;
    asm volatile ("cpuid"
        : [_] "={eax}" (a),
          [_] "={ebx}" (b),
          [_] "={ecx}" (c),
          [_] "={edx}" (d),
        : [_] "{eax}" (leaf),
          [_] "{ecx}" (0),
    );
    return .{ a, b, c, d };
}

/// THE PROCESSOR'S NAME, as it tells it itself: "AMD Ryzen 9 7945HX with Radeon Graphics". Null for one that is not of
/// Intel's kind and has no way to be asked.
pub fn processorName(buffer: *[48]u8) ?[]const u8 {
    // lint:off arch-check: the instruction that asks is this processor's own
    if (comptime !builtin.cpu.arch.isX86()) {
        return null;
    }
    const last_leaf: u32 = askProcessor(0x8000_0000)[0];
    if (last_leaf < 0x8000_0004) {
        return null;
    }
    // Sixteen bytes in each of three answers, ended by a zero.
    for (0..3) |part| {
        const said: [4]u32 = askProcessor(0x8000_0002 + @as(u32, @intCast(part)));
        @memcpy(buffer[part * 16 ..][0..16], asBytes(&said));
    }
    return trim(u8, sliceTo(buffer, 0), " ");
}

/// Whether the computer runs on its battery, where a laptop's processor and graphics card are slower. Null where nobody
/// says: asked on Windows alone.
pub fn isOnBattery() ?bool {
    if (comptime is_windows) {
        var status: win32.SYSTEM_POWER_STATUS = undefined;
        if (win32.GetSystemPowerStatus(&status) == 0) {
            return null;
        }
        return switch (status.ACLineStatus) {
            0 => true,
            1 => false,
            else => null,
        };
    }
    return null;
}

/// HOW LONG THE PROCESSOR HAS WORKED, in seconds of all its threads added up: this program's alone, everybody's, and
/// the time there was. Two of these, a while apart, say who was at work in between: a measurement beside another busy
/// program is worth little.
pub const ProcessorUse = struct {
    own_s: f64,
    busy_s: f64,
    whole_s: f64,

    /// The shares of the processor, from 0 to 1.
    pub const Shares = struct { own: f64, others: f64 };

    pub fn since(now: ProcessorUse, before: ProcessorUse) Shares {
        const whole_s: f64 = @max(now.whole_s - before.whole_s, 1.0e-9);
        const own_s: f64 = now.own_s - before.own_s;
        // The two are read one after the other, on Linux in steps of a hundredth of a second.
        const others_s: f64 = @max(0, now.busy_s - before.busy_s - own_s);
        return .{ .own = @min(1, own_s / whole_s), .others = @min(1, others_s / whole_s) };
    }
};

fn secondsOf(ticks: win32.FILETIME) f64 {
    const high_half: f64 = @floatFromInt(ticks.dwHighDateTime);
    const low_half: f64 = @floatFromInt(ticks.dwLowDateTime);
    return (high_half * 4294967296.0 + low_half) * 1.0e-7;
}

/// Null where the system does not say: asked on Windows and Linux.
pub fn processorUse(io: Io) ?ProcessorUse {
    if (comptime is_windows) {
        var idle: win32.FILETIME = undefined;
        var system: win32.FILETIME = undefined;
        var programs: win32.FILETIME = undefined;
        if (win32.GetSystemTimes(&idle, &system, &programs) == 0) {
            return null;
        }
        var made: win32.FILETIME = undefined;
        var ended: win32.FILETIME = undefined;
        var own_system: win32.FILETIME = undefined;
        var own_code: win32.FILETIME = undefined;
        const this: win32.HANDLE = win32.GetCurrentProcess();
        if (win32.GetProcessTimes(this, &made, &ended, &own_system, &own_code) == 0) {
            return null;
        }
        const whole_s: f64 = secondsOf(system) + secondsOf(programs);
        return .{
            .own_s = secondsOf(own_system) + secondsOf(own_code),
            .busy_s = whole_s - secondsOf(idle),
            .whole_s = whole_s,
        };
    }
    if (comptime builtin.os.tag == .linux) {
        // "cpu  user nice system idle iowait irq softirq steal ...", in hundredths of a second.
        var room: [256]u8 = undefined;
        const text: []const u8 = Io.Dir.cwd().readFile(io, "/proc/stat", &room) catch return null;
        var words = tokenizeScalar(u8, text, ' ');
        _ = words.next();
        var times_s: [8]f64 = undefined;
        for (&times_s) |*seconds| {
            const word: []const u8 = words.next() orelse return null;
            seconds.* = (parseFloat(f64, word) catch return null) / 100;
        }
        var whole_s: f64 = 0;
        for (times_s) |seconds| {
            whole_s += seconds;
        }
        var own: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(std.os.linux.CLOCK.PROCESS_CPUTIME_ID, &own);
        return .{
            .own_s = millisecondsOf(@intCast(own.sec), @intCast(own.nsec)) / 1000,
            .busy_s = whole_s - times_s[3] - times_s[4],
            .whole_s = whole_s,
        };
    }
    return null;
}

/// A console's input mode as it was before `turnOffConsoleQuickEdit` changed it, for `restoreConsoleMode`.
pub const ConsoleMode = struct {
    input_mode: u32,
};

/// TURNS OFF THE QUICKEDIT MODE of the console this program runs in: with it on - Windows' classic console's default
/// - a press of the mouse in the window starts a text selection, and while a selection is open the console writes no
/// output, so every program writing to it waits at its next line until the selection ends (Enter, Escape, a right
/// click). A run left overnight would stop at a stray click. The console input's mode (`SetConsoleMode`), the
/// QuickEdit bit cleared and `ENABLE_EXTENDED_FLAGS` set, without which the bit is not read. The console's mode is
/// the window's, shared by every program in it, so the mode it had is returned, for `restoreConsoleMode`. Null where
/// the standard input is not a console (a pipe, a file), and on every other system.
pub fn turnOffConsoleQuickEdit() ?ConsoleMode {
    if (comptime is_windows) {
        const input: win32.HANDLE = win32.GetStdHandle(win32.STD_INPUT_HANDLE) orelse return null;
        var input_mode: win32.DWORD = 0;
        // Fails for a handle that is not a console's, the invalid one included.
        const is_console: bool = win32.GetConsoleMode(input, &input_mode) != 0;
        if (!is_console) {
            return null;
        }
        const with_extended_flags: win32.DWORD = input_mode | win32.ENABLE_EXTENDED_FLAGS;
        const without_quick_edit: win32.DWORD = with_extended_flags & ~win32.ENABLE_QUICK_EDIT_MODE;
        const is_set: bool = win32.SetConsoleMode(input, without_quick_edit) != 0;
        if (!is_set) {
            return null;
        }
        const before: ConsoleMode = .{ .input_mode = input_mode };
        return before;
    }
    return null;
}

/// Gives the console back the mode `turnOffConsoleQuickEdit` found, as the program ends.
pub fn restoreConsoleMode(before: ConsoleMode) void {
    if (comptime is_windows) {
        const input: win32.HANDLE = win32.GetStdHandle(win32.STD_INPUT_HANDLE) orelse return;
        _ = win32.SetConsoleMode(input, before.input_mode);
    }
}

// ---- The services' Io ----

/// Lets whichever thread comes first prepare what all of them use.
const Once = struct {
    progress: std.atomic.Value(enum(u8) { not_yet, running, done }) = .init(.not_yet),

    /// True for one caller, which prepares it and then calls `finish`. All others return when that is done.
    fn begin(self: *Once) bool {
        if (self.progress.cmpxchgStrong(.not_yet, .running, .acquire, .acquire) == null) {
            return true;
        }
        while (self.progress.load(.acquire) != .done) {
            // lint:off catch-suppression: a system that can't hand over the processor is asked again at once
            std.Thread.yield() catch {};
        }
        return false;
    }

    fn finish(self: *Once) void {
        self.progress.store(.done, .release);
    }
};

// lint:off module-var: the program's one `std.Io`, started at its first use and kept for the program's life
var program_threaded: Io.Threaded = undefined;
// lint:off module-var: whether `program_threaded` is started
var program_threaded_once: Once = .{};

/// This program's own environment, as an `std.Io.Threaded` hands it to the programs it starts (`ChildProgram`): on
/// Windows the live environment itself; elsewhere the block the program started with, which Zig's start code reads
/// before `main` - from the C library's `main` arguments, or from the stack without one - and keeps in std's own
/// debug `Io` (`std.Options.debug_threaded_io`). So a child inherits it, as one started from a shell does.
/// `Io.Threaded`'s default is an EMPTY environment, and a program started with none fails in ways that name no cause:
/// on Windows, NVIDIA's Vulkan driver refuses to make an instance (`vkCreateInstance` returns -3), the loader skips it,
/// and the child runs on another GPU - while `ZIMR_VK_VALIDATE` and every other setting is lost.
///
/// Not the C library's `environ` variable: in the first Linux program run in WSL (Nov 1) it read as null, and the
/// first `servicesIo` - the X11 window asking for the program's name - crashed on it.
fn programEnvironment() std.process.Environ {
    if (comptime is_windows) {
        return .{ .block = .global };
    }
    const debug_threaded: *Io.Threaded = std.Options.debug_threaded_io orelse return .empty;
    return debug_threaded.environ.process_environ;
}

/// An `std.Io` for callers that have none to pass: the platform contract's saved values (`loadValue`), whose
/// signatures - shared with the web's - carry no `Io`, and an app, which has no `main` of its own to receive one.
/// Everything else in this file takes the caller's `io`. `std.Io.Threaded`'s, on the program's thread-safe
/// allocator, with the program's environment for the programs it starts, started at its first use.
///
/// Any thread may ask, also the first time (`Once`). An optional that is `null` until then won't do. Two threads could
/// both find it so. And in a debug build `program_threaded == null` copies the whole value to look at it, with the
/// mutex that other threads are using, which the thread sanitizer named (Dec 28).
pub fn servicesIo() Io {
    if (program_threaded_once.begin()) {
        program_threaded = Io.Threaded.init(host.heap, .{ .environ = programEnvironment() });
        program_threaded_once.finish();
    }
    return program_threaded.io();
}

// ---- Saved values ----

/// The room a value's path takes: the data folder, `zimr`, the program's name and the key, escaped.
const value_path_room: usize = 1024;

/// The folder holding every program's saved values on this system (`zimr/<program>` under it): Windows'
/// `%APPDATA%`, Linux's `$XDG_DATA_HOME` or else `~/.local/share`, macOS's and iOS's `~/Library/Application Support`
/// (on iOS, inside the app's own container). Null on Android, whose folder comes from its activity, and wherever the
/// setting it is read from is not set.
fn dataFolder(buffer: []u8) ?[]const u8 {
    if (comptime is_windows) {
        return environmentVariable("APPDATA", buffer);
    }
    if (comptime builtin.target.abi.isAndroid()) {
        return null;
    }
    const is_apple: bool = builtin.target.os.tag == .macos or builtin.target.os.tag == .ios;
    if (comptime is_apple) {
        var home_buffer: [512]u8 = undefined;
        const home: []const u8 = environmentVariable("HOME", &home_buffer) orelse return null;
        return bufPrint(buffer, "{s}/Library/Application Support", .{home}) catch null;
    }
    if (environmentVariable("XDG_DATA_HOME", buffer)) |xdg_data_home| {
        if (xdg_data_home.len > 0) {
            return xdg_data_home;
        }
    }
    var home_buffer: [512]u8 = undefined;
    const home: []const u8 = environmentVariable("HOME", &home_buffer) orelse return null;
    return bufPrint(buffer, "{s}/.local/share", .{home}) catch null;
}

/// The path separator of this system's paths.
const separator: u8 = if (is_windows) '\\' else '/';

/// The program's name, as its folder of values is named - and as X11's window class names it (`x11.zig`): its
/// executable's file name, without `.exe`.
pub fn programName(io: Io, buffer: []u8) ?[]const u8 {
    const path_length: usize = std.process.executablePath(io, buffer) catch return null;
    const path: []const u8 = buffer[0..path_length];
    const name_start: usize = if (std.mem.lastIndexOfScalar(u8, path, separator)) |last| last + 1 else 0;
    const file_name: []const u8 = path[name_start..];
    return if (endsWith(u8, file_name, ".exe")) file_name[0 .. file_name.len - 4] else file_name;
}

/// The folder of this program's values, `<data folder>/zimr/<program>`, written into `buffer`.
fn valuesFolder(io: Io, buffer: []u8) ?[]const u8 {
    var data_buffer: [512]u8 = undefined;
    const data: []const u8 = dataFolder(&data_buffer) orelse return null;
    var program_buffer: [512]u8 = undefined;
    const program: []const u8 = programName(io, &program_buffer) orelse return null;
    return bufPrint(buffer, "{s}{c}zimr{c}{s}", .{ data, separator, separator, program }) catch null;
}

/// The path of `key`'s file in `folder`, with `suffix` after it, written into `buffer`: a letter, a digit or one of
/// `-_.` stays as it is, every other byte becomes `%XX` - so any key is one file's name, the same on every system and
/// as Windows' platform names it.
fn valuePath(
    folder: []const u8,
    key: []const u8,
    suffix: []const u8,
    buffer: []u8,
) ?[]const u8 {
    var path_length: usize = (bufPrint(buffer, "{s}{c}", .{ folder, separator }) catch return null).len;
    for (key) |byte| {
        const is_plain: bool = std.ascii.isAlphanumeric(byte) or indexOfScalar(u8, "-_.", byte) != null;
        const written: []const u8 = if (is_plain)
            bufPrint(buffer[path_length..], "{c}", .{byte}) catch return null
        else
            bufPrint(buffer[path_length..], "%{X:0>2}", .{byte}) catch return null;
        path_length += written.len;
    }
    const extension: []const u8 = bufPrint(buffer[path_length..], ".value{s}", .{suffix}) catch return null;
    return buffer[0 .. path_length + extension.len];
}

/// `key`'s saved bytes in `folder`, read into `buffer`; null when there are none, or they do not fit.
pub fn loadValueIn(
    io: Io,
    folder: []const u8,
    key: []const u8,
    buffer: []u8,
) ?[]u8 {
    var path_buffer: [value_path_room]u8 = undefined;
    const path: []const u8 = valuePath(folder, key, "", &path_buffer) orelse return null;
    return Io.Dir.cwd().readFile(io, path, buffer) catch null;
}

/// Saves `bytes` as `key`'s value in `folder`, the folder made if it is not there: written whole to a new file, then
/// renamed over the old one, so that a program stopped in the middle leaves the old value or the new, never half of
/// one. A save that fails leaves the old value.
pub fn saveValueIn(
    io: Io,
    folder: []const u8,
    key: []const u8,
    bytes: []const u8,
) void {
    var path_buffer: [value_path_room]u8 = undefined;
    var new_path_buffer: [value_path_room]u8 = undefined;
    const path: []const u8 = valuePath(folder, key, "", &path_buffer) orelse return;
    const new_path: []const u8 = valuePath(folder, key, ".new", &new_path_buffer) orelse return;
    Io.Dir.cwd().createDirPath(io, folder) catch return;
    Io.Dir.cwd().writeFile(io, .{ .sub_path = new_path, .data = bytes }) catch return;
    // Both paths are whole - or, in a test, relative to the current folder - so they are renamed from that folder:
    // `renameAbsolute` would assert them absolute.
    const current_folder: Io.Dir = .cwd();
    current_folder.rename(new_path, current_folder, path, io) catch return;
}

/// Removes `key`'s value from `folder`; nothing when it has none.
pub fn removeValueIn(io: Io, folder: []const u8, key: []const u8) void {
    var path_buffer: [value_path_room]u8 = undefined;
    const path: []const u8 = valuePath(folder, key, "", &path_buffer) orelse return;
    Io.Dir.cwd().deleteFile(io, path) catch return;
}

/// The contract's saved values (`loadValue`, `saveValue`, `removeValue`) as files, for a native system: each value
/// one file in this program's folder (`valuesFolder`). Null, or nothing done, where the system has no such folder.
pub fn loadValue(key: []const u8, buffer: []u8) ?[]u8 {
    const io: Io = servicesIo();
    var folder_buffer: [value_path_room]u8 = undefined;
    const folder: []const u8 = valuesFolder(io, &folder_buffer) orelse return null;
    return loadValueIn(io, folder, key, buffer);
}

pub fn saveValue(key: []const u8, bytes: []const u8) void {
    const io: Io = servicesIo();
    var folder_buffer: [value_path_room]u8 = undefined;
    const folder: []const u8 = valuesFolder(io, &folder_buffer) orelse return;
    saveValueIn(io, folder, key, bytes);
}

pub fn removeValue(key: []const u8) void {
    const io: Io = servicesIo();
    var folder_buffer: [value_path_room]u8 = undefined;
    const folder: []const u8 = valuesFolder(io, &folder_buffer) orelse return;
    removeValueIn(io, folder, key);
}

/// The folder holding every program's local machine caches (`zimr/<program>` under it): Windows' `%LOCALAPPDATA%`
/// (falling back to `%APPDATA%`), Linux's `$XDG_CACHE_HOME` or `~/.cache`, macOS/iOS `~/Library/Caches`.
fn cacheBaseFolder(buffer: []u8) ?[]const u8 {
    if (comptime is_windows) {
        if (environmentVariable("LOCALAPPDATA", buffer)) |local_app_data| {
            if (local_app_data.len > 0) {
                return local_app_data;
            }
        }
        return environmentVariable("APPDATA", buffer);
    }
    if (comptime builtin.target.abi.isAndroid()) {
        return null;
    }
    const is_apple: bool = builtin.target.os.tag == .macos or builtin.target.os.tag == .ios;
    if (comptime is_apple) {
        var home_buffer: [512]u8 = undefined;
        const home: []const u8 = environmentVariable("HOME", &home_buffer) orelse return null;
        return bufPrint(buffer, "{s}/Library/Caches", .{home}) catch null;
    }
    if (environmentVariable("XDG_CACHE_HOME", buffer)) |xdg_cache_home| {
        if (xdg_cache_home.len > 0) {
            return xdg_cache_home;
        }
    }
    var home_buffer: [512]u8 = undefined;
    const home: []const u8 = environmentVariable("HOME", &home_buffer) orelse return null;
    return bufPrint(buffer, "{s}/.cache", .{home}) catch null;
}

/// The folder of this program's local caches, `<cache folder>/zimr/<program>`, written into `buffer`.
fn cacheFolder(io: Io, buffer: []u8) ?[]const u8 {
    var base_buffer: [512]u8 = undefined;
    const base: []const u8 = cacheBaseFolder(&base_buffer) orelse return null;
    var program_buffer: [512]u8 = undefined;
    const program: []const u8 = programName(io, &program_buffer) orelse return null;
    return bufPrint(buffer, "{s}{c}zimr{c}{s}", .{ base, separator, separator, program }) catch null;
}

/// Reads a local cache file `file_name` from this program's cache folder into `gpa`-allocated memory (at most
/// `max_bytes`), or returns null when missing, oversized, or unavailable.
pub fn loadCacheFile(gpa: Allocator, file_name: []const u8, max_bytes: usize) ?[]u8 {
    if (comptime host.is_browser) {
        return null;
    }
    const io: Io = servicesIo();
    var folder_buffer: [value_path_room]u8 = undefined;
    const folder: []const u8 = cacheFolder(io, &folder_buffer) orelse return null;
    var path_buffer: [value_path_room]u8 = undefined;
    const path: []const u8 = bufPrint(&path_buffer, "{s}{c}{s}", .{ folder, separator, file_name }) catch return null;
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_bytes)) catch null;
}

/// Saves `bytes` atomically into `file_name` under this program's cache folder (`<path>.new` then rename). Failures
/// are silent: a cache is strictly advisory and rebuilt automatically on the next start if missing.
pub fn saveCacheFile(file_name: []const u8, bytes: []const u8) void {
    if (comptime host.is_browser) {
        return;
    }
    const io: Io = servicesIo();
    var folder_buffer: [value_path_room]u8 = undefined;
    const folder: []const u8 = cacheFolder(io, &folder_buffer) orelse return;
    var path_buffer: [value_path_room]u8 = undefined;
    var new_path_buffer: [value_path_room]u8 = undefined;
    const path: []const u8 = bufPrint(&path_buffer, "{s}{c}{s}", .{ folder, separator, file_name }) catch return;
    const new_path: []const u8 =
        bufPrint(&new_path_buffer, "{s}{c}{s}.new", .{ folder, separator, file_name }) catch return;
    Io.Dir.cwd().createDirPath(io, folder) catch return;
    Io.Dir.cwd().writeFile(io, .{ .sub_path = new_path, .data = bytes }) catch return;
    const current_folder: Io.Dir = .cwd();
    current_folder.rename(new_path, current_folder, path, io) catch return;
}

// ---- Files by path ----
//
// A native program reaches its files by path: a run folder a trainer writes into and a lab reads, a thumbnail
// beside the gallery. Every call goes through the services' own `Io` (`io`). A page has no file system - it reaches
// files through the file dialog (`z.userfile`) - so a web build that calls one of these fails to compile, saying so.

/// Fails the compile of a web build that reaches a file by path.
fn requireFilesByPath() void {
    if (comptime host.is_browser) {
        @compileError("files by path are native only: a page reaches files through the file dialog (z.userfile)");
    }
}

/// The file at `path`, read whole into `gpa`'s memory - at most `most_bytes` - or null when there is none.
pub fn readWhole(
    gpa: Allocator,
    io: Io,
    path: []const u8,
    most_bytes: usize,
) !?[]u8 {
    requireFilesByPath();
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(most_bytes)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => err,
    };
}

/// Writes `bytes` as the file at `path`: whole, to `<path>.new`, then renamed over the old file - a reader sees the
/// old version or the new, never part of one, and a program stopped in the middle of the write leaves the old.
pub fn writeWhole(
    gpa: Allocator,
    io: Io,
    path: []const u8,
    bytes: []const u8,
) !void {
    requireFilesByPath();
    const new_path: []const u8 = try allocPrint(gpa, "{s}.new", .{path});
    defer gpa.free(new_path);
    const current_folder: Io.Dir = .cwd();
    try current_folder.writeFile(io, .{ .sub_path = new_path, .data = bytes });
    try current_folder.rename(new_path, current_folder, path, io);
}

/// A FILE WRITTEN BY APPENDING, for what a program says over hours: opened at its end - made when missing, never
/// cut short - and each write placed after the last, at the length the file had plus what was written since. A file
/// opened again later is appended to after what it holds, so that the writes of one start of a program follow those
/// of the start before. The file is shared while open: another program can read it, as a person reads a log.
pub const AppendingFile = struct {
    file: Io.File,
    /// Where the next write goes: the file's length.
    length: u64,

    pub fn open(io: Io, path: []const u8) !AppendingFile {
        requireFilesByPath();
        const file: Io.File = try Io.Dir.cwd().createFile(io, path, .{ .truncate = false });
        errdefer file.close(io);
        const length: u64 = try file.length(io);
        const appending: AppendingFile = .{ .file = file, .length = length };
        return appending;
    }

    /// Writes `bytes` after everything written before.
    pub fn append(appending: *AppendingFile, io: Io, bytes: []const u8) !void {
        try appending.file.writePositionalAll(io, bytes, appending.length);
        appending.length += bytes.len;
    }

    pub fn close(appending: AppendingFile, io: Io) void {
        appending.file.close(io);
    }
};

/// Whether anything exists at `path`.
pub fn fileExists(io: Io, path: []const u8) bool {
    requireFilesByPath();
    Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// Deletes the file at `path`; nothing when there is none.
pub fn deleteFileIfPresent(io: Io, path: []const u8) !void {
    requireFilesByPath();
    Io.Dir.cwd().deleteFile(io, path) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
}

/// Makes the folder at `path`, and every folder above it that is missing; nothing when it exists.
pub fn makeFolder(io: Io, path: []const u8) !void {
    requireFilesByPath();
    try Io.Dir.cwd().createDirPath(io, path);
}

/// Deletes the folder at `path` with everything in it; nothing when there is none.
pub fn deleteFolder(io: Io, path: []const u8) !void {
    requireFilesByPath();
    try Io.Dir.cwd().deleteTree(io, path);
}

/// One entry of a folder (`listFolder`): its name, owned by the list, and what it is.
pub const FolderEntry = struct {
    name: []const u8,
    kind: Kind,

    pub const Kind = enum { file, folder, other };
};

/// Frees a `listFolder` list and its names.
pub fn freeFolderEntries(gpa: Allocator, entries: []const FolderEntry) void {
    for (entries) |entry| {
        gpa.free(entry.name);
    }
    gpa.free(entries);
}

/// The entries of the folder at `path`, in the order the system lists them, or an empty list when there is no such
/// folder. The names are allocated with `gpa`: free the list with `freeFolderEntries`.
pub fn listFolder(gpa: Allocator, io: Io, path: []const u8) ![]FolderEntry {
    requireFilesByPath();
    var folder: Io.Dir = Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return &.{},
        else => return err,
    };
    defer folder.close(io);
    var entries: ArrayList(FolderEntry) = .empty;
    // On a failure part-way: the names so far, then the list's own memory - whose length is its capacity, not the
    // number of entries, so it is released by the list and never as a slice of its entries.
    errdefer {
        for (entries.items) |listed| {
            gpa.free(listed.name);
        }
        entries.deinit(gpa);
    }
    var iterator: Io.Dir.Iterator = folder.iterate();
    while (try iterator.next(io)) |entry| {
        const kind: FolderEntry.Kind = switch (entry.kind) {
            .file => .file,
            .directory => .folder,
            else => .other,
        };
        const name: []const u8 = try gpa.dupe(u8, entry.name);
        errdefer gpa.free(name);
        try entries.append(gpa, .{ .name = name, .kind = kind });
    }
    return entries.toOwnedSlice(gpa);
}

/// Seconds since the Unix epoch by the system's wall clock: for a moment another program, or another day, compares
/// with - when a file was written. Not for timing a duration: the wall clock can be set back
/// (`monotonicMilliseconds`).
pub fn wallClockSeconds(io: Io) i64 {
    const now: Io.Timestamp = Io.Clock.real.now(io);
    const nanoseconds_per_second: i96 = 1_000_000_000;
    const seconds: i96 = @divFloor(now.nanoseconds, nanoseconds_per_second);
    return @intCast(seconds);
}

/// A MOMENT AS A PERSON READS IT: the date and the time of day to the second, and whether they are the computer's
/// local time or UTC - for a log that a person compares with what the computer did when (a locked screen, an update,
/// another program).
pub const DateAndTime = struct {
    year: u16,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    is_local: bool,

    /// The UTC moment `unix_seconds` after 1970-01-01 00:00:00 UTC, by the proleptic Gregorian calendar
    /// (`std.time.epoch`). A moment before 1970 is read as 1970's first.
    pub fn ofUnixSeconds(unix_seconds: i64) DateAndTime {
        const seconds_since_epoch: u64 = @intCast(@max(unix_seconds, 0));
        const epoch_seconds: std.time.epoch.EpochSeconds = .{ .secs = seconds_since_epoch };
        const year_and_day: std.time.epoch.YearAndDay = epoch_seconds.getEpochDay().calculateYearDay();
        const month_and_day: std.time.epoch.MonthAndDay = year_and_day.calculateMonthDay();
        const day_seconds: std.time.epoch.DaySeconds = epoch_seconds.getDaySeconds();
        const moment: DateAndTime = .{
            .year = year_and_day.year,
            .month = month_and_day.month.numeric(),
            .day = @as(u8, month_and_day.day_index) + 1,
            .hour = day_seconds.getHoursIntoDay(),
            .minute = day_seconds.getMinutesIntoHour(),
            .second = day_seconds.getSecondsIntoMinute(),
            .is_local = false,
        };
        return moment;
    }

    /// The longest `text`: "2026-11-23 18:04:11 local", with room for a year of five digits, as a u16 can hold.
    pub const most_text_bytes: usize = 26;

    /// The moment as "2026-11-23 18:04:11 local" or "... UTC", written into `buffer`.
    pub fn text(moment: DateAndTime, buffer: *[most_text_bytes]u8) []const u8 {
        const zone: []const u8 = if (moment.is_local) "local" else "UTC";
        const written: []const u8 = bufPrint(buffer, "{d:0>4}-{d:0>2}-{d:0>2} {d:0>2}:{d:0>2}:{d:0>2} {s}", .{
            moment.year,
            moment.month,
            moment.day,
            moment.hour,
            moment.minute,
            moment.second,
            zone,
        }) catch unreachable; // lint:off catch-suppression: the buffer holds the longest, a year of five digits
        return written;
    }
};

/// THE DATE AND TIME NOW: on Windows the computer's local time (`GetLocalTime`), its time zone and summer time its
/// own; elsewhere UTC, from the real-time clock (`wallClockSeconds`) - a Unix computer's time zone is in its zone
/// files, which zimr does not read, so its moments are named UTC rather than guessed.
pub fn dateAndTimeNow(io: Io) DateAndTime {
    if (comptime is_windows) {
        var local: win32.SYSTEMTIME = undefined;
        win32.GetLocalTime(&local);
        const moment: DateAndTime = .{
            .year = local.wYear,
            .month = @intCast(local.wMonth),
            .day = @intCast(local.wDay),
            .hour = @intCast(local.wHour),
            .minute = @intCast(local.wMinute),
            .second = @intCast(local.wSecond),
            .is_local = true,
        };
        return moment;
    }
    return DateAndTime.ofUnixSeconds(wallClockSeconds(io));
}

/// The folder this program's executable is in, written into `buffer`; null when the system will not say.
pub fn executableFolder(io: Io, buffer: []u8) ?[]const u8 {
    requireFilesByPath();
    const length: usize = std.process.executableDirPath(io, buffer) catch return null;
    return buffer[0..length];
}

// ---- Child programs ----
//
// A program can start another as a separate process - the gallery an example, a training lab a trainer - so that
// the other runs on its own: a crash or a long computation in it is its own. `ChildProgram` starts one and watches
// it with a thread of its own, which waits for it to end and records how, so that the starting program never waits
// for it. Stopping one is the system's own call, by the id taken as it started: `TerminateProcess` on Windows,
// `SIGTERM` elsewhere. Not `std.process.Child.kill`, which also waits for the child - as its watcher already does -
// and not the child's handle, which its wait closes once the program ends.
//
//     start    idle, closed, failed or not_started  ->  running        (the system would not start it: not_started)
//     its end  running  ->  closed (exit code 0)  or  failed (another exit code, or a signal: 255)
//     stop     running  ->  the system ends it, and its watcher records the end as for any

/// Where a child program is (`ChildProgram.currentState`).
pub const ChildState = enum(u8) {
    /// Not started yet.
    idle,
    /// Started, and not ended yet.
    running,
    /// Ended with exit code 0.
    closed,
    /// Ended with another exit code, or by a signal (`ChildProgram.exit_code`).
    failed,
    /// The system would not start it: most likely its executable is not there.
    not_started,
};

/// A program started from this one, as this one last knows it. The watcher thread writes `exit_code`, then `state`
/// with release ordering; `currentState` reads `state` with acquire ordering, so `exit_code` is complete when the
/// state says the program ended.
pub const ChildProgram = struct {
    state: std.atomic.Value(ChildState) = .init(.idle),
    exit_code: u32 = 0,
    /// The process's id, taken as it starts: what `stop` names.
    process_id: u64 = 0,
    watcher: ?std.Thread = null,

    pub fn currentState(self: *const ChildProgram) ChildState {
        return self.state.load(.acquire);
    }

    /// The system's id of a started child: Windows' process id, or the pid.
    fn processIdOf(child: std.process.Child) u64 {
        if (comptime is_windows) {
            return win32.GetProcessId(child.id.?);
        }
        return @intCast(child.id.?);
    }

    /// A child program's watcher: waits for it to end, then records how - its exit code, or 255 for a program ended by
    /// a signal or whose end could not be read.
    fn watch(
        program: *ChildProgram,
        started_child: std.process.Child,
        io: Io,
    ) void {
        var child: std.process.Child = started_child;
        const termination: std.process.Child.Term = child.wait(io) catch {
            program.exit_code = 255;
            program.state.store(.failed, .release);
            return;
        };
        const exit_code: u32 = switch (termination) {
            .exited => |code| code,
            else => 255,
        };
        program.exit_code = exit_code;
        const ended_state: ChildState = if (exit_code == 0) .closed else .failed;
        program.state.store(ended_state, .release);
    }

    /// Starts `argv` - the executable's path, then its arguments - as a separate process, watched by a thread of
    /// its own. A program already running is left as it is; one the system will not start ends `not_started`.
    pub fn start(self: *ChildProgram, io: Io, argv: []const []const u8) void {
        if (self.currentState() == .running) {
            return;
        }
        // The watcher of the previous run has ended with it: joined before a new one starts.
        if (self.watcher) |previous_watcher| {
            previous_watcher.join();
            self.watcher = null;
        }
        const child: std.process.Child = std.process.spawn(io, .{ .argv = argv }) catch {
            self.state.store(.not_started, .release);
            return;
        };
        self.process_id = processIdOf(child);
        self.exit_code = 0;
        self.state.store(.running, .release);
        self.watcher = std.Thread.spawn(.{}, watch, .{ self, child, io }) catch {
            // Unwatched, nothing would ever record its end and it would show `running` for good: it is ended here
            // instead, and counts as not started.
            var unwatched_child: std.process.Child = child;
            unwatched_child.kill(io);
            self.state.store(.not_started, .release);
            return;
        };
    }

    /// Ends a running program as the system ends one; its watcher then records the end. Nothing for one not running.
    pub fn stop(self: *ChildProgram) void {
        if (self.currentState() != .running) {
            return;
        }
        if (comptime is_windows) {
            const process_id: u32 = @intCast(self.process_id);
            const process: win32.HANDLE = win32.OpenProcess(win32.PROCESS_TERMINATE, 0, process_id) orelse return;
            defer _ = win32.CloseHandle(process);
            _ = win32.TerminateProcess(process, 1);
            return;
        }
        std.posix.kill(@intCast(self.process_id), std.posix.SIG.TERM) catch return;
    }

    /// Lets go of the program: a watcher whose program has ended is joined; one whose program still runs is
    /// detached, and the program keeps running - stop it first to end it.
    pub fn deinit(self: *ChildProgram) void {
        const watcher: std.Thread = self.watcher orelse return;
        if (self.currentState() == .running) {
            watcher.detach();
        } else {
            watcher.join();
        }
        self.watcher = null;
    }
};

const testing = std.testing;
const expect = testing.expect;
const expectEqual = testing.expectEqual;
const expectEqualStrings = testing.expectEqualStrings;

/// Whether this build can reach the environment and the Vulkan loader: through the C library on POSIX systems,
/// through the system's own calls on Windows. The host's tests also build without the C library; there these two
/// tests skip.
const reaches_system_libraries: bool = is_windows or builtin.link_libc;

test "native_os: an unset variable is null; the clock never runs backwards" {
    if (comptime !reaches_system_libraries) {
        return error.SkipZigTest;
    }
    var buffer: [64]u8 = undefined;
    try expect(environmentVariable("ZIMR_NATIVE_OS_TEST_SURELY_UNSET", &buffer) == null);
    const first: f64 = monotonicMilliseconds();
    const second: f64 = monotonicMilliseconds();
    try expect(second >= first);
}

test "native_os: a moment read as a person reads it - its UTC date and time, a leap day's too, and its text" {
    // Unix seconds whose UTC dates a calendar gives: the epoch, a leap day, a year's last second, and a time of day.
    const Known = struct { unix_seconds: i64, year: u16, month: u8, day: u8, hour: u8, minute: u8, second: u8 };
    const known = [_]Known{
        .{ .unix_seconds = 0, .year = 1970, .month = 1, .day = 1, .hour = 0, .minute = 0, .second = 0 },
        .{ .unix_seconds = 1_709_208_000, .year = 2024, .month = 2, .day = 29, .hour = 12, .minute = 0, .second = 0 },
        .{ .unix_seconds = 946_684_799, .year = 1999, .month = 12, .day = 31, .hour = 23, .minute = 59, .second = 59 },
        .{ .unix_seconds = 1_795_455_485, .year = 2026, .month = 11, .day = 23, .hour = 17, .minute = 38, .second = 5 },
    };
    for (known) |expected| {
        const moment: DateAndTime = .ofUnixSeconds(expected.unix_seconds);
        try expectEqual(expected.year, moment.year);
        try expectEqual(expected.month, moment.month);
        try expectEqual(expected.day, moment.day);
        try expectEqual(expected.hour, moment.hour);
        try expectEqual(expected.minute, moment.minute);
        try expectEqual(expected.second, moment.second);
        try expect(!moment.is_local);
    }
    var buffer: [DateAndTime.most_text_bytes]u8 = undefined;
    const afternoon: DateAndTime = .ofUnixSeconds(1_795_455_485);
    try expectEqualStrings("2026-11-23 17:38:05 UTC", afternoon.text(&buffer));
    var local_afternoon: DateAndTime = afternoon;
    local_afternoon.is_local = true;
    try expectEqualStrings("2026-11-23 17:38:05 local", local_afternoon.text(&buffer));
    // The longest text fits: a year of five digits.
    const far: DateAndTime = .{
        .year = 65535,
        .month = 12,
        .day = 31,
        .hour = 23,
        .minute = 59,
        .second = 59,
        .is_local = true,
    };
    try expectEqual(DateAndTime.most_text_bytes, far.text(&buffer).len);
}

test "native_os: a long run's settings - on Windows each asked of the system; elsewhere none, and none to restore" {
    if (comptime is_windows) {
        return error.SkipZigTest;
    }
    try expect(!keepComputerAwake());
    letComputerSleep();
    try expect(!optOutOfPowerThrottling());
    try expect(turnOffConsoleQuickEdit() == null);
}

test "native_os: the processor has a name, and this program's work is told apart from the others'" {
    // lint:off arch-check: only this processor can be asked
    if (comptime builtin.cpu.arch.isX86()) {
        var room: [48]u8 = undefined;
        const name: []const u8 = processorName(&room) orelse return error.NoName;
        try testing.expect(name.len > 3);
        for (name) |letter| {
            try testing.expect(isPrint(letter));
        }
    }
    const io: Io = testing.io;
    const before: ProcessorUse = processorUse(io) orelse return error.SkipZigTest;
    const began_ms: f64 = monotonicMilliseconds();
    var sum: f64 = 0;
    while (monotonicMilliseconds() - began_ms < 100) {
        sum += @sqrt(sum + 1);
    }
    doNotOptimizeAway(sum);
    const now: ProcessorUse = processorUse(io).?;
    // One thread was busy the whole time, unless others took the processor from it. Windows counts in steps of 16 ms.
    try testing.expect(now.own_s - before.own_s > 0.02);
    try testing.expect(now.own_s - before.own_s < 0.2);
    try testing.expect(now.whole_s >= now.busy_s and now.busy_s >= now.own_s);

    // By hand: 40 s of four threads in 10 s, this program 6 of them, the others 10.
    const shares: ProcessorUse.Shares = ProcessorUse.since(
        .{ .own_s = 7, .busy_s = 116, .whole_s = 1040 },
        .{ .own_s = 1, .busy_s = 100, .whole_s = 1000 },
    );
    try testing.expectApproxEqAbs(0.15, shares.own, 1e-9);
    try testing.expectApproxEqAbs(0.25, shares.others, 1e-9);
}

test "native_os: the Vulkan loader opens with its entry point, or is reported missing" {
    if (comptime !reaches_system_libraries) {
        return error.SkipZigTest;
    }
    const library: VulkanLibrary = openVulkanLibrary() catch |err| {
        // A machine without a Vulkan driver: the one failure that is not a bug.
        try testing.expectEqual(VulkanLibraryError.VulkanNotInstalled, err);
        return;
    };
    defer closeVulkanLibrary(library);
    try expect(@intFromPtr(library.get_instance_proc_address) != 0);
}

test "native_os: a saved value reads back, is replaced whole, and is gone once removed" {
    const io: Io = servicesIo();
    const folder: []const u8 = ".zig-cache/tmp/native_os_values_test";
    // lint:off catch-suppression: a folder from an earlier run, or none
    Io.Dir.cwd().deleteTree(io, folder) catch {};
    // lint:off catch-suppression: the test's own folder, removed as far as it can be
    defer Io.Dir.cwd().deleteTree(io, folder) catch {};
    var buffer: [64]u8 = undefined;
    try expect(loadValueIn(io, folder, "best score/level 1", &buffer) == null);
    saveValueIn(io, folder, "best score/level 1", "1200");
    try testing.expectEqualStrings("1200", loadValueIn(io, folder, "best score/level 1", &buffer).?);
    saveValueIn(io, folder, "best score/level 1", "980");
    try testing.expectEqualStrings("980", loadValueIn(io, folder, "best score/level 1", &buffer).?);
    removeValueIn(io, folder, "best score/level 1");
    try expect(loadValueIn(io, folder, "best score/level 1", &buffer) == null);
    // The key's space and slash escaped, so it is one file's name.
    var path_buffer: [value_path_room]u8 = undefined;
    const path: []const u8 = valuePath(folder, "best score/level 1", "", &path_buffer).?;
    try expect(endsWith(u8, path, "best%20score%2Flevel%201.value"));
}

test "native_os: a file written whole reads back, is listed in its folder, and is gone once deleted" {
    const io: Io = servicesIo();
    const gpa: Allocator = testing.allocator;
    const folder: []const u8 = ".zig-cache/tmp/native_os_files_test";
    // lint:off catch-suppression: a folder from an earlier run, or none
    Io.Dir.cwd().deleteTree(io, folder) catch {};
    // lint:off catch-suppression: the test's own folder, removed as far as it can be
    defer Io.Dir.cwd().deleteTree(io, folder) catch {};
    try makeFolder(io, folder ++ "/inner");
    const path: []const u8 = folder ++ "/weights";
    try expect(!fileExists(io, path));
    try expect(try readWhole(gpa, io, path, 1024) == null);
    try writeWhole(gpa, io, path, "first");
    try writeWhole(gpa, io, path, "second, whole");
    const read_back: []u8 = (try readWhole(gpa, io, path, 1024)).?;
    defer gpa.free(read_back);
    try testing.expectEqualStrings("second, whole", read_back);
    try expect(!fileExists(io, path ++ ".new"));
    const entries: []FolderEntry = try listFolder(gpa, io, folder);
    defer freeFolderEntries(gpa, entries);
    var file_count: usize = 0;
    var folder_count: usize = 0;
    for (entries) |entry| {
        switch (entry.kind) {
            .file => file_count += 1,
            .folder => folder_count += 1,
            .other => {},
        }
    }
    try testing.expectEqual(@as(usize, 1), file_count);
    try testing.expectEqual(@as(usize, 1), folder_count);
    try deleteFileIfPresent(io, path);
    try deleteFileIfPresent(io, path);
    try expect(!fileExists(io, path));
    const missing: []FolderEntry = try listFolder(gpa, io, folder ++ "/no such folder");
    try testing.expectEqual(@as(usize, 0), missing.len);
}

test "native_os: a file appended to over two openings holds both writes in order; a new one is made" {
    const io: Io = servicesIo();
    const gpa: Allocator = testing.allocator;
    const folder: []const u8 = ".zig-cache/tmp/native_os_appending_test";
    // lint:off catch-suppression: a folder from an earlier run, or none
    Io.Dir.cwd().deleteTree(io, folder) catch {};
    // lint:off catch-suppression: the test's own folder, removed as far as it can be
    defer Io.Dir.cwd().deleteTree(io, folder) catch {};
    try makeFolder(io, folder);
    const path: []const u8 = folder ++ "/console.txt";
    var first: AppendingFile = try .open(io, path);
    try expectEqual(@as(u64, 0), first.length);
    try first.append(io, "the first start\n");
    try first.append(io, "its second line\n");
    first.close(io);
    var second: AppendingFile = try .open(io, path);
    try expectEqual(@as(u64, 32), second.length);
    try second.append(io, "the second start\n");
    second.close(io);
    const read_back: []u8 = (try readWhole(gpa, io, path, 1024)).?;
    defer gpa.free(read_back);
    try expectEqualStrings("the first start\nits second line\nthe second start\n", read_back);
}

/// Waits for `program` to end, at most five seconds, looking every millisecond.
fn waitForEnd(io: Io, program: *const ChildProgram) void {
    var polls: u32 = 0;
    const one_millisecond: Io.Clock.Duration = .{ .raw = .fromMilliseconds(1), .clock = .awake };
    while (program.currentState() == .running and polls < 5000) : (polls += 1) {
        // lint:off catch-suppression: a sleep cut short only polls once more
        one_millisecond.sleep(io) catch {};
    }
}

test "native_os: a child program's end is recorded - its exit code - and one that cannot start says so" {
    const io: Io = servicesIo();
    // A shell to run: present on the systems the host's tests run on, Linux and macOS.
    if (comptime is_windows) {
        return error.SkipZigTest;
    }
    if (!fileExists(io, "/bin/sh")) {
        return error.SkipZigTest;
    }
    {
        var exits_three: ChildProgram = .{};
        defer exits_three.deinit();
        exits_three.start(io, &.{ "/bin/sh", "-c", "exit 3" });
        waitForEnd(io, &exits_three);
        try testing.expectEqual(ChildState.failed, exits_three.currentState());
        try testing.expectEqual(@as(u32, 3), exits_three.exit_code);
    }

    var missing: ChildProgram = .{};
    defer missing.deinit();
    missing.start(io, &.{"/no/such/program"});
    try testing.expectEqual(ChildState.not_started, missing.currentState());
}

test "native_os: of threads that come at the same moment one prepares, and all see it prepared" {
    const Shared = struct {
        once: Once = .{},
        may_go: std.atomic.Value(bool) = .init(false),
        // No atomic: `Once` alone has to keep the one that writes it and those that read it apart.
        prepared_count: u32 = 0,

        fn use(self: *@This(), out_seen: *u32) void {
            while (!self.may_go.load(.acquire)) {
                std.atomic.spinLoopHint();
            }
            if (self.once.begin()) {
                self.prepared_count += 1;
                self.once.finish();
            }
            out_seen.* = self.prepared_count;
        }
    };
    for (0..50) |_| {
        var shared: Shared = .{};
        var seen: [4]u32 = @splat(0);
        var users: [4]std.Thread = undefined;
        for (&users, &seen) |*user, *out_seen| {
            user.* = try std.Thread.spawn(.{}, Shared.use, .{ &shared, out_seen });
        }
        shared.may_go.store(true, .release);
        for (users) |user| {
            user.join();
        }
        try testing.expectEqualSlices(u32, &.{ 1, 1, 1, 1 }, &seen);
    }
}

test "native_os: a child program started through the services' Io inherits the program's environment" {
    if (comptime !reaches_system_libraries) {
        return error.SkipZigTest;
    }
    const io: Io = servicesIo();
    // A variable every system sets, tested by the system's own shell: exit 0 when the child sees it, 3 when not.
    // A child with an empty environment - `Io.Threaded`'s default - exits 3.
    var shell_buffer: [512]u8 = undefined;
    const windows_test: []const u8 = "if defined SystemRoot (exit 0) else (exit 3)";
    const posix_test: []const u8 = "test -n \"$PATH\" || exit 3";
    var argv_buffer: [4][]const u8 = undefined;
    const argv: []const []const u8 = if (comptime is_windows) windows: {
        var root_buffer: [256]u8 = undefined;
        const system_root: []const u8 = environmentVariable("SystemRoot", &root_buffer) orelse
            return error.SkipZigTest;
        const shell: []const u8 = try bufPrint(&shell_buffer, "{s}\\System32\\cmd.exe", .{system_root});
        argv_buffer = .{ shell, "/d", "/c", windows_test };
        break :windows &argv_buffer;
    } else posix: {
        if (!fileExists(io, "/bin/sh")) {
            return error.SkipZigTest;
        }
        argv_buffer[0..3].* = .{ "/bin/sh", "-c", posix_test };
        break :posix argv_buffer[0..3];
    };
    var program: ChildProgram = .{};
    defer program.deinit();
    program.start(io, argv);
    waitForEnd(io, &program);
    try testing.expectEqual(ChildState.closed, program.currentState());
}
