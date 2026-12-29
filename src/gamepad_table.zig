//! src/gamepad_table.zig - where the buttons and sticks of other makers' gamepads are, for `gamepads.zig`.
//!
//! WRITTEN BY `tools/gamepad_table_gen.zig`, whose head says from what and how; do not edit it. A layout is one byte
//! for each place of a gamepad: the 17 buttons in the contract's order, then left x, left y, right x and right y,
//! each as its lower and its upper half. `gamepads.sourceValue` says what a byte stands for.
//!
//! Altered from two tables, SDL 3's own and the community's SDL_GameControllerDB, and SDL 3's list of makes, which
//! come under this license:
//!
//!     Simple DirectMedia Layer
//!     Copyright (C) 1997-2026 Sam Lantinga <slouken@libsdl.org>
//!
//!     This software is provided 'as-is', without any express or implied warranty. In no event will the authors be
//!     held liable for any damages arising from the use of this software.
//!
//!     Permission is granted to anyone to use this software for any purpose, including commercial applications, and
//!     to alter it and redistribute it freely, subject to the following restrictions:
//!
//!     1. The origin of this software must not be misrepresented; you must not claim that you wrote the original
//!        software. If you use this software in a product, an acknowledgment in the product documentation would be
//!        appreciated but is not required.
//!     2. Altered source versions must be plainly marked as such, and must not be misrepresented as being the
//!        original software.
//!     3. This notice may not be removed or altered from any source distribution.

const GamepadKind = @import("platform/contract.zig").GamepadKind;

pub const place_count: usize = 25;

/// One byte for each place: where the gamepad reports it, 0xff for a place that it does not have.
pub const Layout = [place_count]u8;

/// One gamepad of the tables, by the numbers its system gives.
pub const Pad = struct {
    vendor: u16,
    product: u16,
    /// The version of its firmware or driver, which decides on Linux and on a Mac; 0 on Windows.
    version: u16 = 0,
    /// The checksum of its name, for the few that share their numbers with another gamepad; 0 elsewhere.
    name_crc: u16 = 0,
    /// Its layout's place in the system's list.
    layout: u16,
    /// How it is connected, as Linux numbers it: 3 a cable, 5 Bluetooth, 6 no device but a program.
    bus: u8 = 3,
    /// Whether A is to the right and B below, as Nintendo prints them.
    has_nintendo_letters: bool = false,
};

/// What is printed on the buttons of a gamepad, by its numbers.
pub const Make = struct { vendor: u16, product: u16, kind: GamepadKind };

/// One system's gamepads and the layouts they share.
pub const Table = struct { pads: []const Pad, layouts: []const Layout };

const windows_layouts = [_]Layout{
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xd2\xd2\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc4\xb4".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xb2\xc2\xb3\xc3".*,
    "\x02\x01\x03\x00\x04\x05\xff\xff\x08\x09\xff\xff\xc4\xb4\xc3\xb3\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0b\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x21\x05\xff\xff\x06\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x02\xff\xff\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\xff\x07\x83\x84\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x01\x00\x02\x03\xff\x07\x83\x84\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x01\x00\x02\x03\xff\x07\x83\x84\xff\x09\xff\xff\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\xff\xff\x06\xff\x09\x07\xff\x08\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x01\x03\x00\x04\x05\x83\x84\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x03\x04\xff\x06\xff\x02\x07\x09\xff\xff\x02\x0e\x0f\x0d\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\xff\xff\x07\x05\x04\xff\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x01\x02\x03\x00\x04\x05\x06\x07\x09\x08\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\xff\xff\x06\x07\xff\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x00\x03\x02\x05\x04\xff\xff\x0a\x06\x08\x07\xd0\xd2\xd3\xd1\x0b\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x08\x09\xff\x0b\xd0\xd2\xd3\xd1\xff\xc2\xb2\xc3\xb3\xc0\xb0\xc1\xb1".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x82\x0d\x83\x0c\xff\xff\x84\x0b\xff\x03\xff\xff\x04\x06\x07\x05\xff\xc1\xb1\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\xc2\xb5\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x04\x01\x05\x06\x07\xff\xff\x02\x03\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\xff\xff\xff\xff\xff\xff\x02\x03\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x08\x09\x0a\x0b\x0d\x0c\x0e\x0f\x04\x05\x06\x07\x00\x01\x02\x03\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x06\x09\x07\x0c\x0a\xff\xff\xd0\xd2\xd3\xd1\x0b\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x02\x01\x03\x04\x06\x05\x07\x09\x0a\x0b\x0c\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x02\x01\x03\x04\x06\x05\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\xff\xff\xff\xff\xff\xff\xc5\xb5\xff\xff\x05\xff\x06\x08\x09\x07\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x83\x84\x04\x05\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x07\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x02\x00\x03\x04\x05\xa3\xa4\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x05\x02\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\x09\x08\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x02\x07\x05\x09\x08\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\xff\xff\x04\x05\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x03\x02\x01\x00\x06\x07\x08\xff\x04\x05\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xc0\xb0\xb1\xc1".*,
    "\x00\x01\x02\x03\x05\x04\x0a\x0b\x07\x06\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x05\x04\x0a\x07\x07\x06\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x0a\x0b\x05\x04\x07\x06\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\xb2\xc2\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x08\x09\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\x0a\x08\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\x08\xff\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\xa5\xa2\x02\x08\x08\x05\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x04\xff\x09\x0a\x06\x07\x08\xff\x05\x02\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\xc4\x05\xb4\x02\x0a\x08\xff\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc5\xb5".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x09\x08\xff\xff\xc3\xb3\xc5\xb5\xff\xc0\xb0\xc1\xb1\xc4\xb4\xc2\xb2".*,
    "\x01\x02\x00\x03\x04\x05\xff\xff\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xd3\xd1\xd0\xd2\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\xff\x08\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x06\x07\x08\x09\x0a\x0b\x0c\x0d\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0c\x0d\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x82\x05\x83\x02\xff\x08\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\x00\x03\x06\x07\x04\x05\xff\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x06\x05\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x00\x01\x02\x03\x04\x06\x05\x07\x08\x0a\x0c\x0b\xd0\xd2\xd3\xd1\x09\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x01\x03\x00\x06\x07\xa3\xa4\x09\x08\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x10\xff\xff\x11\x0a\x08\xff\xff\xff\x01\xff\x04\x06\x07\x05\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\xff\xff\x08\x09\xff\xff\x0c\x0d\x0f\x0e\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x0a\x0b\x08\x09\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x0a\x0b\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x03\x00\x01\x08\x0b\x0c\x0d\x11\x14\x0e\x0f\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x0a\x0b\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x03\x02\x06\x07\x04\x05\x08\x09\x0b\x0c\x0d\x0e\x0f\x10\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x0d\x08\x0a\xff\xff\xff\xff\xff\xff\xd3\xd1\xd0\xd2\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x0c\x09\x0b\xff\xff\xff\xff\xff\xff\xd3\xd1\xd0\xd2\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x06\x0f\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\xff\xff\x04\x05\x06\x0a\xff\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\x03\x08\x07\x02".*,
    "\x00\x01\x02\x03\x0c\x04\x0d\x05\x0e\x06\x0f\x07\x0b\x08\x0a\x09\x10\xc0\xb0\xb1\xc1\xc2\xb2\xb3\xc3".*,
    "\x01\x03\x00\x02\x0d\x05\x0c\x04\xff\x06\xff\xff\x0b\x08\x0a\x09\x10\xc0\xb0\xb1\xc1\xc2\xb2\xb3\xc3".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x0a\x0b\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x02\x04\x05\xff\xff\x06\x07\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x02\x01\x03\x04\x05\x06\x07\xff\xff\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x09\x07\x08\x05\x02\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\x08\x09\xff\xff\xc1\xb1\xc0\xb0\x0a\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x04\x04\x06\x02\x07\x03\xff\xff\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x04\x05\x06\x02\x07\x03\xff\xff\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xc2\xb2\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x08\x09\x06\x07\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x10\x13\x11\x12\x06\x07\x08\x09\x0a\x0b\x0d\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0f\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x09\x08\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x03\x04\x00\x01\x06\x07\x08\x09\xff\x0a\x02\x05\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x03\x04\x00\x01\x06\x02\x07\x05\xff\xff\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x03\x04\x00\x01\x06\x07\x08\x09\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x04\x05\x01\x02\x06\x07\x08\x09\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x03\x04\x00\x01\x06\x02\x07\x05\xff\xff\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x0a\x0b\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x05\x04\x06\x07\x0d\x0c\x0e\x0f\x08\x09\x0a\x0b\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x01\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xd3\xd1\xd0\xd2\xff\xff\xff\xff".*,
    "\x02\x03\x00\x01\x06\x04\x07\x05\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x03\x00\x01\x06\x04\x07\x05\xff\xff\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x09\x08\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x0c\x09\x0a\x0b\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc4\xb4".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x09\x08\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\x00\x03\x04\x05\xb3\xc3\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc4\xb4".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x0b\xff\x08\x09\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x09\x08\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x03\xff\xff\x06\x07\x09\xff\xff\x08\xff\xff\x0a\x0b\x0c\x0d\xff\xc0\xb0\xc1\xb1\x04\x02\x05\x01".*,
    "\x07\x06\x04\x05\x00\x02\x01\x03\x0a\x0c\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x09\x07\x08\x04\x00\x02\x01\x03\xff\x0c\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\xff\xff\xff\xff\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x07\x05\x06\x04\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x0a\x0b\x06\x08\x07\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x05\x0a\x0b\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x08\x09\x06\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x0a\x0b\x06\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x0a\x0b\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc7\xb7\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x05\x0a\x0b\x06\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x02\x00\x03\x05\x04\x84\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x05\x04\x07\x06\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x82\x82\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x82\x06\x07\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x02\x01\x03\x06\x09\x04\x05\x07\x08\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\xff\xff\xff\xff\xff\xff\x02\x03\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x02\x01\x03\x04\x06\x05\x07\xff\xff\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x03\x00\x01\x04\x06\x05\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x03\x00\x01\x04\x06\x05\x07\x08\x09\x0a\x0b\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x03\x00\x01\x04\x06\x05\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x02\x04\x03\x05\x06\x08\x07\x09\x0a\x0b\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc4\xb4\xc2\xb2".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x06\xff\xff\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\xff\xff\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x0d\x05\x0e\x07\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x00\x03\x06\x07\x04\x05\x09\x08\x0a\x0b\xd0\xd3\xd2\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x02\x04\x05\x06\x07\x08\x09\xff\xff\x0b\x0d\x0c\x0e\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x05\x07\x04\x06\x09\x08\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x05\x06\x00\x03\x04\x07\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x05\x07\x04\x06\x09\x08\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\xff\xff\x84\x85\xff\x07\xff\xff\xd0\xd2\xd3\xd1\x06\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\xff\x06\x85\x84\xff\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xb3\xc3".*,
    "\x09\x08\x07\x06\x05\x04\x83\x84\x0b\x00\x03\x02\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x0b\x0a\x09\x08\x07\x06\x84\x85\x0d\x03\x05\x04\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc6\xb6".*,
    "\x00\x01\x04\x06\x06\x07\x08\x09\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x04\x02\x08\x03\xff\x00\xff\x01\x06\x07\xff\xff\xc1\xb1\xc0\xb0\x09\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x04\x02\x08\x03\xff\x00\xff\x01\x06\x07\xff\xff\xff\xff\xff\xff\x09\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x02\x03\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x09\x0a\x07\x08\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\x0a\x0b\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x02\x01\x03\xff\x06\x84\x83\xff\x07\xff\xff\x0b\x0a\x08\x09\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x0b\x08\x09\x00\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x0d\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x02\x00\x03\x05\x04\x07\x06\x0c\x09\xff\xff\xd0\xd2\xd3\xd1\x08\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x0a\x0b\x07\x06\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x0a\x0b\x07\x06\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\xa2\xa5\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x01\x03\x00\x06\x04\x07\x05\x08\x09\xff\xff\xc4\xb4\xc3\xb3\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\xff\xff\xff\xff\xff\x05\xff\x09\xff\xff\xc4\xb4\xc3\xb3\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\xff\x04\xff\x05\x08\x09\xff\xff\xc4\xb4\xc3\xb3\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\xff\x04\xff\x05\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc3\xb3\xc4\xb4\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\xff\xff\xff\xff\x04\x05\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x06\x05\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\xff\xff\xff\xff\xff\xff\x03\x02\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x00\x01\x02\x03\x04\x05\x82\xff\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x00\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\xff\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x03\x01\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x06\x05\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x05\x07\x02\xff\x08\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x0b\x09\x0a\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x0b\x09\x0a\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x03\x04\x06\x02\x05\x07\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\xff\xff\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\xff\x02\x00\x03\x04\x05\x06\x01\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x02\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\xff\xff\xff\xff\xff\xff\x02\x03\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x08\x09\x06\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x0a\x05\x0b\x07\x08\x09\x04\x06\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x05\x07\x04\x06\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x09\x08\xff\xff\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x0d\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x04\x02\x01\x03\x06\xff\xff\x0b\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x82\x85\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x09\x0a\x84\x85\x04\x06\x07\x08\x0b\x0c\x0d\x0e\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x02\x04\x05\xff\xff\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\xff\xff\xff\xff\xff\xff\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\xb2\xc2\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x03\x02\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\xff\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x09\x08\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x03\x00\x01\x04\x06\x05\x07\xff\x09\x0a\x0b\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x0a\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x0a\x08\xff\xff\xd0\xd2\xd3\xd1\x09\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\x04\x03\x08\x09\x06\x07\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x00\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0c\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x83\x84\x12\x09\x0a\x0b\x0c\x0d\x0e\x0f\x13\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x00\x03\x02\x04\x06\x05\x07\x08\xff\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x08\x07\x09\x0c\x0e\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x06\x07\x04\x05\x00\x01\xff\xff\x02\x03\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\xff\xff\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x03\x00\x01\x06\x07\x08\x09\x04\x05\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc4\xb4".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x0f\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc2\xb2".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\xff\xff\xc2\xc5\xff\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x02\x01\x03\x08\x09\x0a\x0b\x04\x05\x06\x07\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x07\x06\xff\xff\x0d\x0c\x05\xff\xff\x04\xff\xff\x03\x02\x01\x00\xff\xc0\xb0\xc1\xb1\x09\x08\x0b\x0a".*,
    "\x02\x03\x00\x01\x05\x04\x06\x07\x08\xff\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x09\x0a\x0b\x0c\x0f\x04\x0d\x0e\x05\x06\x07\x08\x10\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x0b\x09\x0a\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x02\x01\x03\x04\x06\x05\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc1\xb1\xc2\xb2".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0b\x0c\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x01\x00\xff\xff\xff\xff\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\xff\x05\x07\x02\xff\x06\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x02\xff\xff\xff\xff\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x00\x01\x03\x04\x05\x02\x06\x07\xff\x08\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\xff\xff\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x02\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x83\x84\x08\x09\x06\x07\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x00\x01\x02\x03\x04\x06\x05\x07\xff\xff\x0a\x0b\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x05\xb2\xc2\x06\x07\x08\x09\x0b\x0e\x0c\x0d\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\xff\x82\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x0c\x07\x08\x09\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb2\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x0a\x0b\x06\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x82\x83\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\x00\x03\xff\x04\xff\x05\x09\x08\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\xff\xff\xff\xff\xff\x02\xff\x03\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x03\x00\x02\x06\x07\x08\x09\x04\x05\x0e\x0f\x0a\x0b\x0c\x0d\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x04\x00\x05\x01\x06\x07\xff\xff\x02\x03\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x04\x01\x05\x06\x07\xff\xff\x02\x03\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x03\x04\x06\x07\x84\x83\xff\xff\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x05\x0c\x0b\x08\x09\x06\x07\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x1b\x1a\x19\x18\x17\x16\x15\x14\x13\x12\x11\x10\xd0\xd2\xd3\xd1\x06\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb5".*,
    "\x00\x01\x02\x03\x04\x05\x83\x84\x06\x07\x0a\x0b\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x09\x08\x0a\x0b\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x05\x06\x01\x02\x00\x03\x04\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x08\x09\x08\x07\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\xc4\x84\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x03\x01\x00\xff\x07\x83\x84\xff\x09\xff\xff\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x00\x01\x02\x03\x06\x04\x07\x05\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x02\x03\x04\x05\x83\x86\x07\x06\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x0a\x0b\x07\x06\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x05\x85\x82\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x01\x03\x00\x04\x05\x04\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc1\xb1\xc0\xb0\xc3\xb3\xc2\xb2".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc4\xb4\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\xff\xff\xff\xff\x06\x07\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x03\x04\x00\x01\x02\x05\xff\xff\x07\x06\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\xff\xff\xff\xff\x01\x00\x03\x02\xff\xff\x04\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\xff\xff\xc4\xb4\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\xff\xff\xff\xff\xff\xff\x02\x03\xff\xff\xc4\xb4\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x05\x03\x04\x02\x08\x09\x06\x07\x0c\x0d\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x04\x05\x06\x02\x07\x03\x09\x08\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x06\x07\x04\x05\x09\x08\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x02\x0f\x0d\x05\xd0\xd2\xd3\xd1\x0b\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb2\xc3\xb3\xc4\xb5".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x09\x08\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x21\x05\x06\x07\x07\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x02\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x03\x02\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x0f\x0e\x0d\x0c\x0b\x0a\x82\x85\x07\x06\x09\x08\xd0\xd2\xd3\xd1\x05\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x03\x01\x04\x00\xff\xff\xff\xff\x07\x06\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb2\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\xff\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x03\x00\x01\x02\x04\x05\xff\xff\xff\x07\xff\xff\x0b\x0a\x09\x08\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x08\x87\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x14\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x06\x07\x09\x0a\x0c\x0d\x0e\x0f\x10\x11\x13\x14\xd0\xd2\xd3\xd1\x12\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x03\x01\x02\x04\x05\x82\x0d\xff\xff\x06\x07\x08\x09\x0a\x0b\x0e\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\xff\xff\xff\xff\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x07\x06\xff\xff\xff\xff\xff\xff\x05\x04\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x0a\x09\xff\xff\x82\x83\xff\x03\xff\xff\x04\x05\x06\x07\xff\xc0\xb0\xff\xff\xff\xff\xc1\xb1".*,
    "\x02\x01\x0b\x0c\x0d\x00\x08\x0a\x04\x03\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\xff\xff\xff\xff\xff\xff\xff\xff\xd0\xd2\xd3\xd1\xff\xc1\xb1\xc2\xb2\xff\xff\xff\xff".*,
    "\x00\x01\xff\xff\x06\x02\x05\xff\x04\x03\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x04\x00\x05\x06\x07\xff\xff\xff\x03\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x04\x00\x05\x06\x07\x08\x09\x02\x03\xff\xff\x0c\x0d\x0e\x0f\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x07\x01\x08\xff\x02\xb5\xb2\xff\x03\xff\xff\x0a\x0b\x0c\x0d\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\xff\xff\x04\x05\x02\xff\xff\x03\xff\xff\x0a\x0b\x0c\x0d\xff\xc0\xb0\xc1\xb1\x08\x09\x06\x07".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\xff\x08\xff\xff\x0c\x0d\x0e\x0f\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x06\x07\x08\x09\x05\x04\x0a\x0b\x0c\x0d\x0e\x0f\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x04\x00\x05\x06\x07\xff\xff\x02\x03\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x07\x01\x08\xff\x02\x04\x05\xff\x03\xff\xff\x0a\x0b\x0c\x0d\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x00\x05\x04\xff\xff\xb5\xb2\xff\x03\xff\xff\x0c\x0d\x0e\x0f\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x0d\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\xff\xff\xff\xff\xff\xff\x07\x06\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x08\x06\x09\x07\x0a\x0b\xff\xff\xff\xff\xff\xff\x02\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\xff\xff\x06\x07\x08\x09\xff\x0b\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x03\x01\x04\xff\x0a\x85\x84\xff\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\xb5\xc3\x06\x07\x08\x09\xc5\x0b\x0d\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc2\xb2\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc2\xb2\xc3\xb3\xc5\xb5".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\xff\xff\x06\x07\x0a\xff\xff\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\x04\x09\x08\x03".*,
    "\x01\x00\x04\x03\xff\x06\xff\x07\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc5\xb5".*,
    "\x00\x01\x03\x04\xff\x06\xff\x07\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc2\xb2\xc3\xb3\xc5\xb5".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc2\xb2\xc3\xb3\xc5\xb5".*,
    "\x01\x00\xff\xff\xff\xff\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc2\xb2\xc3\xb3\xc5\xb5".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc2\xb2\xc3\xb3\xc5\xb5".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x08\x06\x09\x07\xff\x0a\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc2\xb2\xc3\xb3\xc5\xb5".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\xff\xff\xc2\xb2\xc0\xb0\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x01\x02\xff\xff\x04\x05\x06\xff\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\xff\xff\x04\x05\x0e\xff\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\x08\x0b\x0c\x0d".*,
    "\x00\x01\xff\xff\x02\x03\xff\xff\x04\x05\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x03\x07\x02\x06\x00\x01\xff\xff\x05\x04\xff\xff\xc4\xb4\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x02\x01\x03\x0a\x0b\x83\x84\x11\x10\x08\x09\x04\x05\x06\x07\x12\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x00\x03\x02\x0a\x0b\x83\x84\x11\x10\x08\x09\x04\x05\x06\x07\x12\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x04\x00\x03\x08\x09\x06\x07\x0a\x0b\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x04\x00\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xc3\xb3\xc4\xb4".*,
    "\x01\x02\xff\xff\x04\x05\x06\xff\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x02\x01\xff\xff\x04\x05\x06\xff\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x05\x04\x05\x07\x06\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\xff\xff\xff\xff\xff\xff\x04\x03\xff\xff\xd0\xd2\xd3\xd1\x02\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x0a\x09\x06\x07\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x04\x05\x07\x08\x0a\x0b\x0c\x0d\x0e\x0f\x11\x12\xd0\xd2\xd3\xd1\x10\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x04\x05\x01\x02\x0a\x08\xc4\xb4\x06\x03\x00\x09\x0d\x0f\x0e\x10\xff\xc0\xb0\xc1\xb1\xd3\xd1\xd0\xd2".*,
    "\x00\x01\x03\x04\x02\x05\x83\x84\x10\x13\x09\x0a\xd0\xd2\xd3\xd1\x06\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x0b\x09\x0a\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x04\x05\x00\x01\x02\x06\x03\x07\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x00\x03\x04\x05\x06\x07\x08\x0b\x09\x0a\xd0\xd3\xd2\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x0e\x0d\x0f\x0c\x0a\x0b\x08\x09\x00\x03\x01\x02\x04\x06\x07\x05\x10\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x06\x07\x04\x05\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x04\x05\x82\x85\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x05\x00\x04\x06\x07\xff\xff\x02\x03\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x05\x06\xff\x07\xff\x03\xff\x00\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\xff\xff\xff\xff\x05\xff\x07\xff\x00\xff\xff\xff\x08\x0b\x09\x0a\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
};

const windows_pads = [_]Pad{
    .{ .vendor = 0x0010, .product = 0x0082, .layout = 0 }, // PS360+ v1.66
    .{ .vendor = 0x0079, .product = 0x0002, .layout = 1 }, // King PS3 Controller
    .{ .vendor = 0x0079, .product = 0x0006, .name_crc = 0x5811, .layout = 1 }, // SPEEDLINK STRIKE Gamepad
    .{ .vendor = 0x0079, .product = 0x0006, .name_crc = 0xc77a, .layout = 2 }, // Defender Joystick Cobra R4
    .{ .vendor = 0x0079, .product = 0x0007, .layout = 1 }, // Betop Gamepad
    .{ .vendor = 0x0079, .product = 0x000a, .layout = 1 }, // USB Gamepad
    .{ .vendor = 0x0079, .product = 0x0011, .layout = 3, .has_nintendo_letters = true }, // Retrolink SNES Controller
    .{ .vendor = 0x0079, .product = 0x0016, .layout = 4 }, // Retro Fighters D6
    .{ .vendor = 0x0079, .product = 0x0122, .layout = 5 }, // Game Controller for PC
    .{ .vendor = 0x0079, .product = 0x0126, .layout = 6 }, // TGZ Controller
    .{ .vendor = 0x0079, .product = 0x1800, .layout = 7 }, // Mayflash WiiU Pro Game Controlle
    .{ .vendor = 0x0079, .product = 0x1803, .layout = 8 }, // Mayflash Wii DolphinBar
    .{ .vendor = 0x0079, .product = 0x1804, .layout = 9 }, // Super Famicom Controller
    .{ .vendor = 0x0079, .product = 0x181a, .layout = 10 }, // Venom PS4 Arcade Joystick
    .{ .vendor = 0x0079, .product = 0x181b, .layout = 11 }, // Venom Arcade Joystick
    .{ .vendor = 0x0079, .product = 0x181c, .layout = 12 }, // STK-7024X
    .{ .vendor = 0x0079, .product = 0x1824, .layout = 13 }, // Mega Drive Controller
    .{ .vendor = 0x0079, .product = 0x1830, .layout = 14 }, // Mayflash F300 Arcade Joystick
    .{ .vendor = 0x0079, .product = 0x1843, .layout = 15 }, // Nintendo GameCube Controller
    .{ .vendor = 0x0079, .product = 0x1844, .layout = 15 }, // Nintendo GameCube Controller
    .{ .vendor = 0x0079, .product = 0x1845, .layout = 16 }, // NEXiLUX GameCube Adapter
    .{ .vendor = 0x0079, .product = 0x1846, .layout = 16 }, // GameCube Adapter
    .{ .vendor = 0x0079, .product = 0x1847, .layout = 17 }, // GameCube Controller
    .{ .vendor = 0x0079, .product = 0x184f, .layout = 18 }, // ZD-T Android
    .{ .vendor = 0x0079, .product = 0x1879, .layout = 19 }, // Mayflash N64 Adapter
    .{ .vendor = 0x0079, .product = 0x188f, .layout = 20 }, // Rapoo Gamepad
    .{ .vendor = 0x0079, .product = 0x18ae, .layout = 21 }, // Mega Drive Controller
    .{ .vendor = 0x0079, .product = 0x18d2, .layout = 22 }, // Mayflash Magic NS
    .{ .vendor = 0x0079, .product = 0x18d4, .layout = 23 }, // GPD Win
    .{ .vendor = 0x0079, .product = 0x954e, .layout = 24 }, // Hyperkin N64 Adapter
    .{ .vendor = 0x009f, .product = 0xbbad, .layout = 25 }, // MaxJoypad Virtual Controller
    .{ .vendor = 0x00ff, .product = 0x01cb, .layout = 26 }, // Sony PlayStation Portable
    .{ .vendor = 0x0111, .product = 0x1419, .layout = 27 }, // SteelSeries
    .{ .vendor = 0x0111, .product = 0x1431, .layout = 12 }, // SteelSeries Stratus Duo
    .{ .vendor = 0x0171, .product = 0x0419, .layout = 28 }, // Amazon Luna Controller
    .{ .vendor = 0x018b, .product = 0x0123, .layout = 29 }, // Joytech JS-112
    .{ .vendor = 0x0314, .product = 0x1809, .layout = 30 }, // SNES Controller
    .{ .vendor = 0x03eb, .product = 0x0000, .layout = 31 }, // NeGcon Adapter
    .{ .vendor = 0x03f0, .product = 0x048d, .layout = 32 }, // HyperX Clutch
    .{ .vendor = 0x0403, .product = 0x97c1, .layout = 33 }, // Retrode Adapter
    .{ .vendor = 0x040b, .product = 0x6530, .layout = 6 }, // USB Controller
    .{ .vendor = 0x040b, .product = 0x6533, .layout = 34 }, // Competition Pro
    .{ .vendor = 0x0411, .product = 0x00c6, .layout = 35 }, // FC801
    .{ .vendor = 0x0428, .product = 0x4001, .layout = 36 }, // Gamepad Pro USB
    .{ .vendor = 0x044f, .product = 0x0f07, .layout = 37 }, // Dual Power
    .{ .vendor = 0x044f, .product = 0xb10a, .layout = 38 }, // T16000M
    .{ .vendor = 0x044f, .product = 0xb300, .layout = 39 }, // Thrustmaster Firestorm Dual Powe
    .{ .vendor = 0x044f, .product = 0xb304, .layout = 40 }, // Thrustmaster Firestorm Dual Powe
    .{ .vendor = 0x044f, .product = 0xb312, .layout = 40 }, // Dual Power 3
    .{ .vendor = 0x044f, .product = 0xb315, .layout = 40 }, // Thrustmaster Dual Analog 4
    .{ .vendor = 0x044f, .product = 0xb320, .layout = 40 }, // Dual Trigger
    .{ .vendor = 0x044f, .product = 0xb323, .layout = 41 }, // Thrustmaster Dual Trigger 3-in-1
    .{ .vendor = 0x044f, .product = 0xb326, .layout = 23 }, // GP XID
    .{ .vendor = 0x044f, .product = 0xb328, .layout = 41 }, // Score A
    .{ .vendor = 0x044f, .product = 0xb687, .layout = 42 }, // TWCS Throttle
    .{ .vendor = 0x044f, .product = 0xd001, .layout = 40 }, // Rumble Force
    .{ .vendor = 0x044f, .product = 0xd003, .layout = 43 }, // run'n'drive
    .{ .vendor = 0x044f, .product = 0xd007, .layout = 10 }, // T Mini Wireless
    .{ .vendor = 0x044f, .product = 0xd008, .layout = 44 }, // Thrustmaster Run N Drive PlaySta
    .{ .vendor = 0x044f, .product = 0xd009, .layout = 7 }, // Thrustmaster Run N Drive PlaySta
    .{ .vendor = 0x044f, .product = 0xd00e, .layout = 45 }, // ThrustMaster eSwap PRO Controlle
    .{ .vendor = 0x0458, .product = 0x100a, .layout = 46 }, // Trust Sight Fighter
    .{ .vendor = 0x045e, .product = 0x0003, .layout = 47 }, // Microsoft SideWinder
    .{ .vendor = 0x045e, .product = 0x0007, .layout = 48 }, // Microsoft SideWinder
    .{ .vendor = 0x045e, .product = 0x000e, .layout = 49 }, // Microsoft SideWinder Freestyle P
    .{ .vendor = 0x045e, .product = 0x0027, .layout = 50 }, // Microsoft SideWinder Plug and Pl
    .{ .vendor = 0x045e, .product = 0x0028, .layout = 51 }, // Microsoft Dual Strike
    .{ .vendor = 0x045e, .product = 0x0202, .layout = 52 }, // Xbox Controller
    .{ .vendor = 0x045e, .product = 0x0285, .layout = 53 }, // Xbox Controller
    .{ .vendor = 0x045e, .product = 0x0287, .layout = 54 }, // Xbox Controller
    .{ .vendor = 0x045e, .product = 0x0289, .layout = 55 }, // Xbox Controller
    .{ .vendor = 0x045e, .product = 0x028e, .layout = 56 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x0291, .layout = 23 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x02a1, .layout = 56 }, // Xbox 360 Receiver
    .{ .vendor = 0x045e, .product = 0x02d1, .layout = 23 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02dd, .layout = 23 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02e0, .layout = 23 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02e3, .layout = 23 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02ea, .layout = 56 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02fd, .layout = 23 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02ff, .layout = 57 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x0719, .layout = 23 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x0b0a, .layout = 56 }, // Xbox Adaptive Controller
    .{ .vendor = 0x045e, .product = 0x0b0c, .layout = 23 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .layout = 57 }, // Xbox Series Controller
    .{ .vendor = 0x046d, .product = 0xc209, .layout = 58 }, // Logitech WingMan
    .{ .vendor = 0x046d, .product = 0xc20a, .layout = 59 }, // Logitech WingMan RumblePad
    .{ .vendor = 0x046d, .product = 0xc20b, .layout = 60 }, // Logitech WingMan Action Pad
    .{ .vendor = 0x046d, .product = 0xc211, .layout = 61 }, // Logitech Cordless Wingman
    .{ .vendor = 0x046d, .product = 0xc216, .layout = 7 }, // Logitech Dual Action
    .{ .vendor = 0x046d, .product = 0xc218, .layout = 7 }, // Logitech F510 Gamepad
    .{ .vendor = 0x046d, .product = 0xc219, .layout = 7 }, // Logitech F710 Gamepad
    .{ .vendor = 0x046d, .product = 0xc21a, .layout = 4 }, // Logitech Precision Gamepad
    .{ .vendor = 0x046d, .product = 0xc21d, .layout = 23 }, // Logitech F310
    .{ .vendor = 0x046d, .product = 0xc21e, .layout = 53 }, // Logitech F510
    .{ .vendor = 0x046d, .product = 0xc21f, .layout = 53 }, // Logitech F710
    .{ .vendor = 0x046d, .product = 0xc242, .layout = 53 }, // ChillStream
    .{ .vendor = 0x046d, .product = 0xca84, .layout = 52 }, // Precision
    .{ .vendor = 0x046d, .product = 0xca88, .layout = 52 }, // Thunderpad
    .{ .vendor = 0x046d, .product = 0xcad1, .layout = 7 }, // Logitech ChillStream
    .{ .vendor = 0x046d, .product = 0xcad2, .layout = 10 }, // Logitech Cordless Precision
    .{ .vendor = 0x047d, .product = 0x4003, .layout = 62 }, // Xterminator Digital Gamepad
    .{ .vendor = 0x047d, .product = 0x4005, .layout = 4 }, // Gravis Eliminator Pro
    .{ .vendor = 0x047d, .product = 0x4006, .layout = 63 }, // Eliminator AfterShock
    .{ .vendor = 0x047d, .product = 0x4008, .layout = 64 }, // Gravis Destroyer Tilt
    .{ .vendor = 0x04b4, .product = 0x010a, .layout = 65 }, // Sega Saturn Controller
    .{ .vendor = 0x04b4, .product = 0x2410, .layout = 66 }, // Flydigi Apex
    .{ .vendor = 0x04b4, .product = 0x2411, .layout = 67 }, // Flydigi Vader 2
    .{ .vendor = 0x04b4, .product = 0x2412, .layout = 68 }, // Flydigi Vader 2
    .{ .vendor = 0x04b4, .product = 0xc681, .layout = 6 }, // USB Controller
    .{ .vendor = 0x04d8, .product = 0xe686, .layout = 69 }, // Sega Multi Controller
    .{ .vendor = 0x04d9, .product = 0x0002, .layout = 70 }, // TwinShock PS2
    .{ .vendor = 0x04d9, .product = 0x0f16, .layout = 70 }, // Sony PlayStation Adapter
    .{ .vendor = 0x04e8, .product = 0xa000, .layout = 71 }, // Samsung EIGP20
    .{ .vendor = 0x04fc, .product = 0x5002, .layout = 48 }, // Easy Grip
    .{ .vendor = 0x0500, .product = 0x9b28, .layout = 72 }, // Saturn_Adapter_2.0
    .{ .vendor = 0x0502, .product = 0x1309, .layout = 73 }, // Anbernic RG P01
    .{ .vendor = 0x050d, .product = 0x0802, .layout = 74 }, // Belkin Nostromo N40
    .{ .vendor = 0x050d, .product = 0x0803, .layout = 75 }, // Nostromo N45
    .{ .vendor = 0x054c, .product = 0x0268, .layout = 76 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .name_crc = 0x5628, .layout = 77 }, // SplitFish Game Controller
    .{ .vendor = 0x054c, .product = 0x05c4, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x05c5, .layout = 78 }, // CronusMax Adapter
    .{ .vendor = 0x054c, .product = 0x09cc, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x0ba0, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x0cda, .layout = 79 }, // Sony PlayStation Classic Control
    .{ .vendor = 0x054c, .product = 0x0ce6, .layout = 45 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0df2, .layout = 45 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0e5f, .layout = 45 }, // PS5 Access Controller
    .{ .vendor = 0x054c, .product = 0x1337, .layout = 80 }, // Sony PlayStation Vita
    .{ .vendor = 0x056e, .product = 0x2003, .layout = 81 }, // JC-U3613M (DInput)
    .{ .vendor = 0x056e, .product = 0x2005, .layout = 82 }, // JC-P301U
    .{ .vendor = 0x056e, .product = 0x2007, .layout = 83 }, // JC-W01U
    .{ .vendor = 0x056e, .product = 0x200a, .layout = 84 }, // Elecom DUX60 MMO
    .{ .vendor = 0x056e, .product = 0x200e, .layout = 82 }, // Elecom U3912T
    .{ .vendor = 0x056e, .product = 0x200f, .layout = 82 }, // Elecom U4013S
    .{ .vendor = 0x056e, .product = 0x2010, .layout = 85 }, // Elecom U4113S
    .{ .vendor = 0x056e, .product = 0x2013, .layout = 10 }, // Elecom U4113
    .{ .vendor = 0x057e, .product = 0x0330, .layout = 86 }, // Wii U Pro
    .{ .vendor = 0x057e, .product = 0x2006, .layout = 87 }, // Nintendo Switch Joy-Con (L)
    .{ .vendor = 0x057e, .product = 0x2007, .layout = 88 }, // Nintendo Switch Joy-Con (R)
    .{ .vendor = 0x057e, .product = 0x2009, .layout = 89, .has_nintendo_letters = true },
    .{ .vendor = 0x057e, .product = 0x2017, .layout = 90 }, // NSO SNES Controller
    .{ .vendor = 0x057e, .product = 0x2019, .layout = 91 }, // NSO N64 Controller
    .{ .vendor = 0x057e, .product = 0x2069, .layout = 92 }, // Nintendo Switch 2 Pro Controller
    .{ .vendor = 0x057e, .product = 0x2073, .layout = 93 }, // NSO GameCube Controller
    .{ .vendor = 0x0583, .product = 0x2050, .layout = 94 }, // PSX
    .{ .vendor = 0x0583, .product = 0x2060, .layout = 95, .has_nintendo_letters = true }, // iBuffalo SNES Controller
    .{ .vendor = 0x0583, .product = 0x2061, .layout = 96 }, // Sanwa Smart Grip II
    .{ .vendor = 0x0583, .product = 0x3051, .layout = 97 }, // InterAct ActionPad
    .{ .vendor = 0x0583, .product = 0x3070, .layout = 98 }, // Rockfire Space Ranger
    .{ .vendor = 0x0583, .product = 0x5200, .layout = 99 }, // Rockfire CosmoVoyager
    .{ .vendor = 0x0583, .product = 0x6001, .layout = 100 }, // Arcade
    .{ .vendor = 0x0583, .product = 0x6009, .layout = 101 }, // Revenger
    .{ .vendor = 0x0583, .product = 0xa000, .layout = 102 }, // Rockfire MaxFire G08XU
    .{ .vendor = 0x0583, .product = 0xa009, .layout = 103 }, // Genius
    .{ .vendor = 0x0583, .product = 0xb031, .layout = 103 }, // Genius Maxfire Blaze 3
    .{ .vendor = 0x05a0, .product = 0x3232, .layout = 104, .has_nintendo_letters = true }, // 8BitDo Zero Gamepad
    .{ .vendor = 0x05ac, .product = 0x022c, .layout = 105 }, // IPEGA
    .{ .vendor = 0x05ac, .product = 0x022d, .layout = 66 }, // GameSir G4
    .{ .vendor = 0x05ac, .product = 0x033d, .layout = 12 }, // GameSir
    .{ .vendor = 0x05ac, .product = 0x044d, .layout = 12 }, // GameSir
    .{ .vendor = 0x05ac, .product = 0x055b, .layout = 22 }, // GameSir G3w
    .{ .vendor = 0x05ac, .product = 0x056b, .layout = 66 }, // GT2a
    .{ .vendor = 0x05ac, .product = 0x057a, .layout = 106 }, // Gamesir G5
    .{ .vendor = 0x05ac, .product = 0x061a, .layout = 107 }, // GameSir-T3 2.02
    .{ .vendor = 0x05b8, .product = 0x1002, .layout = 22 }, // Trust Gamepad
    .{ .vendor = 0x05b8, .product = 0x1004, .layout = 108 }, // Elecom Gamepad
    .{ .vendor = 0x05b8, .product = 0x1006, .layout = 108 }, // Elecom Gamepad
    .{ .vendor = 0x05e3, .product = 0x0596, .layout = 109 }, // PS to USB convert cable
    .{ .vendor = 0x05ef, .product = 0x0003, .layout = 85 }, // InterAct AxisPad
    .{ .vendor = 0x05fd, .product = 0x0239, .layout = 110 }, // InterAct Hammerhead
    .{ .vendor = 0x05fd, .product = 0x0253, .layout = 111 }, // InterAct ProPad
    .{ .vendor = 0x05fd, .product = 0x262a, .layout = 112 }, // InterAct Hammerhead FX
    .{ .vendor = 0x05fd, .product = 0x262f, .layout = 113 }, // InterAct Hammerhead FX
    .{ .vendor = 0x05fd, .product = 0x3000, .layout = 114 }, // Interact GoPad
    .{ .vendor = 0x05fd, .product = 0x3002, .layout = 115 }, // InterAct AxisPad
    .{ .vendor = 0x062a, .product = 0x0020, .layout = 116 }, // Xbox Controller
    .{ .vendor = 0x062a, .product = 0x2410, .layout = 117 }, // Matricom
    .{ .vendor = 0x0662, .product = 0x70d5, .layout = 118 }, // PowerA PS3 Controller
    .{ .vendor = 0x0663, .product = 0x0102, .layout = 119 }, // Sanwa Virtua Grip
    .{ .vendor = 0x06a3, .product = 0x0107, .layout = 120 }, // Saitek P220
    .{ .vendor = 0x06a3, .product = 0x0109, .layout = 121 }, // Saitek P880
    .{ .vendor = 0x06a3, .product = 0x040b, .layout = 122 }, // Saitek P990
    .{ .vendor = 0x06a3, .product = 0x040b, .version = 0x0100, .layout = 123 }, // Saitek P990 Dual Analog Pad
    .{ .vendor = 0x06a3, .product = 0x040c, .layout = 124 }, // Saitek P2900
    .{ .vendor = 0x06a3, .product = 0x0621, .layout = 125 }, // Saitek PS1000
    .{ .vendor = 0x06a3, .product = 0x5f0d, .layout = 126 }, // Saitek P2600
    .{ .vendor = 0x06a3, .product = 0xf518, .layout = 127 }, // Saitek P3200
    .{ .vendor = 0x06a3, .product = 0xf51a, .layout = 127 }, // Saitek Cyborg
    .{ .vendor = 0x06a3, .product = 0xf620, .layout = 125 }, // Saitek PS2700
    .{ .vendor = 0x06a3, .product = 0xf622, .layout = 128 }, // Cyborg V.3 Rumble Pad
    .{ .vendor = 0x06a3, .product = 0xf623, .layout = 125 }, // Saitek Cyborg V.1 Game pad
    .{ .vendor = 0x06a3, .product = 0xff0c, .layout = 129 }, // Saitek P2500 Force Rumble Pad
    .{ .vendor = 0x06a3, .product = 0xff0d, .layout = 130 }, // Saitek P2600
    .{ .vendor = 0x06d6, .product = 0x002a, .layout = 131 }, // Trust 850F
    .{ .vendor = 0x06f7, .product = 0x0001, .layout = 132 }, // N64 Adaptoid
    .{ .vendor = 0x06f8, .product = 0xa300, .layout = 133 }, // DA Leader
    .{ .vendor = 0x06f8, .product = 0xa301, .layout = 134 }, // Firestorm
    .{ .vendor = 0x0738, .product = 0x2217, .layout = 135 }, // Speedlink Competition Pro
    .{ .vendor = 0x0738, .product = 0x3180, .layout = 78 }, // Mad Catz FightStick Alpha PS3
    .{ .vendor = 0x0738, .product = 0x3187, .layout = 136 }, // Mad Catz PlayStation Fightstick
    .{ .vendor = 0x0738, .product = 0x3250, .layout = 10 }, // Mad Catz FightPad PRO (PS3)
    .{ .vendor = 0x0738, .product = 0x3282, .layout = 136 }, // Mad Catz PlayStation Brawlpad
    .{ .vendor = 0x0738, .product = 0x3285, .layout = 137 }, // Madcatz Arcade Fightstick TE S P
    .{ .vendor = 0x0738, .product = 0x3384, .layout = 10 }, // Mad Catz FightStick TE S+ (PS3)
    .{ .vendor = 0x0738, .product = 0x3480, .layout = 137 }, // Mad Catz TE2 PS3 Fightstick
    .{ .vendor = 0x0738, .product = 0x3481, .layout = 138 }, // Mad Catz FightStick TE2+ PS3
    .{ .vendor = 0x0738, .product = 0x4426, .layout = 139 }, // Xbox 360 Controller
    .{ .vendor = 0x0738, .product = 0x4516, .layout = 52 }, // Xbox Controller
    .{ .vendor = 0x0738, .product = 0x4520, .layout = 41 }, // Xbox 360 Controller
    .{ .vendor = 0x0738, .product = 0x4526, .layout = 140 }, // Xbox Controller
    .{ .vendor = 0x0738, .product = 0x4536, .layout = 52 }, // Xbox Controller
    .{ .vendor = 0x0738, .product = 0x4556, .layout = 23 }, // Lynx
    .{ .vendor = 0x0738, .product = 0x4586, .layout = 23 }, // Xbox Controller
    .{ .vendor = 0x0738, .product = 0x4716, .layout = 23 }, // Xbox 360 Controller
    .{ .vendor = 0x0738, .product = 0x4718, .layout = 141 }, // Mad Catz Street Fighter 4 Xbox 3
    .{ .vendor = 0x0738, .product = 0x4726, .layout = 140 }, // Xbox 360 Controller
    .{ .vendor = 0x0738, .product = 0x4728, .layout = 142 }, // Xbox 360 Fightpad
    .{ .vendor = 0x0738, .product = 0x4736, .layout = 143 }, // Xbox 360 Controller
    .{ .vendor = 0x0738, .product = 0x4738, .layout = 144 }, // Street Fighter Fightstick TE
    .{ .vendor = 0x0738, .product = 0x5262, .layout = 145 }, // Mad Catz Micro C.T.R.L.R
    .{ .vendor = 0x0738, .product = 0x5263, .layout = 41 }, // Mad Catz CTRLR
    .{ .vendor = 0x0738, .product = 0x5266, .layout = 145 }, // Mad Catz C.T.R.L.R
    .{ .vendor = 0x0738, .product = 0x8180, .layout = 146 }, // MADCATZ SFV Arcade FightStick Al
    .{ .vendor = 0x0738, .product = 0x8250, .layout = 45 }, // Mad Catz FightPad PRO (PS4)
    .{ .vendor = 0x0738, .product = 0x8263, .layout = 10 }, // MLG Gamepad PS3 Controller
    .{ .vendor = 0x0738, .product = 0x8384, .layout = 45 }, // Mad Catz FightStick TE S+ (PS4)
    .{ .vendor = 0x0738, .product = 0x8480, .layout = 147 }, // Mad Catz TE2 PS4 Fightstick
    .{ .vendor = 0x0738, .product = 0x8481, .layout = 148 }, // Mad Catz FightStick TE2+ PS4
    .{ .vendor = 0x0738, .product = 0x8818, .layout = 149 }, // MadCatz SFIV FightStick PS3
    .{ .vendor = 0x0738, .product = 0x8838, .layout = 137 }, // Madcatz Arcade Fightstick TE S+
    .{ .vendor = 0x0738, .product = 0xa856, .layout = 10 }, // PS3 RF pad
    .{ .vendor = 0x0738, .product = 0xb726, .layout = 23 }, // Xbox 360 Controller
    .{ .vendor = 0x0738, .product = 0xb738, .layout = 141 }, // Mad Catz Fightstick TE
    .{ .vendor = 0x0738, .product = 0xbeef, .layout = 150 }, // NEO SE
    .{ .vendor = 0x0738, .product = 0xcb02, .layout = 151 }, // Cyborg
    .{ .vendor = 0x073b, .product = 0xa104, .layout = 152 }, // SFX
    .{ .vendor = 0x0773, .product = 0x0104, .layout = 153 }, // Sanwa PlayOnline Mobile
    .{ .vendor = 0x0773, .product = 0x0106, .layout = 154 }, // Sega Saturn Controller
    .{ .vendor = 0x07b5, .product = 0x0213, .layout = 155 }, // Firestorm D3
    .{ .vendor = 0x07b5, .product = 0x0312, .layout = 156 }, // Techmobility X6-38V
    .{ .vendor = 0x07b5, .product = 0x0314, .layout = 157 }, // Impact Black
    .{ .vendor = 0x07b5, .product = 0x0315, .layout = 158 }, // USB Controller
    .{ .vendor = 0x07b5, .product = 0x9903, .layout = 159 }, // Firestorm 2
    .{ .vendor = 0x0810, .product = 0x0001, .layout = 70 }, // PS1 Controller
    .{ .vendor = 0x0810, .product = 0x0003, .layout = 160 }, // PS2 Controller
    .{ .vendor = 0x0810, .product = 0xe101, .layout = 161 }, // Havit HV G60
    .{ .vendor = 0x0810, .product = 0xe501, .layout = 162 }, // NEXT SNES Controller
    .{ .vendor = 0x081f, .product = 0xe401, .layout = 163 }, // Super Famicom Controller
    .{ .vendor = 0x0838, .product = 0x8918, .layout = 164 }, // AtGames Legends Gamer Pro
    .{ .vendor = 0x0925, .product = 0x0005, .layout = 165 }, // PS3 Controller
    .{ .vendor = 0x0925, .product = 0x03e8, .layout = 166 }, // Mayflash Wii Classic Controller
    .{ .vendor = 0x0925, .product = 0x1700, .layout = 167 }, // HRAP2 on PS/SS/N64 Joypad to USB
    .{ .vendor = 0x0925, .product = 0x1801, .layout = 109 }, // PS3 Controller
    .{ .vendor = 0x0925, .product = 0x1802, .layout = 109 }, // Elecom PlayStation Adapter
    .{ .vendor = 0x0925, .product = 0x2801, .layout = 168 }, // Mayflash Arcade Stick
    .{ .vendor = 0x0925, .product = 0x8800, .layout = 109 }, // PS2 Controller
    .{ .vendor = 0x0925, .product = 0x8866, .layout = 109 }, // MP-8866 Super Dual Box
    .{ .vendor = 0x0925, .product = 0x8868, .layout = 169 }, // PS2 Controller
    .{ .vendor = 0x0925, .product = 0x8888, .layout = 109 }, // PS2 Controller
    .{ .vendor = 0x0926, .product = 0x2526, .layout = 170 }, // Gamecube Controller
    .{ .vendor = 0x0926, .product = 0x8888, .layout = 171 }, // Cyber Gadget GameCube Controller
    .{ .vendor = 0x0955, .product = 0x7210, .layout = 172 }, // NVIDIA Shield
    .{ .vendor = 0x0955, .product = 0x7214, .layout = 173 }, // NVIDIA Controller
    .{ .vendor = 0x0955, .product = 0xb400, .layout = 56 }, // NVIDIA Virtual Gamepad
    .{ .vendor = 0x0a12, .product = 0x0001, .layout = 66 }, // PS3 Controller
    .{ .vendor = 0x0a5c, .product = 0x8502, .layout = 174 }, // iDroidCon
    .{ .vendor = 0x0ae4, .product = 0x0702, .layout = 175 }, // Taito Egret II Mini Controller
    .{ .vendor = 0x0ae4, .product = 0x0703, .layout = 176 }, // Taito Egret II Mini Control Pane
    .{ .vendor = 0x0b05, .product = 0x18e3, .layout = 177 }, // ROG Chakram
    .{ .vendor = 0x0b05, .product = 0x18e5, .layout = 177 }, // ROG Chakram
    .{ .vendor = 0x0b05, .product = 0x1958, .layout = 177 }, // ROG Chakram Core
    .{ .vendor = 0x0b05, .product = 0x1a18, .layout = 177 }, // ROG Chakram X
    .{ .vendor = 0x0b05, .product = 0x1a1a, .layout = 177 }, // ROG Chakram X
    .{ .vendor = 0x0b05, .product = 0x1a1c, .layout = 177 }, // ROG Chakram X
    .{ .vendor = 0x0b05, .product = 0x4500, .layout = 178 }, // Nexus
    .{ .vendor = 0x0b05, .product = 0x7905, .layout = 18 }, // ASUS ROG Kunai 3 Gamepad
    .{ .vendor = 0x0b05, .product = 0x7906, .layout = 18 }, // ASUS ROG Kunai 3 Gamepad
    .{ .vendor = 0x0b43, .product = 0x0003, .layout = 179 }, // EMS Production PS2 Adapter
    .{ .vendor = 0x0b43, .product = 0x0005, .layout = 180 }, // GameCube Controller
    .{ .vendor = 0x0b49, .product = 0x0644, .layout = 48 }, // ASCII Seamic Controller
    .{ .vendor = 0x0c12, .product = 0x0005, .layout = 181 }, // Zeroplus Adapter
    .{ .vendor = 0x0c12, .product = 0x0708, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x0713, .layout = 78 }, // PS3 Controller
    .{ .vendor = 0x0c12, .product = 0x0c31, .layout = 182 }, // Brook Super Converter
    .{ .vendor = 0x0c12, .product = 0x0e10, .layout = 78 }, // Armor 3
    .{ .vendor = 0x0c12, .product = 0x0e11, .layout = 78 }, // Pro5
    .{ .vendor = 0x0c12, .product = 0x0e13, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x0e15, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x0e16, .layout = 45 }, // Steel Play Metaltech PS4 Control
    .{ .vendor = 0x0c12, .product = 0x0e18, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x0e1e, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x0e20, .layout = 10 }, // Brook Mars PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x0e21, .layout = 10 }, // Brook Mars PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x0ef1, .layout = 183 }, // Brook PS2 Adapter
    .{ .vendor = 0x0c12, .product = 0x0ef6, .layout = 184 }, // P4 Wired Gamepad
    .{ .vendor = 0x0c12, .product = 0x0ef7, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x0ef9, .layout = 78 }, // PS3 Controller
    .{ .vendor = 0x0c12, .product = 0x1cf2, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x1cf3, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x1cf4, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x1cf5, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x1cf6, .layout = 45 }, // Elite
    .{ .vendor = 0x0c12, .product = 0x1e10, .layout = 45 }, // ZEROPLUS P4 Wired Gamepad
    .{ .vendor = 0x0c12, .product = 0x1e11, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x1e12, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x1e18, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x1e19, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x1e1c, .layout = 45 }, // SnakeByte 4S PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x57a8, .layout = 78 }, // Gator Claw
    .{ .vendor = 0x0c12, .product = 0x57a9, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x57aa, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x57ab, .layout = 78 }, // Warrior Joypad JS083
    .{ .vendor = 0x0c12, .product = 0x8802, .layout = 185 }, // Nyko Airflo Xbox Controller
    .{ .vendor = 0x0c12, .product = 0x880a, .layout = 186 }, // Xbox Controller
    .{ .vendor = 0x0c12, .product = 0x8810, .layout = 187 }, // Xbox Controller
    .{ .vendor = 0x0c12, .product = 0xf11c, .layout = 78 }, // PS3 Controller
    .{ .vendor = 0x0c45, .product = 0x4320, .layout = 103 }, // XEOX Gamepad SL-6556-BK
    .{ .vendor = 0x0ca3, .product = 0x0024, .layout = 188 }, // Sega Mega Drive Mini 6B Controll
    .{ .vendor = 0x0ca3, .product = 0x0025, .layout = 189 }, // Sega Genesis Mini 3B Controller
    .{ .vendor = 0x0ca3, .product = 0x0027, .layout = 190 }, // Astro City Mini
    .{ .vendor = 0x0ca3, .product = 0x0028, .layout = 191 }, // Astro City Mini
    .{ .vendor = 0x0d28, .product = 0x0202, .layout = 192 }, // Miller Lite Cantroller
    .{ .vendor = 0x0d9d, .product = 0x3011, .layout = 193 }, // Sanwa PlayStation Adapter
    .{ .vendor = 0x0d9d, .product = 0x3013, .layout = 193 }, // PS2 Controller
    .{ .vendor = 0x0e12, .product = 0x0c12, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0e16, .product = 0x0c12, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x0e19, .product = 0x1001, .layout = 194 }, // Aquaplus Piece
    .{ .vendor = 0x0e4c, .product = 0x3510, .layout = 185 }, // Gamester
    .{ .vendor = 0x0e6a, .product = 0x4011, .layout = 195 }, // Atari CX Controller
    .{ .vendor = 0x0e6f, .product = 0x0003, .layout = 196 }, // XGear
    .{ .vendor = 0x0e6f, .product = 0x0109, .layout = 11 }, // PDP Versus Fighting Pad
    .{ .vendor = 0x0e6f, .product = 0x0111, .layout = 10 }, // Afterglow PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x0113, .layout = 23 }, // Afterglow Xbox Controller
    .{ .vendor = 0x0e6f, .product = 0x0114, .layout = 10 }, // Afterglow PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x0119, .layout = 10 }, // Afterglow PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x011a, .layout = 10 }, // Afterglow PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x011e, .layout = 10 }, // Rock Candy PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x011f, .layout = 150 }, // Rock Candy
    .{ .vendor = 0x0e6f, .product = 0x0124, .layout = 11 }, // INJUSTICE FightStick PS3 Control
    .{ .vendor = 0x0e6f, .product = 0x0128, .layout = 10 }, // Rock Candy PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x012f, .layout = 10 }, // Rock Candy PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x0130, .layout = 10 }, // EA SPORTS PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x0132, .layout = 10 }, // Battlefield 4 PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x0139, .layout = 23 }, // Afterglow Xbox Controller
    .{ .vendor = 0x0e6f, .product = 0x0146, .layout = 23 }, // Rock Candy
    .{ .vendor = 0x0e6f, .product = 0x0164, .layout = 197 }, // BF One
    .{ .vendor = 0x0e6f, .product = 0x0180, .layout = 10 }, // Faceoff Pro Nintendo Switch Cont
    .{ .vendor = 0x0e6f, .product = 0x0181, .layout = 10 }, // Faceoff Deluxe Pro Nintendo Swit
    .{ .vendor = 0x0e6f, .product = 0x0184, .layout = 10 }, // Faceoff Deluxe Nintendo Switch C
    .{ .vendor = 0x0e6f, .product = 0x0185, .layout = 198 }, // PDP Fightpad Pro GameCube Contro
    .{ .vendor = 0x0e6f, .product = 0x0187, .layout = 10 }, // Rock Candy Nintendo Switch Contr
    .{ .vendor = 0x0e6f, .product = 0x0188, .layout = 10 }, // Afterglow Deluxe Nintendo Switch
    .{ .vendor = 0x0e6f, .product = 0x0189, .layout = 10 }, // PDP Realmz Nintendo Switch Contr
    .{ .vendor = 0x0e6f, .product = 0x0203, .layout = 11 }, // Victrix Pro Fight Stick for PS4
    .{ .vendor = 0x0e6f, .product = 0x0207, .layout = 199 }, // Victrix Pro Fight Stick for PS4
    .{ .vendor = 0x0e6f, .product = 0x0213, .layout = 23 }, // Afterglow Xbox Controller
    .{ .vendor = 0x0e6f, .product = 0x0214, .layout = 10 }, // Afterglow PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x02a8, .layout = 23 }, // Xbox One Controller
    .{ .vendor = 0x0e6f, .product = 0x02c8, .layout = 200 }, // Xbox One Controller
    .{ .vendor = 0x0e6f, .product = 0x0301, .layout = 23 }, // Logic3
    .{ .vendor = 0x0e6f, .product = 0x0401, .layout = 23 }, // Logic3
    .{ .vendor = 0x0e6f, .product = 0x0413, .layout = 23 }, // Afterglow Xbox Controller
    .{ .vendor = 0x0e6f, .product = 0x1113, .layout = 201 }, // Saffun Controller
    .{ .vendor = 0x0e6f, .product = 0x1314, .layout = 10 }, // Afterglow Xbox Controller
    .{ .vendor = 0x0e6f, .product = 0x6302, .layout = 10 }, // Afterglow PS3 Controller
    .{ .vendor = 0x0e8f, .product = 0x0003, .layout = 70 }, // Piranha xtreme
    .{ .vendor = 0x0e8f, .product = 0x0008, .layout = 5 }, // SpeedLink Strike FX
    .{ .vendor = 0x0e8f, .product = 0x0012, .layout = 202 }, // Acme GA-02
    .{ .vendor = 0x0e8f, .product = 0x0013, .layout = 203 }, // Logic3
    .{ .vendor = 0x0e8f, .product = 0x0041, .layout = 204 }, // PlaySega
    .{ .vendor = 0x0e8f, .product = 0x1006, .layout = 205 }, // GreenAsia
    .{ .vendor = 0x0e8f, .product = 0x1009, .layout = 206 }, // Sony DualShock 2
    .{ .vendor = 0x0e8f, .product = 0x1114, .layout = 7 }, // Gamo2 Divaller
    .{ .vendor = 0x0e8f, .product = 0x3010, .layout = 207 }, // Mayflash USB Adapter for origina
    .{ .vendor = 0x0e8f, .product = 0x3013, .layout = 208 }, // HuiJia SNES Controller
    .{ .vendor = 0x0e8f, .product = 0x3075, .layout = 209 }, // PS1 Controller
    .{ .vendor = 0x0e8f, .product = 0x310d, .layout = 10 }, // GAMEPAD 3 TURBO
    .{ .vendor = 0x0e8f, .product = 0x310f, .layout = 210 }, // EXEQ
    .{ .vendor = 0x0e8f, .product = 0x3114, .layout = 10 }, // PS3 Controller
    .{ .vendor = 0x0f00, .product = 0x0001, .layout = 211 }, // NES Controller
    .{ .vendor = 0x0f0d, .product = 0x0009, .layout = 10 }, // Hori Pad 3 Turbo
    .{ .vendor = 0x0f0d, .product = 0x000a, .layout = 212 }, // Hori DOA
    .{ .vendor = 0x0f0d, .product = 0x000c, .layout = 140 }, // HEXT
    .{ .vendor = 0x0f0d, .product = 0x000d, .layout = 185 }, // Hori Fightstick EX2
    .{ .vendor = 0x0f0d, .product = 0x0010, .layout = 41 }, // Hori Fightstick
    .{ .vendor = 0x0f0d, .product = 0x0011, .layout = 213 }, // REAL ARCADE PRO.3
    .{ .vendor = 0x0f0d, .product = 0x0013, .layout = 41 }, // Horipad 3W
    .{ .vendor = 0x0f0d, .product = 0x001b, .layout = 212 }, // Hori Real Arcade Pro VX
    .{ .vendor = 0x0f0d, .product = 0x0021, .layout = 41 }, // Hori Fightstick V3
    .{ .vendor = 0x0f0d, .product = 0x0022, .layout = 137 }, // REAL ARCADE Pro.V3
    .{ .vendor = 0x0f0d, .product = 0x0025, .layout = 11 }, // Hori Fighting Commander 3
    .{ .vendor = 0x0f0d, .product = 0x0026, .layout = 41 }, // Hori Real Arcade Pro 3P
    .{ .vendor = 0x0f0d, .product = 0x0027, .layout = 11 }, // FIGHTING STICK V3
    .{ .vendor = 0x0f0d, .product = 0x002d, .layout = 137 }, // Hori Fighting Commander 3 Pro
    .{ .vendor = 0x0f0d, .product = 0x0032, .layout = 41 }, // Hori Fightstick 3W
    .{ .vendor = 0x0f0d, .product = 0x003d, .layout = 214 }, // Hori Real Arcade Pro N3
    .{ .vendor = 0x0f0d, .product = 0x0040, .layout = 215 }, // Hori Fighting Stick Mini 3
    .{ .vendor = 0x0f0d, .product = 0x0042, .layout = 41 }, // Horipad A
    .{ .vendor = 0x0f0d, .product = 0x0049, .layout = 10 }, // Hatsune Miku Sho Controller
    .{ .vendor = 0x0f0d, .product = 0x004b, .layout = 41 }, // Hori Real Arcade Pro 3W
    .{ .vendor = 0x0f0d, .product = 0x004d, .layout = 10 }, // Hori Pad A
    .{ .vendor = 0x0f0d, .product = 0x0051, .layout = 41 }, // Hori Fighting Commander PS3
    .{ .vendor = 0x0f0d, .product = 0x0054, .layout = 10 }, // Hori Pad 3
    .{ .vendor = 0x0f0d, .product = 0x0055, .layout = 45 }, // Horipad 4 FPS
    .{ .vendor = 0x0f0d, .product = 0x005b, .layout = 216 }, // Real Arcade Pro.V4
    .{ .vendor = 0x0f0d, .product = 0x005c, .layout = 10 }, // Real Arcade Pro.V4
    .{ .vendor = 0x0f0d, .product = 0x005e, .layout = 147 }, // Hori Fighting Commander 4 (PS4)
    .{ .vendor = 0x0f0d, .product = 0x005f, .layout = 137 }, // Hori Fighting Commander 4 (PS3)
    .{ .vendor = 0x0f0d, .product = 0x0064, .layout = 41 }, // Horipad 3TP
    .{ .vendor = 0x0f0d, .product = 0x0066, .layout = 45 }, // HORIPAD 4 (PS4)
    .{ .vendor = 0x0f0d, .product = 0x0067, .layout = 200 }, // Horipad One
    .{ .vendor = 0x0f0d, .product = 0x006a, .layout = 45 }, // Real Arcade Pro.4
    .{ .vendor = 0x0f0d, .product = 0x006b, .layout = 10 }, // Real Arcade Pro.4
    .{ .vendor = 0x0f0d, .product = 0x006e, .layout = 10 }, // HORIPAD 4 (PS3)
    .{ .vendor = 0x0f0d, .product = 0x006f, .layout = 217 }, // Hori Real Arcade Pro 4 VLX
    .{ .vendor = 0x0f0d, .product = 0x0070, .layout = 213 }, // REAL ARCADE PRO.4 VLX
    .{ .vendor = 0x0f0d, .product = 0x007b, .layout = 41 }, // TAC GEAR
    .{ .vendor = 0x0f0d, .product = 0x0084, .layout = 216 }, // HORI Fighting Commander
    .{ .vendor = 0x0f0d, .product = 0x0085, .layout = 10 }, // HORI Fighting Commander
    .{ .vendor = 0x0f0d, .product = 0x0086, .layout = 23 }, // Hori Fighting Commander Xbox 360
    .{ .vendor = 0x0f0d, .product = 0x0087, .layout = 11 }, // HORI Fighting Stick mini 4 (PS4)
    .{ .vendor = 0x0f0d, .product = 0x0088, .layout = 218 }, // HORI Fighting Stick mini 4 (PS3)
    .{ .vendor = 0x0f0d, .product = 0x008a, .layout = 45 }, // Real Arcade Pro.4
    .{ .vendor = 0x0f0d, .product = 0x008b, .layout = 10 }, // Real Arcade Pro.4
    .{ .vendor = 0x0f0d, .product = 0x008c, .layout = 23 }, // Hori Real Arcade Pro P4
    .{ .vendor = 0x0f0d, .product = 0x0092, .layout = 219 }, // Hori Pokken Tournament DX Pro Pa
    .{ .vendor = 0x0f0d, .product = 0x009c, .layout = 45 }, // Hori TAC Pro
    .{ .vendor = 0x0f0d, .product = 0x00a0, .layout = 220 }, // Hori Grip TAC4
    .{ .vendor = 0x0f0d, .product = 0x00a5, .layout = 216 }, // Hori Miku Project Diva X HD PS4
    .{ .vendor = 0x0f0d, .product = 0x00a6, .layout = 10 }, // Hori Miku Project Diva X HD PS4
    .{ .vendor = 0x0f0d, .product = 0x00aa, .layout = 41 }, // Hori Real Arcade Pro S
    .{ .vendor = 0x0f0d, .product = 0x00ad, .layout = 221 }, // RX Gamepad
    .{ .vendor = 0x0f0d, .product = 0x00ae, .layout = 53 }, // Hori Real Arcade Pro N4
    .{ .vendor = 0x0f0d, .product = 0x00af, .layout = 222 }, // Hori Real Arcade Pro VHS
    .{ .vendor = 0x0f0d, .product = 0x00ba, .layout = 53 }, // Hori Fighting Commander Xbox 360
    .{ .vendor = 0x0f0d, .product = 0x00c0, .layout = 23 }, // Hori Fightstick 4
    .{ .vendor = 0x0f0d, .product = 0x00c1, .layout = 10 }, // Horipad
    .{ .vendor = 0x0f0d, .product = 0x00c9, .layout = 7 }, // Hori Taiko Controller
    .{ .vendor = 0x0f0d, .product = 0x00d8, .layout = 223 }, // Hori Real Arcade Pro S
    .{ .vendor = 0x0f0d, .product = 0x00dc, .layout = 23 }, // Horipad Switch
    .{ .vendor = 0x0f0d, .product = 0x00ee, .layout = 216 }, // HORIPAD mini4
    .{ .vendor = 0x0f0d, .product = 0x00f6, .layout = 103 }, // Horipad Nintendo Switch Controll
    .{ .vendor = 0x0f0d, .product = 0x0101, .layout = 7 }, // Hori Mini Hatsune Miku FT
    .{ .vendor = 0x0f0d, .product = 0x0104, .layout = 53 }, // Onyx
    .{ .vendor = 0x0f0d, .product = 0x0123, .layout = 66 }, // Hori PS4 Controller Light
    .{ .vendor = 0x0f0d, .product = 0x0137, .layout = 224 }, // Hori Fightstick Mini
    .{ .vendor = 0x0f0d, .product = 0x0138, .layout = 225 }, // Hori PC Engine Mini Controller
    .{ .vendor = 0x0f0d, .product = 0x0162, .layout = 226 }, // Hori Fighting Commander Octa
    .{ .vendor = 0x0f0d, .product = 0x0164, .layout = 227 }, // Hori Fighting Commander Octa
    .{ .vendor = 0x0f0d, .product = 0x0196, .layout = 18 }, // Horipad Steam
    .{ .vendor = 0x0f0d, .product = 0x0202, .layout = 228 }, // Horipad O Nintendo Switch 2 Cont
    .{ .vendor = 0x0f0d, .product = 0x1011, .layout = 229 }, // GameStick Controller
    .{ .vendor = 0x0f30, .product = 0x0107, .layout = 230 }, // USB 4-Axis 12-Button Gamepad
    .{ .vendor = 0x0f30, .product = 0x010a, .layout = 231 }, // 3 In 1 Conversion Box
    .{ .vendor = 0x0f30, .product = 0x010b, .layout = 230 }, // GGE909 Recoil Pad
    .{ .vendor = 0x0f30, .product = 0x0110, .layout = 156 }, // Saitek P480 Rumble Pad
    .{ .vendor = 0x0f30, .product = 0x0111, .layout = 232 }, // Saitek Rumble Pad
    .{ .vendor = 0x0f30, .product = 0x0112, .layout = 156 }, // Saitek Dual Analog Pad
    .{ .vendor = 0x0f30, .product = 0x0202, .layout = 233 }, // Bigben
    .{ .vendor = 0x0f30, .product = 0x1012, .layout = 234 }, // QanBa Joystick Plus
    .{ .vendor = 0x0f30, .product = 0x1100, .layout = 235 }, // QanBa Arcade JoyStick 1008
    .{ .vendor = 0x0f30, .product = 0x1101, .layout = 78 }, // Qanba 2
    .{ .vendor = 0x0f30, .product = 0x1102, .layout = 236 }, // Qanba 2P
    .{ .vendor = 0x0f30, .product = 0x1112, .layout = 41 }, // Qanba Joystick
    .{ .vendor = 0x0f30, .product = 0x1116, .layout = 237 }, // QanBa Arcade JoyStick 4018
    .{ .vendor = 0x1001, .product = 0x0002, .layout = 18 }, // ThundeRobot G30
    .{ .vendor = 0x1002, .product = 0x9000, .layout = 238 }, // FC30 Pro
    .{ .vendor = 0x1008, .product = 0x01e5, .layout = 239 }, // Anbernic Game Pad
    .{ .vendor = 0x1038, .product = 0x1412, .layout = 240 }, // SteelSeries Free
    .{ .vendor = 0x1038, .product = 0x1418, .layout = 241 }, // SteelSeries Stratus XL
    .{ .vendor = 0x1038, .product = 0x1430, .layout = 57 }, // SteelSeries Stratus Duo
    .{ .vendor = 0x1038, .product = 0x1431, .layout = 57 }, // SteelSeries Stratus Duo
    .{ .vendor = 0x1038, .product = 0x1441, .layout = 107 }, // SteelSeries Nimbus Cloud
    .{ .vendor = 0x1080, .product = 0x0009, .layout = 242 }, // 8BitDo F30 Arcade Stick
    .{ .vendor = 0x10c4, .product = 0x82c0, .layout = 41 }, // KADE
    .{ .vendor = 0x11c0, .product = 0x4001, .layout = 45 }, // GameStop PS4 Fun Controller
    .{ .vendor = 0x11c0, .product = 0x5041, .layout = 40 }, // Sanwa Micro Grip Pro
    .{ .vendor = 0x11c0, .product = 0x5043, .layout = 243 }, // Sanwa Micro Grip P3
    .{ .vendor = 0x11c0, .product = 0x5044, .layout = 244 }, // Sanwa Online Grip
    .{ .vendor = 0x11c0, .product = 0x5100, .layout = 66 }, // Satechi Controller
    .{ .vendor = 0x11c0, .product = 0x5202, .layout = 48 }, // Sanwa Easy Grip
    .{ .vendor = 0x11c0, .product = 0x5213, .layout = 245 }, // Battalife Joystick
    .{ .vendor = 0x11c0, .product = 0x5500, .layout = 5 }, // Tronsmart
    .{ .vendor = 0x11c0, .product = 0x5503, .layout = 7 }, // Acrux
    .{ .vendor = 0x11c0, .product = 0x5505, .layout = 5 }, // Betop Controller
    .{ .vendor = 0x11c0, .product = 0x5506, .layout = 5 }, // Betop Controller
    .{ .vendor = 0x11c0, .product = 0x9105, .layout = 5 }, // Speedlink Torid
    .{ .vendor = 0x11c2, .product = 0x9107, .layout = 5 }, // Nacon GC101 1.03
    .{ .vendor = 0x11c6, .product = 0x0010, .layout = 246 }, // Tencent Xianyou Gamepad
    .{ .vendor = 0x11c9, .product = 0x55f0, .layout = 103 }, // Nacon GC100XF
    .{ .vendor = 0x11ec, .product = 0xa7e1, .layout = 103 }, // Nintendo Switch
    .{ .vendor = 0x11ff, .product = 0x3331, .layout = 247 }, // SVEN X-PAD
    .{ .vendor = 0x11ff, .product = 0x3340, .layout = 248 }, // JPD FFB
    .{ .vendor = 0x11ff, .product = 0x3341, .layout = 160 }, // USB Gamepad
    .{ .vendor = 0x11ff, .product = 0x3347, .layout = 249 }, // Ramox FPS Controller
    .{ .vendor = 0x1209, .product = 0x2f07, .layout = 250 }, // OrangeFox86 DreamPicoPort
    .{ .vendor = 0x1209, .product = 0x8844, .layout = 251 }, // MUSIA PlayStation 2 Input Displa
    .{ .vendor = 0x1234, .product = 0x0004, .layout = 252 }, // RetroUSB N64 RetroPort
    .{ .vendor = 0x1234, .product = 0x0013, .layout = 253 }, // Super Racer
    .{ .vendor = 0x1234, .product = 0xbead, .layout = 254 }, // vJoy Device
    .{ .vendor = 0x1235, .product = 0xab11, .layout = 41 }, // 8BitDo F30 Arcade Joystick
    .{ .vendor = 0x1235, .product = 0xab12, .layout = 255, .has_nintendo_letters = true }, // 8BitDo NES30 Gamepad
    .{ .vendor = 0x1235, .product = 0xab20, .layout = 255, .has_nintendo_letters = true }, // 8BitDo SNES30 Gamepad
    .{ .vendor = 0x1241, .product = 0x5004, .layout = 256 }, // Twin Shock
    .{ .vendor = 0x1241, .product = 0x5044, .layout = 82 }, // Elecom U1012
    .{ .vendor = 0x1241, .product = 0x5045, .layout = 257 }, // Sanwa Micro Grip Pro
    .{ .vendor = 0x124b, .product = 0x4d01, .layout = 258 }, // NYKO AIRFLO EX
    .{ .vendor = 0x1292, .product = 0x4643, .layout = 153 }, // NES Controller
    .{ .vendor = 0x1292, .product = 0x464b, .layout = 259 }, // NES Adapter
    .{ .vendor = 0x1292, .product = 0x4745, .layout = 260 }, // Retro Bit Sega Genesis Adapter
    .{ .vendor = 0x1292, .product = 0x4e47, .layout = 261 }, // NeoGeo X Arcade Stick
    .{ .vendor = 0x1292, .product = 0x5346, .layout = 33 }, // SNES Controller
    .{ .vendor = 0x12ab, .product = 0x0301, .layout = 150 }, // Afterglow Xbox Controller
    .{ .vendor = 0x12bd, .product = 0xc001, .layout = 262 }, // Nebular
    .{ .vendor = 0x12bd, .product = 0xc003, .layout = 7 }, // Joypad Alpha Shock
    .{ .vendor = 0x12bd, .product = 0xd012, .layout = 35 }, // USB Controller
    .{ .vendor = 0x12bd, .product = 0xd013, .layout = 263 }, // Retrolink Sega Saturn Classic Co
    .{ .vendor = 0x12bd, .product = 0xd015, .layout = 264 }, // Nintendo Retrolink USB Super SNE
    .{ .vendor = 0x12bd, .product = 0xd110, .layout = 135 }, // Sanwa 4Button
    .{ .vendor = 0x12bd, .product = 0xe001, .layout = 70 }, // Leadership
    .{ .vendor = 0x12bd, .product = 0xe002, .layout = 206 }, // Dual USB Vibration Joystick
    .{ .vendor = 0x1345, .product = 0x1000, .layout = 103 }, // Genius Maxfire Grandias 12
    .{ .vendor = 0x1345, .product = 0x3008, .layout = 103 }, // Defender Game Racer X7
    .{ .vendor = 0x145f, .product = 0x012a, .layout = 131 }, // Trust Predator GM1200
    .{ .vendor = 0x145f, .product = 0x01c5, .layout = 22 }, // Trust Gamepad
    .{ .vendor = 0x146b, .product = 0x0301, .layout = 265 }, // Bigben PS3 Controller
    .{ .vendor = 0x146b, .product = 0x0302, .layout = 89 }, // USB Gamepad
    .{ .vendor = 0x146b, .product = 0x0303, .layout = 89 }, // PS2 Controller
    .{ .vendor = 0x146b, .product = 0x0611, .layout = 216 }, // Nacon Revolution 3 PS4 Controlle
    .{ .vendor = 0x146b, .product = 0x0902, .layout = 7 }, // Bigben
    .{ .vendor = 0x146b, .product = 0x0c01, .layout = 89 }, // NACON GC-400ES
    .{ .vendor = 0x146b, .product = 0x0d01, .layout = 45 }, // Revolution Pro Controller
    .{ .vendor = 0x146b, .product = 0x0d02, .layout = 45 }, // Revolution Pro Controller 2
    .{ .vendor = 0x146b, .product = 0x0d08, .layout = 7 }, // Nacon Revolution Unlimited Pro C
    .{ .vendor = 0x146b, .product = 0x0d10, .layout = 10 }, // Nacon Revolution Infinity PS4 Co
    .{ .vendor = 0x146b, .product = 0x0d13, .layout = 45 }, // Revolution Pro Controller 3
    .{ .vendor = 0x146b, .product = 0x5500, .layout = 89 }, // Bigben PS3 Controller
    .{ .vendor = 0x146b, .product = 0xa101, .layout = 266 }, // Orange Controller
    .{ .vendor = 0x14d8, .product = 0x6208, .layout = 215 }, // HitBox Edition Cthulhu+
    .{ .vendor = 0x14d8, .product = 0xa001, .layout = 7 }, // TE Kitty
    .{ .vendor = 0x14d8, .product = 0xcd07, .layout = 41 }, // Cthulhu
    .{ .vendor = 0x14d8, .product = 0xface, .layout = 41 }, // Cthulhu
    .{ .vendor = 0x14fe, .product = 0x232a, .layout = 267 }, // Sony PlayStation Adapter
    .{ .vendor = 0x1532, .product = 0x02a6, .layout = 268 }, // Razer Huntsman V3 Pro
    .{ .vendor = 0x1532, .product = 0x0300, .layout = 269 }, // Razer Hydra
    .{ .vendor = 0x1532, .product = 0x0401, .layout = 45 }, // Razer Panthera (PS4)
    .{ .vendor = 0x1532, .product = 0x0402, .layout = 10 }, // Razer Panthera (PS3)
    .{ .vendor = 0x1532, .product = 0x0705, .layout = 12 }, // Razer Raiju Mobile
    .{ .vendor = 0x1532, .product = 0x0707, .layout = 12 }, // Razer Raiju Mobile
    .{ .vendor = 0x1532, .product = 0x0900, .layout = 270 }, // Razer Serval
    .{ .vendor = 0x1532, .product = 0x0a03, .layout = 23 }, // Wildcat
    .{ .vendor = 0x1532, .product = 0x0a14, .layout = 23 }, // Wolverine
    .{ .vendor = 0x1532, .product = 0x1000, .layout = 78 }, // Razer Raiju
    .{ .vendor = 0x1532, .product = 0x1004, .layout = 78 }, // Razer Raiju UE
    .{ .vendor = 0x1532, .product = 0x1007, .layout = 78 }, // Razer Raiju TE
    .{ .vendor = 0x1532, .product = 0x1009, .layout = 78 }, // Razer Raiju UE
    .{ .vendor = 0x1532, .product = 0x100a, .layout = 7 }, // Razer Raiju TE
    .{ .vendor = 0x1532, .product = 0x1100, .layout = 45 }, // Razer Raion Fightpad for PS4
    .{ .vendor = 0x15e4, .product = 0x3f10, .layout = 140 }, // Batarang
    .{ .vendor = 0x162e, .product = 0xbeef, .layout = 271 }, // Xbox 360 Controller
    .{ .vendor = 0x1689, .product = 0xfd00, .layout = 23 }, // Onza TE
    .{ .vendor = 0x1689, .product = 0xfd01, .layout = 272 }, // Onza CE
    .{ .vendor = 0x1689, .product = 0xfe00, .layout = 23 }, // Sabertooth
    .{ .vendor = 0x16c0, .product = 0x05e1, .layout = 14 }, // XinMo Dual Arcade
    .{ .vendor = 0x16c0, .product = 0x05e1, .name_crc = 0x2246, .layout = 273 }, // Xin-Mo Dual Arcade
    .{ .vendor = 0x16c0, .product = 0x0a99, .layout = 274 }, // Mega Drive Controller
    .{ .vendor = 0x16d0, .product = 0x0a60, .layout = 275 }, // 4Play Adapter
    .{ .vendor = 0x16d0, .product = 0x0d04, .layout = 275 }, // 4Play Adapter
    .{ .vendor = 0x16d0, .product = 0x0d05, .layout = 275 }, // 4Play Adapter
    .{ .vendor = 0x16d0, .product = 0x0d06, .layout = 275 }, // 4Play Adapter
    .{ .vendor = 0x16d0, .product = 0x0d07, .layout = 275 }, // 4Play Adapter
    .{ .vendor = 0x1781, .product = 0x0a96, .layout = 276 }, // SNES Controller
    .{ .vendor = 0x1781, .product = 0x0a9d, .layout = 277 }, // SNES Controller
    .{ .vendor = 0x187c, .product = 0x0600, .layout = 278 }, // Alienware Dual Compatible PlaySt
    .{ .vendor = 0x18d1, .product = 0x2c40, .layout = 279 }, // ADT1
    .{ .vendor = 0x18d1, .product = 0x9400, .layout = 280 }, // Google Stadia Controller
    .{ .vendor = 0x1915, .product = 0x0040, .layout = 281 }, // Flydigi Vader 2
    .{ .vendor = 0x1915, .product = 0x7856, .layout = 12 }, // Uniplay U6
    .{ .vendor = 0x1949, .product = 0x0402, .layout = 12 }, // Ipega PG-9023
    .{ .vendor = 0x1949, .product = 0x0402, .name_crc = 0x1aa4, .layout = 12 }, // GameSir T4 Pro
    .{ .vendor = 0x1949, .product = 0x0403, .layout = 282 }, // Ipega PG9087
    .{ .vendor = 0x1949, .product = 0x0409, .layout = 12 }, // Mobapad Chitu HD
    .{ .vendor = 0x1949, .product = 0x0419, .layout = 283 }, // Amazon Luna Controller
    .{ .vendor = 0x19fa, .product = 0x0607, .layout = 5 }, // Team 5
    .{ .vendor = 0x19fa, .product = 0x8d91, .layout = 231 }, // 3 In 1 Conversion Box
    .{ .vendor = 0x19fa, .product = 0xfff0, .layout = 5 }, // Acteck AGJ-3200
    .{ .vendor = 0x1a15, .product = 0x2262, .layout = 284 }, // Dual Plus PlayStation Adapter
    .{ .vendor = 0x1a34, .product = 0x0203, .layout = 10 }, // Hama Scorpad
    .{ .vendor = 0x1a34, .product = 0x0401, .layout = 285 }, // QanBa Joystick Q4RAF
    .{ .vendor = 0x1a34, .product = 0x0801, .layout = 286 }, // EXEQ RF USB Gamepad 8206
    .{ .vendor = 0x1a34, .product = 0x0802, .layout = 287 }, // SL-6555-SBK
    .{ .vendor = 0x1a34, .product = 0x0806, .layout = 89 }, // Xeox
    .{ .vendor = 0x1a34, .product = 0x0809, .layout = 103 }, // SL-6566
    .{ .vendor = 0x1a34, .product = 0x0823, .layout = 89 }, // USB Gamepad
    .{ .vendor = 0x1a34, .product = 0x0836, .layout = 10 }, // Afterglow PS3 Controller
    .{ .vendor = 0x1a34, .product = 0xf705, .layout = 288 }, // GameCube Controller
    .{ .vendor = 0x1a5c, .product = 0x3033, .layout = 289 }, // Genius MaxFire Grandias 12V
    .{ .vendor = 0x1bad, .product = 0x028e, .layout = 150 }, // Xbox 360 Controller
    .{ .vendor = 0x1bad, .product = 0xf016, .layout = 23 }, // Xbox 360 Controller
    .{ .vendor = 0x1bad, .product = 0xf023, .layout = 290 }, // MLG
    .{ .vendor = 0x1bad, .product = 0xf028, .layout = 142 }, // Fightpad
    .{ .vendor = 0x1bad, .product = 0xf02e, .layout = 291 }, // Fightpad
    .{ .vendor = 0x1bad, .product = 0xf038, .layout = 141 }, // Fightpad TE
    .{ .vendor = 0x1bad, .product = 0xf03e, .layout = 141 }, // MLG Fightstick TE
    .{ .vendor = 0x1bad, .product = 0xf501, .layout = 140 }, // Horipad EXT2
    .{ .vendor = 0x1bad, .product = 0xf502, .layout = 292 }, // Hori Real Arcade Pro VX
    .{ .vendor = 0x1bad, .product = 0xf900, .layout = 140 }, // Afterglow Xbox Controller
    .{ .vendor = 0x1bad, .product = 0xf901, .layout = 23 }, // BB 070
    .{ .vendor = 0x1bad, .product = 0xfd00, .layout = 140 }, // Xbox 360 Controller
    .{ .vendor = 0x1bad, .product = 0xfd01, .layout = 293 }, // Xbox 360 Controller
    .{ .vendor = 0x1c10, .product = 0x1c17, .layout = 5 }, // uRage Gamepad
    .{ .vendor = 0x1c10, .product = 0x1c18, .layout = 294 }, // Essential
    .{ .vendor = 0x1c1a, .product = 0x0100, .layout = 295 }, // Datel Arcade Joystick
    .{ .vendor = 0x1c59, .product = 0x0024, .layout = 296 }, // THEC64 Joystick
    .{ .vendor = 0x1c59, .product = 0x0026, .layout = 297 }, // THEGamepad
    .{ .vendor = 0x1c5a, .product = 0x0024, .layout = 298 }, // Capcom Home Arcade Controller
    .{ .vendor = 0x1c5b, .product = 0x0024, .layout = 298 }, // Capcom Home Arcade Controller
    .{ .vendor = 0x1c5b, .product = 0x0025, .layout = 298 }, // Capcom Home Arcade Controller
    .{ .vendor = 0x1d51, .product = 0x3002, .layout = 299 }, // iGUGU Gamecore
    .{ .vendor = 0x1d57, .product = 0x0020, .layout = 300 }, // Tomee SNES Adapter
    .{ .vendor = 0x1d57, .product = 0x0021, .layout = 301 }, // Tomee NES Adapter
    .{ .vendor = 0x1d79, .product = 0x0009, .layout = 229 }, // Nyko Playpad
    .{ .vendor = 0x1d79, .product = 0x0301, .layout = 302 }, // Dual Box WII
    .{ .vendor = 0x1dd8, .product = 0x000b, .layout = 303 }, // BUFFALO BSGP1601 Series
    .{ .vendor = 0x1dd8, .product = 0x000e, .layout = 304 }, // iBuffalo AC02 Arcade Joystick
    .{ .vendor = 0x1dd8, .product = 0x000f, .layout = 305 }, // iBUFFALO BSGP1204 Series
    .{ .vendor = 0x1dd8, .product = 0x0010, .layout = 305 }, // iBUFFALO BSGP1204P Series
    .{ .vendor = 0x1e1a, .product = 0x0c12, .layout = 45 }, // PS4 Controller
    .{ .vendor = 0x1f4f, .product = 0x0008, .layout = 14 }, // PS3 Controller
    .{ .vendor = 0x2002, .product = 0x9000, .layout = 306, .has_nintendo_letters = true }, // 8BitDo NES30 Pro
    .{ .vendor = 0x2006, .product = 0x0118, .layout = 307 }, // EMS TrioLinker Plus II
    .{ .vendor = 0x2015, .product = 0x8201, .layout = 308 }, // NGDS
    .{ .vendor = 0x20bc, .product = 0x1260, .layout = 5 }, // Betop 2126F
    .{ .vendor = 0x20bc, .product = 0x1263, .layout = 5 }, // Betop Controller
    .{ .vendor = 0x20bc, .product = 0x1264, .layout = 5 }, // Betop Controller
    .{ .vendor = 0x20bc, .product = 0x2163, .layout = 5 }, // Betop Controller
    .{ .vendor = 0x20bc, .product = 0x5052, .layout = 309 }, // Beitong G3
    .{ .vendor = 0x20bc, .product = 0x5500, .layout = 18 }, // Betop BFM Gamepad
    .{ .vendor = 0x20bc, .product = 0x6050, .layout = 310 }, // Xiaomi XMGP01YM
    .{ .vendor = 0x20bc, .product = 0x9100, .layout = 5 }, // EasySMX Controller
    .{ .vendor = 0x20d6, .product = 0x0060, .layout = 10 }, // Tournament PS3 Controller
    .{ .vendor = 0x20d6, .product = 0x0dad, .layout = 53 }, // Moga Pro
    .{ .vendor = 0x20d6, .product = 0x319f, .layout = 10 }, // Pro Ex mini PS3 Controller
    .{ .vendor = 0x20d6, .product = 0x4026, .layout = 18 }, // PowerA OPS v1 Wireless Controlle
    .{ .vendor = 0x20d6, .product = 0x4033, .layout = 18 }, // PowerA OPS v3 Pro Wireless Contr
    .{ .vendor = 0x20d6, .product = 0x571d, .layout = 10 }, // Airflo PS3 Controller
    .{ .vendor = 0x20d6, .product = 0x576d, .layout = 10 }, // OPP PS3 Controller
    .{ .vendor = 0x20d6, .product = 0x5795, .layout = 10 }, // Pro Elite PS3 Controller
    .{ .vendor = 0x20d6, .product = 0x57c7, .layout = 10 }, // Pro Ex mini PS3 Controller
    .{ .vendor = 0x20d6, .product = 0x57e5, .layout = 10 }, // Batarang
    .{ .vendor = 0x20d6, .product = 0x6271, .layout = 311 }, // Moga Pro
    .{ .vendor = 0x20d6, .product = 0x792a, .layout = 45 }, // BDA PS4 Fightpad
    .{ .vendor = 0x20d6, .product = 0x89e5, .layout = 311 }, // Moga 2
    .{ .vendor = 0x20d6, .product = 0xa710, .layout = 10 }, // Mayflash Magic NS
    .{ .vendor = 0x20d6, .product = 0xa711, .layout = 10 }, // PowerA Wired GameCube Controller
    .{ .vendor = 0x20d6, .product = 0xa712, .layout = 10 }, // PowerA Fusion Nintendo Switch Fi
    .{ .vendor = 0x20d6, .product = 0xa713, .layout = 10 }, // PowerA Nintendo Switch Controlle
    .{ .vendor = 0x20d6, .product = 0xa714, .layout = 10 }, // PowerA Spectra Nintendo Switch C
    .{ .vendor = 0x20d6, .product = 0xa720, .layout = 10 }, // PowerA Advantage Nintendo Switch
    .{ .vendor = 0x20d6, .product = 0xca6d, .layout = 10 }, // PowerA Pro Ex
    .{ .vendor = 0x20e8, .product = 0x5860, .layout = 5 }, // Cideko AK08b
    .{ .vendor = 0x2185, .product = 0x0102, .layout = 7 }, // FF-GP1
    .{ .vendor = 0x21f8, .product = 0x0019, .layout = 312 }, // Shogun Bros Chameleon X1
    .{ .vendor = 0x2222, .product = 0x0060, .layout = 313 }, // Macally
    .{ .vendor = 0x22ba, .product = 0x0107, .layout = 314 }, // Technology Innovation PS2 Adapte
    .{ .vendor = 0x22ba, .product = 0x1020, .layout = 315 }, // PS3 Controller
    .{ .vendor = 0x2345, .product = 0xe015, .layout = 89 }, // Mobapad Chitu HD
    .{ .vendor = 0x2378, .product = 0x100a, .layout = 316 }, // Onlive Wireless Controller
    .{ .vendor = 0x248a, .product = 0x8266, .layout = 317 }, // R1 Mobile Controller
    .{ .vendor = 0x24c6, .product = 0x5300, .layout = 140 }, // Xbox 360 Controller
    .{ .vendor = 0x24c6, .product = 0x531a, .layout = 140 }, // Pro Ex Mini
    .{ .vendor = 0x24c6, .product = 0x543a, .layout = 23 }, // Xbox One Controller
    .{ .vendor = 0x24c6, .product = 0x5b02, .layout = 23 }, // GPX
    .{ .vendor = 0x24c6, .product = 0x5d04, .layout = 23 }, // Sabertooth
    .{ .vendor = 0x24c6, .product = 0x891a, .layout = 18 }, // MOGA XP5-X Plus
    .{ .vendor = 0x24c6, .product = 0x891b, .layout = 18 }, // MOGA XP5-X Plus
    .{ .vendor = 0x24c6, .product = 0x892a, .layout = 107 }, // MOGA XP5-A Plus
    .{ .vendor = 0x24c6, .product = 0x892b, .layout = 18 }, // MOGA XP5-A Plus
    .{ .vendor = 0x24c6, .product = 0xfafd, .layout = 53 }, // Xbox 360 Controller
    .{ .vendor = 0x24c6, .product = 0xfafe, .layout = 318 }, // Rock Candy Controller
    .{ .vendor = 0x2563, .product = 0x0523, .layout = 5 }, // USB Vibration Joystick (BM)
    .{ .vendor = 0x2563, .product = 0x0526, .layout = 18 }, // HJD-X
    .{ .vendor = 0x2563, .product = 0x0527, .layout = 319 }, // ShanWan Gamepad
    .{ .vendor = 0x2563, .product = 0x0575, .layout = 22 }, // PS3 Controller
    .{ .vendor = 0x2563, .product = 0x0578, .layout = 320 }, // Retro Fighters D6
    .{ .vendor = 0x2563, .product = 0x0623, .layout = 321 }, // PS Controller
    .{ .vendor = 0x2563, .product = 0x0676, .layout = 322 }, // BSP Y04
    .{ .vendor = 0x25b6, .product = 0x0001, .layout = 323 }, // Gametel GT004 01
    .{ .vendor = 0x25f0, .product = 0x83c1, .layout = 10 }, // USB Gamepad
    .{ .vendor = 0x25f0, .product = 0x83c2, .layout = 22 }, // Gioteck
    .{ .vendor = 0x25f0, .product = 0x83c3, .layout = 5 }, // Gioteck VX2 Controller
    .{ .vendor = 0x25f0, .product = 0x83c4, .layout = 5 }, // Gioteck VX2 Controller
    .{ .vendor = 0x25f0, .product = 0xc121, .layout = 5 }, // Gioteck PS3 Controller
    .{ .vendor = 0x25f0, .product = 0xc131, .layout = 5 }, // Gioteck PS3 Controller
    .{ .vendor = 0x2717, .product = 0x3144, .layout = 324 }, // XiaoMi Game Controller
    .{ .vendor = 0x2717, .product = 0x5033, .layout = 325 }, // Xiaomi XMGP01YM
    .{ .vendor = 0x27f8, .product = 0x0bbf, .layout = 326 }, // Razer Kishi
    .{ .vendor = 0x2810, .product = 0x0009, .layout = 327, .has_nintendo_letters = true }, // 8BitDo SFC30 Gamepad
    .{ .vendor = 0x2836, .product = 0x0001, .layout = 328 }, // OUYA Game Controller
    .{ .vendor = 0x2888, .product = 0x0503, .layout = 329 }, // V5 Game Pad
    .{ .vendor = 0x288b, .product = 0x0003, .layout = 277 }, // SNES Controller
    .{ .vendor = 0x289b, .product = 0x0002, .layout = 330 }, // Raphnet NES Adapter
    .{ .vendor = 0x289b, .product = 0x0003, .layout = 277 }, // Raphnet SNES Adapter
    .{ .vendor = 0x289b, .product = 0x0005, .layout = 72 }, // Saturn_Adapter_2.0
    .{ .vendor = 0x289b, .product = 0x0008, .layout = 331 }, // Raphnet Dreamcast Adapter
    .{ .vendor = 0x289b, .product = 0x0018, .layout = 332 }, // Raphnet Jaguar Adapter
    .{ .vendor = 0x289b, .product = 0x001e, .layout = 333 }, // Raphnet Vectrex Adapter
    .{ .vendor = 0x289b, .product = 0x0023, .layout = 334 }, // Raphnet 3DO Adapter
    .{ .vendor = 0x289b, .product = 0x0026, .layout = 335 }, // Raphnet SNES Adapter
    .{ .vendor = 0x289b, .product = 0x002b, .layout = 336 }, // Raphnet Wii Classic Adapter
    .{ .vendor = 0x289b, .product = 0x002c, .layout = 336 }, // Raphnet Wii Classic Adapter
    .{ .vendor = 0x289b, .product = 0x002e, .layout = 335 }, // Raphnet SNES Adapter
    .{ .vendor = 0x289b, .product = 0x002f, .layout = 335 }, // Raphnet SNES Adapter
    .{ .vendor = 0x289b, .product = 0x0032, .layout = 337 }, // Raphnet GC and N64 Adapter
    .{ .vendor = 0x289b, .product = 0x003c, .layout = 338 }, // Raphnet N64 Adapter
    .{ .vendor = 0x289b, .product = 0x0043, .layout = 339 }, // Raphnet Saturn
    .{ .vendor = 0x289b, .product = 0x0044, .layout = 340 }, // Raphnet PlayStation Adapter
    .{ .vendor = 0x289b, .product = 0x0056, .layout = 341 }, // Raphnet SNES Adapter
    .{ .vendor = 0x289b, .product = 0x0057, .layout = 341 }, // Raphnet SNES Adapter
    .{ .vendor = 0x289b, .product = 0x0060, .layout = 337 }, // Raphnet GC and N64 Adapter
    .{ .vendor = 0x289b, .product = 0x0061, .layout = 338 }, // Raphnet N64 Adapter
    .{ .vendor = 0x289b, .product = 0x0062, .layout = 342 }, // Raphnet GameCube Adapter
    .{ .vendor = 0x289b, .product = 0x0063, .layout = 338 }, // Raphnet N64 Adapter
    .{ .vendor = 0x289b, .product = 0x0064, .layout = 338 }, // Raphnet N64 Adapter
    .{ .vendor = 0x289b, .product = 0x0069, .layout = 334 }, // Raphnet 3DO Adapter
    .{ .vendor = 0x289b, .product = 0x0080, .layout = 336 }, // Raphnet Wii Classic Adapter
    .{ .vendor = 0x289b, .product = 0x00d0, .layout = 343 }, // Raphnet Dreamcast Adapter
    .{ .vendor = 0x28de, .product = 0x11fc, .layout = 200 }, // Steam Virtual Gamepad
    .{ .vendor = 0x28de, .product = 0x11ff, .layout = 56 }, // Steam Virtual Gamepad
    .{ .vendor = 0x2c22, .product = 0x2000, .layout = 344 }, // QANBA DRONE ARCADE JOYSTICK
    .{ .vendor = 0x2c22, .product = 0x2300, .layout = 345 }, // Qanba Obsidian Arcade Joystick (
    .{ .vendor = 0x2c22, .product = 0x2302, .layout = 10 }, // Qanba Obsidian Arcade Joystick (
    .{ .vendor = 0x2c22, .product = 0x2500, .layout = 45 }, // Qanba Dragon Arcade Joystick
    .{ .vendor = 0x2dc8, .product = 0x02e0, .layout = 346 }, // 8BitDo N30
    .{ .vendor = 0x2dc8, .product = 0x0651, .layout = 347 }, // 8BitDo M30 Gamepad
    .{ .vendor = 0x2dc8, .product = 0x1003, .layout = 348 }, // 8BitDo N30
    .{ .vendor = 0x2dc8, .product = 0x1080, .layout = 348 }, // 8BitDo N30
    .{ .vendor = 0x2dc8, .product = 0x2100, .layout = 66 }, // 8BitDo SN30 Pro
    .{ .vendor = 0x2dc8, .product = 0x2101, .layout = 18 }, // 8BitDo Xbox One SN30 Pro
    .{ .vendor = 0x2dc8, .product = 0x2810, .layout = 349 }, // 8BitDo F30 Arcade Joystick
    .{ .vendor = 0x2dc8, .product = 0x2820, .layout = 350 }, // 8BitDo N30
    .{ .vendor = 0x2dc8, .product = 0x2830, .layout = 255 }, // 8BitDo SFC30
    .{ .vendor = 0x2dc8, .product = 0x2840, .layout = 350 }, // 8BitDo SN30
    .{ .vendor = 0x2dc8, .product = 0x2862, .layout = 327, .has_nintendo_letters = true }, // 8BitDo SN30 Gamepad
    .{ .vendor = 0x2dc8, .product = 0x2865, .layout = 351, .has_nintendo_letters = true }, // 8BitDo N30 Pro 2
    .{ .vendor = 0x2dc8, .product = 0x2869, .layout = 352 }, // 8BitDo N64
    .{ .vendor = 0x2dc8, .product = 0x286a, .layout = 353 }, // 8BitDo GameCube
    .{ .vendor = 0x2dc8, .product = 0x3000, .layout = 255 }, // 8BitDo SN30
    .{ .vendor = 0x2dc8, .product = 0x3001, .layout = 350 }, // 8BitDo SF30
    .{ .vendor = 0x2dc8, .product = 0x3011, .layout = 18 }, // 8BitDo Ultimate Wired Controller
    .{ .vendor = 0x2dc8, .product = 0x3012, .layout = 18 }, // 8BitDo Ultimate
    .{ .vendor = 0x2dc8, .product = 0x3013, .layout = 18 }, // 8BitDo Ultimate Wireless Control
    .{ .vendor = 0x2dc8, .product = 0x3015, .layout = 18 }, // 8BitDo Ultimate C
    .{ .vendor = 0x2dc8, .product = 0x3016, .layout = 18 }, // 8BitDo Ultimate C
    .{ .vendor = 0x2dc8, .product = 0x3017, .layout = 18 }, // 8BitDo Ultimate C
    .{ .vendor = 0x2dc8, .product = 0x3019, .layout = 354 }, // 8BitDo 64 Bluetooth Controller
    .{ .vendor = 0x2dc8, .product = 0x301b, .layout = 355 }, // 8BitDo Ultimate 2C Wireless
    .{ .vendor = 0x2dc8, .product = 0x301c, .layout = 18 }, // 8BitDo Ultimate 2C
    .{ .vendor = 0x2dc8, .product = 0x301d, .layout = 18 }, // 8BitDo Ultimate 2C
    .{ .vendor = 0x2dc8, .product = 0x3100, .layout = 356 }, // 8BitDo Adapter
    .{ .vendor = 0x2dc8, .product = 0x3101, .layout = 351 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3102, .layout = 351 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3103, .layout = 351 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3104, .layout = 351 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3105, .layout = 356 }, // 8BitDo Adapter 2
    .{ .vendor = 0x2dc8, .product = 0x310a, .layout = 18 }, // 8BitDo Ultimate 2C
    .{ .vendor = 0x2dc8, .product = 0x3230, .layout = 327, .has_nintendo_letters = true }, // 8BitDo Zero 2
    .{ .vendor = 0x2dc8, .product = 0x3810, .layout = 306, .has_nintendo_letters = true }, // 8BitDo FC30 Pro
    .{ .vendor = 0x2dc8, .product = 0x3820, .layout = 351, .has_nintendo_letters = true }, // 8BitDo NES30 Pro
    .{ .vendor = 0x2dc8, .product = 0x3830, .layout = 357 }, // 8BitDo N64
    .{ .vendor = 0x2dc8, .product = 0x5001, .layout = 358 }, // 8BitDo M30
    .{ .vendor = 0x2dc8, .product = 0x5006, .layout = 347 }, // 8BitDo M30 Gamepad
    .{ .vendor = 0x2dc8, .product = 0x5101, .layout = 359 }, // 8BitDo M30
    .{ .vendor = 0x2dc8, .product = 0x5103, .layout = 360 }, // 8BitDo SN30
    .{ .vendor = 0x2dc8, .product = 0x5104, .layout = 361 }, // 8BitDo N30
    .{ .vendor = 0x2dc8, .product = 0x5107, .layout = 362 }, // 8BitDo P30
    .{ .vendor = 0x2dc8, .product = 0x5108, .layout = 362 }, // 8BitDo P30
    .{ .vendor = 0x2dc8, .product = 0x5109, .layout = 361 }, // 8BitDo Dogbone
    .{ .vendor = 0x2dc8, .product = 0x5111, .layout = 363 }, // 8BitDo Lite SE
    .{ .vendor = 0x2dc8, .product = 0x5112, .layout = 363 }, // 8BitDo Lite 2
    .{ .vendor = 0x2dc8, .product = 0x6000, .layout = 306, .has_nintendo_letters = true }, // 8BitDo SF30 Pro
    .{ .vendor = 0x2dc8, .product = 0x6001, .layout = 364 }, // 8BitDo SN30 Pro
    .{ .vendor = 0x2dc8, .product = 0x6001, .name_crc = 0x769e, .layout = 365, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6001, .name_crc = 0xfa59, .layout = 306, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6002, .layout = 364, .has_nintendo_letters = true }, // 8BitDo SN30 Pro+
    .{ .vendor = 0x2dc8, .product = 0x6003, .layout = 363 }, // 8BitDo Pro 2
    .{ .vendor = 0x2dc8, .product = 0x6006, .layout = 363, .has_nintendo_letters = true }, // 8BitDo Pro 2
    .{ .vendor = 0x2dc8, .product = 0x6009, .layout = 363 }, // 8BitDo Pro 3
    .{ .vendor = 0x2dc8, .product = 0x6012, .layout = 18 }, // 8BitDo Ultimate 2
    .{ .vendor = 0x2dc8, .product = 0x6100, .layout = 351, .has_nintendo_letters = true }, // 8BitDo SF30 Pro
    .{ .vendor = 0x2dc8, .product = 0x6101, .layout = 364 }, // 8BitDo SN30 Pro
    .{ .vendor = 0x2dc8, .product = 0x6101, .name_crc = 0x190b, .layout = 363, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6102, .layout = 364, .has_nintendo_letters = true }, // 8BitDo SN30 Pro+
    .{ .vendor = 0x2dc8, .product = 0x6103, .layout = 363 }, // 8BitDo Pro 2
    .{ .vendor = 0x2dc8, .product = 0x6728, .layout = 366 }, // 8BitDo S30
    .{ .vendor = 0x2dc8, .product = 0x9000, .layout = 306, .has_nintendo_letters = true }, // 8BitDo FC30 Pro
    .{ .vendor = 0x2dc8, .product = 0x9001, .layout = 351 }, // 8BitDo N30 Pro
    .{ .vendor = 0x2dc8, .product = 0x9002, .layout = 357 }, // 8BitDo N64
    .{ .vendor = 0x2dc8, .product = 0x9012, .layout = 327, .has_nintendo_letters = true }, // 8BitDo SN30 Gamepad
    .{ .vendor = 0x2dc8, .product = 0x9015, .layout = 351, .has_nintendo_letters = true }, // 8BitDo N30 Pro 2
    .{ .vendor = 0x2dc8, .product = 0x9018, .layout = 327, .has_nintendo_letters = true }, // 8BitDo Zero 2
    .{ .vendor = 0x2dc8, .product = 0x9020, .layout = 367, .has_nintendo_letters = true }, // 8BitDo Micro gamepad
    .{ .vendor = 0x2dc8, .product = 0x9025, .layout = 368 }, // 8BitDo NEOGEO
    .{ .vendor = 0x2dc8, .product = 0xab11, .layout = 351 }, // 8BitDo F30 Arcade Joystick
    .{ .vendor = 0x2dc8, .product = 0xab12, .layout = 327 }, // 8BitDo NES30
    .{ .vendor = 0x2dc8, .product = 0xab20, .layout = 350 }, // 8BitDo SN30
    .{ .vendor = 0x2dc8, .product = 0xab21, .layout = 255 }, // 8BitDo SFC30
    .{ .vendor = 0x2dfa, .product = 0x0001, .layout = 369 }, // 3DRUDDER
    .{ .vendor = 0x2e24, .product = 0x0bff, .layout = 370 }, // Hyperkin N64 Adapter
    .{ .vendor = 0x2e24, .product = 0x200a, .layout = 371 }, // Hyperkin Scout Premium SNES Cont
    .{ .vendor = 0x2e24, .product = 0x200b, .layout = 372 }, // Hyperkin Admiral N64 Controller
    .{ .vendor = 0x2e24, .product = 0x386a, .layout = 373 }, // Hyperkin Trooper 2
    .{ .vendor = 0x2e24, .product = 0x486a, .layout = 374 }, // Hyperkin RetroN Sq
    .{ .vendor = 0x2e8a, .product = 0x10dd, .layout = 375 }, // Hand Held Legend GC Ultimate
    .{ .vendor = 0x2e8a, .product = 0x10df, .layout = 376 }, // Hand Held Legend ProGCC
    .{ .vendor = 0x2e95, .product = 0x7725, .layout = 45 }, // Scuf PS4 Controller
    .{ .vendor = 0x2f24, .product = 0x002d, .layout = 22 }, // JYS Adapter
    .{ .vendor = 0x2f24, .product = 0x0037, .layout = 11 }, // Mayflash F101
    .{ .vendor = 0x2f24, .product = 0x0039, .layout = 41 }, // Mayflash F300 Elite Arcade Joyst
    .{ .vendor = 0x2f24, .product = 0x006e, .layout = 377 }, // USB Controller
    .{ .vendor = 0x2f24, .product = 0x0073, .layout = 378 }, // Mayflash Magic NS
    .{ .vendor = 0x2f24, .product = 0x008a, .layout = 378 }, // JYS Adapter
    .{ .vendor = 0x2f24, .product = 0x00f4, .layout = 379 }, // Mayflash N64 Adapter
    .{ .vendor = 0x2f24, .product = 0x00f5, .layout = 380 }, // Mayflash N64 Adapter
    .{ .vendor = 0x2f24, .product = 0x200a, .layout = 371 }, // Hyperkin Scout
    .{ .vendor = 0x2f24, .product = 0xb700, .layout = 381 }, // ESM 9110
    .{ .vendor = 0x3250, .product = 0x1001, .layout = 382 }, // Atari VCS Classic Controller
    .{ .vendor = 0x3250, .product = 0x1002, .layout = 383 }, // Atari VCS Modern Controller
    .{ .vendor = 0x3285, .product = 0x0d17, .layout = 45 }, // Nacon Revolution 5 Pro
    .{ .vendor = 0x3285, .product = 0x0d19, .layout = 45 }, // Nacon Revolution 5 Pro
    .{ .vendor = 0x3507, .product = 0x0004, .layout = 213 }, // ZENAIM ARCADE CONTROLLER
    .{ .vendor = 0x3537, .product = 0x1004, .layout = 23 }, // GameSir T4 Kaleid
    .{ .vendor = 0x3537, .product = 0x1007, .layout = 18 }, // Anbernic RG P01
    .{ .vendor = 0x3537, .product = 0x1022, .layout = 12 }, // GameSir G7 Pro
    .{ .vendor = 0x3537, .product = 0x1046, .layout = 18 }, // Anbernic RG P01
    .{ .vendor = 0x3537, .product = 0x1094, .layout = 18 }, // GameSir Tegenaria Lite
    .{ .vendor = 0x3537, .product = 0x1116, .layout = 18 }, // GameSir X5 Lite
    .{ .vendor = 0x358a, .product = 0x0102, .layout = 384 }, // Backbone One
    .{ .vendor = 0x358a, .product = 0x0201, .layout = 384 }, // Backbone One
    .{ .vendor = 0x358a, .product = 0x0203, .layout = 384 }, // Backbone One
    .{ .vendor = 0x358a, .product = 0x0204, .layout = 384 }, // Backbone One
    .{ .vendor = 0x362c, .product = 0x0001, .layout = 385 }, // Yawman Arrow
    .{ .vendor = 0x3820, .product = 0x0009, .layout = 306, .has_nintendo_letters = true }, // 8BitDo NES30 Pro
    .{ .vendor = 0x38d2, .product = 0x1010, .layout = 386 }, // Void Genesis
    .{ .vendor = 0x38d2, .product = 0x1012, .layout = 386 }, // Void Genesis
    .{ .vendor = 0x5347, .product = 0x6d61, .layout = 103 }, // GameStop
    .{ .vendor = 0x62dd, .product = 0xa715, .layout = 10 }, // PowerA Fusion Nintendo Switch Ar
    .{ .vendor = 0x62dd, .product = 0xa716, .layout = 10 }, // PowerA Fusion Pro Nintendo Switc
    .{ .vendor = 0x6469, .product = 0x6469, .layout = 7 }, // iDroidCon Controller
    .{ .vendor = 0x6666, .product = 0x0667, .layout = 387 }, // PS2 Controller
    .{ .vendor = 0x6666, .product = 0x8801, .layout = 109 }, // USB Controller
    .{ .vendor = 0x6666, .product = 0x8802, .layout = 284 }, // TigerGame PlayStation Adapter
    .{ .vendor = 0x6666, .product = 0x8804, .layout = 284 }, // TigerGame PS/PS2 Game Controller
    .{ .vendor = 0x6708, .product = 0x2666, .layout = 6 }, // RadioShack
    .{ .vendor = 0x7331, .product = 0x0001, .layout = 66 }, // Sony DualShock 3
    .{ .vendor = 0x7545, .product = 0x0104, .layout = 216 }, // Cobra
    .{ .vendor = 0x7545, .product = 0x1122, .layout = 10 }, // SZMY-POWER PC Gamepad
    .{ .vendor = 0x8000, .product = 0x1002, .layout = 242 }, // 8BitDo F30
    .{ .vendor = 0x8282, .product = 0x8001, .layout = 388 }, // Keio
    .{ .vendor = 0x8380, .product = 0x0003, .layout = 1 }, // Betop Gamepad
    .{ .vendor = 0x8888, .product = 0x0308, .layout = 389 }, // PS3 Controller
    .{ .vendor = 0x8888, .product = 0x0408, .layout = 390 }, // PS3 Controller
    .{ .vendor = 0x9886, .product = 0x0025, .layout = 45 }, // Astro C40 TR PS4 Controller
    .{ .vendor = 0xacc4, .product = 0x801c, .layout = 391 }, // KidzPlay Adventure PlayStation C
    .{ .vendor = 0xbeef, .product = 0xfeed, .layout = 392 }, // Monect Virtual Controller
    .{ .vendor = 0xf000, .product = 0x0003, .layout = 393 }, // RetroUSB.com RetroPad
    .{ .vendor = 0xf000, .product = 0x0008, .layout = 394 }, // Sega Saturn Controller
    .{ .vendor = 0xf000, .product = 0x00f1, .layout = 393 }, // RetroUSB.com Super RetroPort
    .{ .vendor = 0xf766, .product = 0x0001, .layout = 85 }, // Game VIB Joystick
    .{ .vendor = 0xf766, .product = 0x0005, .layout = 278 }, // BrutalLegendTest
    .{ .vendor = 0xffe0, .product = 0x0102, .layout = 395 }, // Xiaomi Black Shark (L)
    .{ .vendor = 0xffff, .product = 0x0000, .layout = 103 }, // GameStop Gamepad
};

pub const windows: Table = .{ .pads = &windows_pads, .layouts = &windows_layouts };

const mac_layouts = [_]Layout{
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x04\x05\xff\xff\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc3\xb3\xc4\xb4\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x06\x05\x07\x04\x08\x09\xff\xff\xc4\xb4\xc3\xb3\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\xff\xff\x08\x09\xff\xff\xc4\xb4\xc3\xb3\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x04\x08\x00\x0c\x10\x14\x18\x1c\x20\x24\x28\x2c\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc4\xb4\xc8\xb8\xcc\xbc".*,
    "\x08\x0c\x00\x04\x10\x14\x18\x1c\x20\x24\xff\xff\xd0\xd2\xd3\xd1\x2c\xc0\xb0\xc4\xb4\xc8\xb8\xcc\xbc".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0f\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x04\x00\x08\x0c\xff\x1c\x8c\x90\xff\x24\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc4\xb4\xff\xff\xc8\xb8".*,
    "\x01\x02\x00\x03\xff\x07\x83\x84\xff\x09\xff\xff\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x04\x00\x08\x0c\xff\x1c\x8c\x90\xff\x24\xff\xff\x30\x38\x3c\x34\xff\xc0\xb0\xc4\xb4\xff\xff\xc8\xb8".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\xff\xff\x07\x05\x83\xff\xff\x09\xff\xff\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\xff\x0c\xff\xff\x08\x09\x0b\x0a\xff\xc0\xb0\xb1\xc1\xc2\xb2\xb3\xc3".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\xff\x0c\xff\xff\x08\x09\x0b\x0a\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\xff\xff\xff\xff\x08\x09\x0b\x0a\x0c\xc0\xb0\xb1\xc1\xc2\xb2\xb3\xc3".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x0b\x06\x07\x08\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x04\x01\x05\x06\x07\xff\xff\x02\x03\xff\xff\xc4\xb4\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x02\x01\x03\x04\x06\x05\x07\x09\x0a\x0b\xff\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x02\x01\x03\x04\x06\x05\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\x09\x08\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\xff\xff\x04\x05\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x03\x02\x01\x00\x06\x07\x08\xff\x04\x05\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xc0\xb0\xb1\xc1".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x09\x08\x06\x07\x0b\x0c\x0d\x0e\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x09\x08\x06\x07\x0b\x0c\x0d\x0e\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x09\x08\x06\x07\x0b\x0c\x0d\x0e\x0a\xc0\xb0\xb1\xc1\xc3\xb3\xb4\xc4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x08\x09\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x10\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0f\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x26\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x09\x0a\x84\x85\x04\x06\x07\x08\xd0\xd2\xd3\xd1\x05\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xb1\xc1\xc2\xb2\xb3\xc3".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x05\x08\xff\xff\xff\xff\xff\xff\x02\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0c\x0d\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x03\x07\x09\x0b\x0c\xff\xff\x0f\x10\xff\xff\xd0\xd2\xd3\xd1\x14\xc1\xb1\xc3\xb3\xc4\xb4\xc5\xb5".*,
    "\x0e\x0d\x0f\x0c\x0a\x0b\x08\x09\x00\x03\x01\x02\x04\x06\x07\x05\x10\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x0e\x0d\x0f\x0c\x0a\x0b\x08\x09\x00\x01\x02\x03\x04\x06\x07\x05\x10\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x0d\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\xff\xff\x08\x09\xff\xff\x0c\x0d\x0f\x0e\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x0d\x08\x0a\xff\xff\xff\xff\xff\xff\xd3\xd1\xd0\xd2\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x0c\x09\x0b\xff\xff\xff\xff\xff\xff\xd3\xd1\xd0\xd2\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x08\x0a\x06\x07\xd0\xd2\xd3\xd1\x09\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x00\x03\x02\x04\x05\x82\x85\x08\x0a\x06\x07\xd0\xd2\xd3\xd1\x09\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x06\x0f\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\xff\xff\x04\x05\x06\x0a\xff\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\x03\x08\x02\x07".*,
    "\x00\x01\x02\x03\x0c\x04\x0d\x05\x0e\x06\x0f\x07\x0b\x08\x0a\x09\x10\xc0\xb0\xb1\xc1\xc2\xb2\xb3\xc3".*,
    "\x01\x03\x00\x02\x0d\x05\x0c\x04\xff\x06\xff\xff\x0b\x08\x0a\x09\x10\xc0\xb0\xb1\xc1\xc2\xb2\xb3\xc3".*,
    "\x01\x00\x03\x02\x04\x05\xff\xff\x06\x07\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x03\x02\x04\x05\xff\xff\x06\x07\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\x06\x05\x0b\x0d\x0c\x0e\x04\x03\xff\xff\x0a\x07\x08\x09\x02\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x02\x01\x03\xff\x04\xb4\xc4\xff\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x0a\x0b\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x03\x04\x00\x01\x06\x02\x07\x05\xff\xff\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\xb3\xc3\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc4\xb4".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\xff\xff\xff\xff\xff\xff\x02\x03\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x04\x02\x06\x00\x0c\x0e\x08\x0a\x10\x12\x14\x16\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc2\xb2\xc6\xb6\xc4\xb4".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\x0a\x0b\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xc4\xb4\xc3\xb3".*,
    "\x02\x01\x03\x00\x04\x06\xff\xff\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\x03\x02\x04\x05\x06\x07\x08\x09\xff\xff\x0b\x0d\x0c\x0e\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\xff\x06\x84\x85\xff\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xb3\xc3".*,
    "\x00\x01\x02\x03\x04\x05\x83\x84\x11\x06\x07\x08\xd0\xd2\xd3\xd1\x0f\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x04\x02\x08\x03\xff\x00\xff\x01\x06\x07\xff\xff\xff\xff\xff\xff\x09\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x0a\x09\x07\x08\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0c\x0d\x0f\x10\xd0\xd2\xd3\xd1\x0e\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x06\x04\x05\x07\xff\x08\xff\xff\xc4\xb4\xc3\xb3\x09\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\xff\xff\xff\xff\xff\x05\xff\x09\xff\xff\xc4\xb4\xc3\xb3\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\xff\x04\xff\x05\x08\x09\xff\xff\xc4\xb4\xc3\xb3\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\xff\x04\xff\x05\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc3\xb3\xc4\xb4\xff\xff\xff\xff".*,
    "\x00\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0d\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\xff\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x03\x00\x01\x04\x06\x05\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x02\x06\x08\x0a\x0c\x0e\x04\xff\x12\xff\xff\x18\x1c\x1e\x1a\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x04\x02\x06\x00\x0c\x0e\xff\xff\x10\x12\xff\xff\xc2\xb2\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x02\x00\x03\x04\x05\x06\x84\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\xff\xff\xff\xff\xff\xff\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc4\xb4".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x0a\x0b\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\xff\xff\x82\x85\xff\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x07\x06\xff\xff\x0d\x0c\x05\xff\xff\x04\xff\xff\x03\x02\x01\x00\xff\xc0\xb0\xc1\xb1\x09\x08\x0b\x0a".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0b\x0c\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x01\x00\xff\xff\xff\xff\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x02\x06\x08\xff\x0a\x0e\x04\xff\x0c\xff\xff\xc2\xb2\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\xff\xff\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\xff\xff\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x15\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x04\x00\x06\xff\x08\xff\x0a\x12\x10\xff\xff\xc2\xb2\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x04\x00\x06\x08\x09\x85\x84\xff\x0d\xff\xff\x11\x10\x0f\x0e\xff\xc0\xb0\xc2\xb2\xff\xff\xff\xff".*,
    "\x0e\x0f\x00\x01\x06\x07\x85\x84\x0a\x0b\x0c\x0d\xd0\xd2\xd3\xd1\x15\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x03\x06\x0b\x0d\x11\x13\x15\x17\x19\x1b\x1f\x21\xd0\xd2\xd3\xd1\xff\xc1\xb1\xc3\xb3\xc4\xb4\xc5\xb5".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x16\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x83\x84\x06\x07\x0a\x0b\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc4\xb4\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\xff\xff\x06\x07\xff\xff\xc4\xb4\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x84\x85\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\xff\xff\xc4\xb4\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\xff\xff\xff\xff\xff\xff\x02\x03\xff\xff\xc4\xb4\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\xff\xff\x0c\x0e\x0f\x0d\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x09\x06\x07\x08\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x09\x07\x85\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x09\x08\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x02\x03\xff\xff\xff\xff\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x08\x86\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0f\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x04\x00\x05\x06\x07\xff\xff\x02\x03\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x04\x00\x05\x06\x07\x08\x09\x02\x03\xff\xff\x0c\x0d\x0e\x0f\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x00\x04\x03\x06\x07\x85\x84\x0a\x0b\xff\xff\xff\xff\xff\xff\x02\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\x04\x03\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\xff\xff\x06\x07\x08\x09\xff\x0b\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x03\x01\x04\xff\x0a\x85\x84\xff\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x08\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\xb3\xc2\x06\x07\x08\x09\xc3\x0b\x0d\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\xff\xff\x06\x07\x08\x09\x0a\x0b\x0d\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x84\x85\x0a\x0b\xff\xff\xff\xff\xff\xff\x02\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\xff\x06\xff\x07\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\xff\xff\xff\xff\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x84\x85\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x08\x06\x09\x07\xff\x0a\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x84\x85\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x85\x84\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\xff\xff\xff\xff\xff\xff\xff\xd3\xd1\xd0\xd2\xff\xff\xff\xff".*,
    "\x01\x02\xff\xff\x04\x05\x06\xff\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x04\x00\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xc2\xb2\xc3\xb3".*,
    "\x00\x01\xff\xff\xff\xff\xff\xff\x04\x02\xff\xff\xd0\xd2\xd3\xd1\x03\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x0a\x08\x06\x07\xd0\xd2\xd3\xd1\x09\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x10\x0f\x08\x09\x0a\x0b\x0d\x0c\x11\xc0\xb0\xb1\xc1\xc2\xb2\xb3\xc3".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x0b\xff\xff\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x03\x00\x01\x05\x07\xff\xff\x04\x06\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
};

const mac_pads = [_]Pad{
    .{ .vendor = 0x0079, .product = 0x0006, .version = 0x0107, .layout = 0 }, // Marvo GT-004
    .{ .vendor = 0x0079, .product = 0x0011, .layout = 1 }, // Retrolink Classic Controller
    .{ .vendor = 0x0079, .product = 0x0011, .version = 0x0105, .layout = 2 }, // Retro Controller
    .{ .vendor = 0x0079, .product = 0x0011, .version = 0x0106, .layout = 3, .has_nintendo_letters = true },
    .{ .vendor = 0x0079, .product = 0x1800, .layout = 4 }, // Mayflash WiiU Pro Game Controlle
    .{ .vendor = 0x0079, .product = 0x1800, .version = 0x0100, .layout = 4 }, // Mayflash Wii U Pro Adapter
    .{ .vendor = 0x0079, .product = 0x1803, .version = 0x0100, .layout = 5 }, // Mayflash Wii DolphinBar
    .{ .vendor = 0x0079, .product = 0x181c, .version = 0x0100, .layout = 6 }, // TGZ Controller
    .{ .vendor = 0x0079, .product = 0x181c, .version = 0x1003, .layout = 7 }, // TGZ Controller
    .{ .vendor = 0x0079, .product = 0x1843, .version = 0x0100, .layout = 8 }, // Mayflash GameCube Adapter
    .{ .vendor = 0x0079, .product = 0x1844, .version = 0x0100, .layout = 9 }, // Nintendo GameCube Controller
    .{ .vendor = 0x0079, .product = 0x1846, .version = 0x0100, .layout = 10 }, // GameCube Adapter
    .{ .vendor = 0x0079, .product = 0x18d2, .version = 0x0126, .layout = 11 }, // Mayflash Magic NS
    .{ .vendor = 0x0079, .product = 0x954e, .version = 0x0100, .layout = 12 }, // Hyperkin N64 Adapter
    .{ .vendor = 0x0111, .product = 0x1417, .layout = 13 }, // SteelSeries Stratus XL
    .{ .vendor = 0x0111, .product = 0x1417, .version = 0x0120, .layout = 13 }, // SteelSeries Stratus XL
    .{ .vendor = 0x0111, .product = 0x1420, .layout = 14 }, // SteelSeries Nimbus
    .{ .vendor = 0x0111, .product = 0x1420, .version = 0x0001, .layout = 15 }, // SteelSeries Nimbus
    .{ .vendor = 0x0171, .product = 0x0419, .version = 0x0100, .layout = 16 }, // Amazon Luna Controller
    .{ .vendor = 0x0403, .product = 0x97c1, .layout = 17 }, // Retrode Adapter
    .{ .vendor = 0x0428, .product = 0x4001, .version = 0x0200, .layout = 18 }, // Gravis GamePad Pro
    .{ .vendor = 0x044f, .product = 0xb300, .layout = 19 }, // Thrustmaster Firestorm Dual Powe
    .{ .vendor = 0x044f, .product = 0xb315, .layout = 20 }, // Thrustmaster Dual Analog 3.2
    .{ .vendor = 0x044f, .product = 0xd00e, .version = 0x0200, .layout = 21 }, // ThrustMaster eSwap PRO Controlle
    .{ .vendor = 0x045e, .product = 0x0003, .version = 0x0106, .layout = 22 }, // Microsoft SideWinder
    .{ .vendor = 0x045e, .product = 0x0007, .version = 0x0106, .layout = 23 }, // Microsoft SideWinder
    .{ .vendor = 0x045e, .product = 0x0027, .version = 0x0101, .layout = 24 }, // Microsoft SideWinder Plug and Pl
    .{ .vendor = 0x045e, .product = 0x0028, .version = 0x0102, .layout = 25 }, // Microsoft Dual Strike
    .{ .vendor = 0x045e, .product = 0x028e, .layout = 26 }, // X360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0001, .layout = 27 }, // Steam Virtual Gamepad
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0110, .layout = 28 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x02d1, .layout = 26 }, // Xbox One Wired Controller
    .{ .vendor = 0x045e, .product = 0x02dd, .layout = 26 }, // Xbox One Wired Controller
    .{ .vendor = 0x045e, .product = 0x02e0, .layout = 29 }, // Xbox Wireless Controller
    .{ .vendor = 0x045e, .product = 0x02e0, .version = 0x0001, .layout = 30 }, // PXN P30 Pro Mobile
    .{ .vendor = 0x045e, .product = 0x02e0, .version = 0x0903, .layout = 29 }, // Xbox Wireless Controller
    .{ .vendor = 0x045e, .product = 0x02e3, .layout = 26 }, // Xbox One Wired Controller
    .{ .vendor = 0x045e, .product = 0x02ea, .layout = 26 }, // Xbox Wireless Controller
    .{ .vendor = 0x045e, .product = 0x02fd, .version = 0x0903, .layout = 31 }, // Xbox Wireless Controller
    .{ .vendor = 0x045e, .product = 0x0b05, .version = 0x0903, .layout = 32 }, // Xbox Elite Wireless Controller
    .{ .vendor = 0x045e, .product = 0x0b0a, .layout = 26 }, // Xbox Adaptive Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0501, .layout = 33 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0505, .layout = 33 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0507, .layout = 33 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0509, .layout = 33 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0511, .layout = 33 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0513, .layout = 33 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0515, .layout = 33 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0517, .layout = 33 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0522, .layout = 33 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0523, .layout = 33 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b20, .version = 0x0511, .layout = 33 }, // Xbox Wireless Controller
    .{ .vendor = 0x045e, .product = 0x0b20, .version = 0x0513, .layout = 33 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x0b20, .version = 0x0515, .layout = 33 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x0b22, .version = 0x0513, .layout = 34 }, // Xbox One Elite 2 Controller
    .{ .vendor = 0x045e, .product = 0x0b22, .version = 0x0517, .layout = 33 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b22, .version = 0x0521, .layout = 33 }, // Xbox Series Controller
    .{ .vendor = 0x046d, .product = 0xc216, .layout = 35 }, // Logitech F310 Gamepad (DInput)
    .{ .vendor = 0x046d, .product = 0xc216, .version = 0x0200, .layout = 35 }, // Logitech Dual Action
    .{ .vendor = 0x046d, .product = 0xc216, .version = 0x0300, .layout = 35 }, // Logitech Dual Action
    .{ .vendor = 0x046d, .product = 0xc216, .version = 0x0414, .layout = 35 }, // Logitech Dual Action
    .{ .vendor = 0x046d, .product = 0xc218, .layout = 35 }, // Logitech F510 Gamepad (DInput)
    .{ .vendor = 0x046d, .product = 0xc218, .version = 0x0100, .layout = 36 }, // Logitech RumblePad 2
    .{ .vendor = 0x046d, .product = 0xc219, .layout = 35 }, // Logitech Wireless Gamepad (DInpu
    .{ .vendor = 0x046d, .product = 0xc219, .version = 0x0200, .layout = 36 }, // Logitech Cordless RumblePad 2
    .{ .vendor = 0x046d, .product = 0xc219, .version = 0x0305, .layout = 35 }, // Logitech F710
    .{ .vendor = 0x046d, .product = 0xc21a, .version = 0x0004, .layout = 18 }, // Logitech Precision
    .{ .vendor = 0x046d, .product = 0xc21f, .layout = 26 }, // Logitech F710 Gamepad (XInput)
    .{ .vendor = 0x047d, .product = 0x4005, .version = 0x0101, .layout = 18 }, // Gravis Eliminator Pro
    .{ .vendor = 0x04b4, .product = 0x010a, .layout = 37 }, // Sega Saturn USB Gamepad
    .{ .vendor = 0x04b4, .product = 0x2411, .version = 0x0401, .layout = 38 }, // Flydigi Vader 2
    .{ .vendor = 0x04b4, .product = 0x2412, .version = 0x0303, .layout = 38 }, // Flydigi Vader 2
    .{ .vendor = 0x04e8, .product = 0xa000, .version = 0x011b, .layout = 39 }, // Samsung EIGP20
    .{ .vendor = 0x054c, .product = 0x0268, .layout = 40 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .version = 0x0100, .layout = 40 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .version = 0x0572, .layout = 40 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .version = 0x1002, .layout = 41 }, // Rii RK707
    .{ .vendor = 0x054c, .product = 0x05c4, .layout = 21 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x05c4, .version = 0x0100, .layout = 21 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x05c4, .version = 0x0221, .layout = 21 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x09cc, .layout = 42 }, // Sony DualShock 4 V2
    .{ .vendor = 0x054c, .product = 0x09cc, .version = 0x0100, .layout = 21 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x0ba0, .layout = 42 }, // Sony DualShock 4 Wireless Adapto
    .{ .vendor = 0x054c, .product = 0x0ba0, .version = 0x0100, .layout = 21 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x0cda, .version = 0x0100, .layout = 43 }, // Sony PlayStation Classic Control
    .{ .vendor = 0x054c, .product = 0x0ce6, .version = 0x0100, .layout = 21 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0ce6, .version = 0x0100, .layout = 21, .bus = 5 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0df2, .version = 0x0100, .layout = 21 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0df2, .version = 0x0100, .layout = 21, .bus = 5 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x1337, .version = 0x0100, .layout = 44 }, // Sony PlayStation Vita
    .{ .vendor = 0x056e, .product = 0x2007, .version = 0x0210, .layout = 45 }, // Elecom JC-W01U
    .{ .vendor = 0x057e, .product = 0x2006, .version = 0x0001, .layout = 46 }, // Nintendo Switch Joy-Con (L)
    .{ .vendor = 0x057e, .product = 0x2007, .version = 0x0001, .layout = 47 }, // Nintendo Switch Joy-Con (R)
    .{ .vendor = 0x057e, .product = 0x2009, .layout = 48 }, // Nintendo Switch Pro Controller
    .{ .vendor = 0x057e, .product = 0x2009, .version = 0x0001, .layout = 48 }, // Nintendo Switch Pro Controller
    .{ .vendor = 0x057e, .product = 0x2009, .version = 0x0210, .layout = 49 }, // Nintendo Switch Pro Controller
    .{ .vendor = 0x057e, .product = 0x2009, .version = 0x07ff, .layout = 50, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x057e, .product = 0x2017, .version = 0x0001, .layout = 51 }, // NSO SNES Controller
    .{ .vendor = 0x057e, .product = 0x2019, .version = 0x0001, .layout = 52 }, // NSO N64 Controller
    .{ .vendor = 0x057e, .product = 0x2069, .version = 0x0101, .layout = 53 }, // Nintendo Switch 2 Pro Controller
    .{ .vendor = 0x057e, .product = 0x2073, .version = 0x0101, .layout = 54 }, // NSO GameCube Controller
    .{ .vendor = 0x0583, .product = 0x2060, .layout = 55 }, // iBuffalo USB 2-axis 8-button Gam
    .{ .vendor = 0x0583, .product = 0x2060, .version = 0x0100, .layout = 56, .has_nintendo_letters = true },
    .{ .vendor = 0x0583, .product = 0xb031, .layout = 35 }, // Cideko AK08b
    .{ .vendor = 0x05a0, .product = 0x3232, .version = 0x0108, .layout = 57, .has_nintendo_letters = true },
    .{ .vendor = 0x05a0, .product = 0x3232, .version = 0x0109, .layout = 58, .has_nintendo_letters = true },
    .{ .vendor = 0x05ac, .product = 0x0004, .version = 0x98a8, .layout = 59, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x05ac, .product = 0x061a, .version = 0x0202, .layout = 6 }, // GameSir-T3 2.02
    .{ .vendor = 0x05e3, .product = 0x0681, .version = 0x0100, .layout = 60 }, // Austgame GameCube Adapter
    .{ .vendor = 0x05ef, .product = 0x0003, .version = 0x0200, .layout = 61 }, // InterAct AxisPad
    .{ .vendor = 0x05fd, .product = 0x3000, .version = 0x0110, .layout = 62 }, // Interact GoPad
    .{ .vendor = 0x06a3, .product = 0xf622, .version = 0x0301, .layout = 63 }, // Cyborg V.3 Rumble Pad
    .{ .vendor = 0x0738, .product = 0x3250, .version = 0x0100, .layout = 64 }, // Mad Catz FightPad PRO (PS3)
    .{ .vendor = 0x0738, .product = 0x3384, .version = 0x0100, .layout = 64 }, // Mad Catz FightStick TE S+ (PS3)
    .{ .vendor = 0x0738, .product = 0x8250, .version = 0x0100, .layout = 21 }, // Mad Catz FightPad PRO (PS4)
    .{ .vendor = 0x0738, .product = 0x8384, .version = 0x0100, .layout = 21 }, // Mad Catz FightStick TE S+ (PS4)
    .{ .vendor = 0x0773, .product = 0x0104, .version = 0x0100, .layout = 65 }, // Sanwa PlayOnline Mobile
    .{ .vendor = 0x0810, .product = 0x0001, .layout = 66 }, // Twin USB Joystick
    .{ .vendor = 0x0810, .product = 0x0003, .version = 0x0106, .layout = 67 }, // PlayStation Adapter
    .{ .vendor = 0x0810, .product = 0xe501, .version = 0x0106, .layout = 68 }, // NEXT SNES Controller
    .{ .vendor = 0x0925, .product = 0x03e8, .layout = 69 }, // Mayflash Wii Classic Controller
    .{ .vendor = 0x0926, .product = 0x8888, .version = 0x0288, .layout = 70 }, // Cyber Gadget GameCube Controller
    .{ .vendor = 0x0955, .product = 0x7214, .version = 0x0525, .layout = 71 }, // NVIDIA Controller v01.04
    .{ .vendor = 0x0ae4, .product = 0x0702, .version = 0x0001, .layout = 72 }, // Taito Egret II Mini Controller
    .{ .vendor = 0x0ae4, .product = 0x0703, .version = 0x0001, .layout = 72 }, // Taito Egret II Mini Control Pane
    .{ .vendor = 0x0b05, .product = 0x4500, .version = 0x0031, .layout = 73 }, // ASUS Gamepad
    .{ .vendor = 0x0b05, .product = 0x7905, .version = 0x0100, .layout = 74 }, // ASUS ROG Kunai 3 Gamepad
    .{ .vendor = 0x0b05, .product = 0x7906, .version = 0x0100, .layout = 74 }, // ASUS ROG Kunai 3 Gamepad
    .{ .vendor = 0x0c12, .product = 0x0e10, .version = 0x0100, .layout = 21 }, // ZEROPLUS P4 Gamepad
    .{ .vendor = 0x0c12, .product = 0x0e20, .version = 0x0100, .layout = 21 }, // Brook Mars PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x0e21, .version = 0x0100, .layout = 64 }, // Brook Mars PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x1e10, .version = 0x0100, .layout = 21 }, // ZEROPLUS P4 Wired Gamepad
    .{ .vendor = 0x0ca3, .product = 0x0024, .version = 0x0206, .layout = 75 }, // 8BitDo M30
    .{ .vendor = 0x0ca3, .product = 0x0025, .version = 0x0206, .layout = 76 }, // Sega Genesis Mini 3B Controller
    .{ .vendor = 0x0ca3, .product = 0x0027, .version = 0x0303, .layout = 77 }, // Astro City Mini
    .{ .vendor = 0x0ca3, .product = 0x0028, .version = 0x0303, .layout = 78 }, // Astro City Mini
    .{ .vendor = 0x0e6a, .product = 0x4011, .version = 0x0001, .layout = 79 }, // Atari CX Controller
    .{ .vendor = 0x0e6f, .product = 0x0109, .version = 0x0102, .layout = 80 }, // PDP Versus Fighting Pad
    .{ .vendor = 0x0e6f, .product = 0x0184, .version = 0x0103, .layout = 81 }, // Faceoff Deluxe Nintendo Switch C
    .{ .vendor = 0x0e6f, .product = 0x0187, .version = 0x0105, .layout = 35 }, // Rock Candy Nintendo Switch Contr
    .{ .vendor = 0x0e6f, .product = 0x0201, .layout = 26 }, // GameStop Xbox 360 Controller
    .{ .vendor = 0x0e6f, .product = 0x0203, .version = 0x0425, .layout = 80 }, // Victrix Pro Fight Stick for PS4
    .{ .vendor = 0x0e6f, .product = 0x0207, .version = 0x0603, .layout = 82 }, // Victrix Pro Fight Stick for PS4
    .{ .vendor = 0x0e6f, .product = 0x0401, .layout = 26 }, // Xbox 360 Controller
    .{ .vendor = 0x0e8f, .product = 0x0003, .layout = 83 }, // Piranha xtreme
    .{ .vendor = 0x0e8f, .product = 0x0003, .version = 0x0107, .layout = 84 }, // GreenAsia Joystick
    .{ .vendor = 0x0e8f, .product = 0x0003, .version = 0x0109, .layout = 0 }, // 2 In 1 Joystick
    .{ .vendor = 0x0e8f, .product = 0x3010, .version = 0x0111, .layout = 85 }, // Mayflash Saturn Adapter
    .{ .vendor = 0x0e8f, .product = 0x3013, .version = 0x0111, .layout = 86 }, // HuiJia SNES Controller
    .{ .vendor = 0x0f0d, .product = 0x002d, .version = 0x1000, .layout = 87 }, // Hori Fighting Commander 3 Pro
    .{ .vendor = 0x0f0d, .product = 0x004d, .layout = 64 }, // HORI Gem Pad 3
    .{ .vendor = 0x0f0d, .product = 0x005e, .layout = 64 }, // HORI Fighting Commander 4 PS4
    .{ .vendor = 0x0f0d, .product = 0x005e, .version = 0x0100, .layout = 88 }, // Hori Fighting Commander 4 (PS4)
    .{ .vendor = 0x0f0d, .product = 0x005f, .layout = 64 }, // HORI Fighting Commander 4 PS3
    .{ .vendor = 0x0f0d, .product = 0x005f, .version = 0x0100, .layout = 87 }, // Hori Fighting Commander 4 (PS3)
    .{ .vendor = 0x0f0d, .product = 0x0066, .layout = 89 }, // HORIPAD FPS PLUS 4
    .{ .vendor = 0x0f0d, .product = 0x0066, .version = 0x0100, .layout = 21 }, // HORIPAD 4 (PS4)
    .{ .vendor = 0x0f0d, .product = 0x006e, .version = 0x0100, .layout = 64 }, // HORIPAD 4 (PS3)
    .{ .vendor = 0x0f0d, .product = 0x0084, .version = 0x0100, .layout = 21 }, // Fighting Commander
    .{ .vendor = 0x0f0d, .product = 0x0085, .version = 0x0100, .layout = 64 }, // Fighting Commander
    .{ .vendor = 0x0f0d, .product = 0x0087, .version = 0x0100, .layout = 90 }, // HORI Fighting Stick mini 4 (PS4)
    .{ .vendor = 0x0f0d, .product = 0x0088, .version = 0x0100, .layout = 90 }, // HORI Fighting Stick mini 4 (PS3)
    .{ .vendor = 0x0f0d, .product = 0x0092, .version = 0x0100, .layout = 91 }, // Hori Pokken Tournament DX Pro
    .{ .vendor = 0x0f0d, .product = 0x00aa, .version = 0x0572, .layout = 11 }, // HORI Real Arcade Pro
    .{ .vendor = 0x0f0d, .product = 0x00c1, .version = 0x0572, .layout = 64 }, // Horipad Nintendo Switch Controll
    .{ .vendor = 0x0f0d, .product = 0x00ee, .version = 0x0100, .layout = 92 }, // Horipad Mini 4
    .{ .vendor = 0x0f0d, .product = 0x00f6, .version = 0x0100, .layout = 93 }, // Horipad Switch Controller
    .{ .vendor = 0x0f0d, .product = 0x0138, .version = 0x0108, .layout = 94 }, // Hori PC Engine Mini Controller
    .{ .vendor = 0x0f0d, .product = 0x0200, .version = 0x0115, .layout = 64 }, // Hori Switch Split Pad Pro
    .{ .vendor = 0x0f0d, .product = 0x0200, .version = 0x0117, .layout = 64 }, // Hori Split Pad Fit
    .{ .vendor = 0x1008, .product = 0x01e5, .version = 0x0419, .layout = 95 }, // Anbernic Handheld
    .{ .vendor = 0x1038, .product = 0x1420, .version = 0x0001, .layout = 15 }, // SteelSeries Nimbus
    .{ .vendor = 0x1038, .product = 0x1430, .layout = 26 }, // SteelSeries Stratus Duo
    .{ .vendor = 0x1038, .product = 0x1431, .layout = 26 }, // SteelSeries Stratus Duo
    .{ .vendor = 0x1038, .product = 0x1441, .version = 0x0100, .layout = 6 }, // SteelSeries Nimbus Cloud
    .{ .vendor = 0x11c0, .product = 0x4001, .version = 0x0100, .layout = 21 }, // GameStop PS4 Fun Controller
    .{ .vendor = 0x11ec, .product = 0xa7e1, .version = 0x0101, .layout = 93 }, // Nintendo Switch
    .{ .vendor = 0x11ff, .product = 0x3331, .version = 0x0107, .layout = 96 }, // GameWare PC Control Pad
    .{ .vendor = 0x1209, .product = 0x2f07, .version = 0x0100, .layout = 97 }, // OrangeFox86 DreamPicoPort
    .{ .vendor = 0x1234, .product = 0x0004, .layout = 98 }, // RetroUSB N64 RetroPort
    .{ .vendor = 0x1235, .product = 0xab12, .version = 0x0001, .layout = 58, .has_nintendo_letters = true },
    .{ .vendor = 0x1235, .product = 0xab21, .layout = 99 }, // SFC30 Joystick
    .{ .vendor = 0x124b, .product = 0x4d01, .version = 0x0100, .layout = 100 }, // NYKO AIRFLO EX
    .{ .vendor = 0x1292, .product = 0x464b, .version = 0x0203, .layout = 101 }, // NES Adapter
    .{ .vendor = 0x1292, .product = 0x4745, .version = 0x0200, .layout = 102 }, // Retro Bit Sega Genesis Adapter
    .{ .vendor = 0x12bd, .product = 0xd015, .layout = 103 }, // Tomee SNES USB Controller
    .{ .vendor = 0x12bd, .product = 0xd015, .version = 0x0100, .layout = 104 }, // Tomee SNES USB Controller
    .{ .vendor = 0x145f, .product = 0x01c5, .version = 0x0200, .layout = 11 }, // Trust Gamepad
    .{ .vendor = 0x146b, .product = 0x0d01, .version = 0x0100, .layout = 21 }, // Revolution Pro Controller
    .{ .vendor = 0x146b, .product = 0x0d13, .version = 0x0100, .layout = 21 }, // Revolution Pro Controller 3
    .{ .vendor = 0x14d8, .product = 0xcfce, .layout = 91 }, // MC Cthulhu
    .{ .vendor = 0x1532, .product = 0x0401, .version = 0x0100, .layout = 21 }, // Razer Panthera (PS4)
    .{ .vendor = 0x1532, .product = 0x0402, .version = 0x0100, .layout = 64 }, // Razer Panthera (PS3)
    .{ .vendor = 0x1532, .product = 0x0705, .version = 0x0101, .layout = 105 }, // Razer Raiju Mobile
    .{ .vendor = 0x1532, .product = 0x0900, .version = 0x0200, .layout = 106 }, // Razer Serval
    .{ .vendor = 0x1532, .product = 0x0900, .version = 0x3a16, .layout = 106 }, // Razer Serval
    .{ .vendor = 0x1532, .product = 0x0a03, .layout = 26 }, // Razer Wildcat
    .{ .vendor = 0x1532, .product = 0x1000, .version = 0x0100, .layout = 21 }, // Razer RAIJU
    .{ .vendor = 0x1532, .product = 0x1100, .version = 0x0100, .layout = 21 }, // Razer Raion Fightpad for PS4
    .{ .vendor = 0x1689, .product = 0xfd00, .layout = 26 }, // Razer Onza TE
    .{ .vendor = 0x16c0, .product = 0x05e1, .version = 0x0400, .layout = 107 }, // Ultimate Atari Fight Stick
    .{ .vendor = 0x16c0, .product = 0x05e1, .version = 0x0400, .name_crc = 0x82d5, .layout = 107 },
    .{ .vendor = 0x1781, .product = 0x057e, .layout = 108 }, // Sega Saturn
    .{ .vendor = 0x18d1, .product = 0x9400, .version = 0x0100, .layout = 106 }, // Google Stadia Controller
    .{ .vendor = 0x1915, .product = 0x0040, .version = 0x0001, .layout = 109 }, // Flydigi Vader 2
    .{ .vendor = 0x1915, .product = 0x7856, .version = 0x0110, .layout = 110 }, // Uniplay U6
    .{ .vendor = 0x1949, .product = 0x0402, .version = 0x011b, .layout = 111 }, // Manba One
    .{ .vendor = 0x1949, .product = 0x0419, .version = 0x0101, .layout = 112 }, // Amazon Luna Controller
    .{ .vendor = 0x1a34, .product = 0x0203, .version = 0x0114, .layout = 91 }, // Hori Fighting Stick Mini
    .{ .vendor = 0x1bad, .product = 0xf901, .layout = 26 }, // Gamestop BB-070 X360 Controller
    .{ .vendor = 0x1c59, .product = 0x0024, .version = 0x0021, .layout = 113 }, // THEC64 Joystick
    .{ .vendor = 0x1c59, .product = 0x0026, .version = 0x0021, .layout = 114 }, // THEGamepad
    .{ .vendor = 0x1d50, .product = 0x619e, .version = 0x0001, .layout = 115 }, // CoreOrbits GamerPad
    .{ .vendor = 0x1d57, .product = 0x0020, .version = 0x0021, .layout = 116 }, // Tomee SNES Adapter
    .{ .vendor = 0x1d57, .product = 0x0021, .version = 0x0021, .layout = 117 }, // Tomee NES Adapter
    .{ .vendor = 0x1d79, .product = 0x0301, .version = 0x0109, .layout = 118 }, // Dual Box Wii Classic Adapter
    .{ .vendor = 0x2002, .product = 0x9000, .version = 0x0001, .layout = 119, .has_nintendo_letters = true },
    .{ .vendor = 0x20d6, .product = 0x6271, .version = 0x0001, .layout = 120 }, // Moga Pro 2
    .{ .vendor = 0x20d6, .product = 0x792a, .version = 0x0100, .layout = 21 }, // BDA PS4 Fightpad
    .{ .vendor = 0x20d6, .product = 0xa710, .version = 0x0103, .layout = 64 }, // Mayflash Magic NS
    .{ .vendor = 0x20d6, .product = 0xa711, .version = 0x0200, .layout = 121 }, // PowerA Core Plus Gamecube Contro
    .{ .vendor = 0x20d6, .product = 0xa711, .version = 0x0510, .layout = 64 }, // PowerA Nintendo Switch Controlle
    .{ .vendor = 0x20d6, .product = 0xca6d, .version = 0x0100, .layout = 64 }, // PowerA Pro Ex
    .{ .vendor = 0x2345, .product = 0xe015, .version = 0x0572, .layout = 48 }, // Mobapad Chitu HD
    .{ .vendor = 0x24c6, .product = 0x543a, .layout = 26 }, // PowerA Xbox One Controller
    .{ .vendor = 0x24c6, .product = 0x5d04, .layout = 26 }, // Xbox 360 Wired Controller
    .{ .vendor = 0x24c6, .product = 0x891a, .version = 0x0100, .layout = 74 }, // BDA MOGA XP5-X Plus
    .{ .vendor = 0x24c6, .product = 0x891b, .version = 0x0100, .layout = 33 }, // BDA MOGA XP5-X Plus
    .{ .vendor = 0x24c6, .product = 0x892a, .version = 0x0100, .layout = 105 }, // MOGA XP5-A Plus
    .{ .vendor = 0x24c6, .product = 0x892b, .version = 0x0100, .layout = 33 }, // MOGA XP5-A Plus
    .{ .vendor = 0x24c6, .product = 0xfafe, .layout = 26 }, // Rock Candy PS3
    .{ .vendor = 0x2563, .product = 0x0523, .version = 0x0100, .layout = 0 }, // Redragon Saturn
    .{ .vendor = 0x2563, .product = 0x0526, .version = 0x0100, .layout = 7 }, // Uberwith Controller
    .{ .vendor = 0x2563, .product = 0x0527, .version = 0x0126, .layout = 122 }, // BSP Y04
    .{ .vendor = 0x2563, .product = 0x0575, .version = 0x0100, .layout = 123 }, // ShanWan Gamepad
    .{ .vendor = 0x2563, .product = 0x0575, .version = 0x0200, .layout = 124 }, // NeoGeo mini PAD Controller
    .{ .vendor = 0x2563, .product = 0x0580, .version = 0x0100, .layout = 11 }, // Redgear
    .{ .vendor = 0x2717, .product = 0x3144, .version = 0x0129, .layout = 125 }, // XiaoMi Game Controller
    .{ .vendor = 0x2810, .product = 0x0009, .layout = 99, .has_nintendo_letters = true }, // 8BitDo SFC30 Gamepad
    .{ .vendor = 0x289b, .product = 0x0056, .version = 0x0220, .layout = 126 }, // Raphnet SNES Adapter
    .{ .vendor = 0x289b, .product = 0x0080, .version = 0x0222, .layout = 127 }, // Raphnet Wii Classic Adapter
    .{ .vendor = 0x2c22, .product = 0x2000, .version = 0x0100, .layout = 21 }, // Qanba Drone Arcade Stick
    .{ .vendor = 0x2c22, .product = 0x2502, .version = 0x0100, .layout = 64 }, // Qanba Dragon Arcade Joystick (PS
    .{ .vendor = 0x2dc8, .product = 0x0651, .version = 0x0100, .layout = 128, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x2820, .version = 0x0100, .layout = 129 }, // 8BitDo NES30
    .{ .vendor = 0x2dc8, .product = 0x2830, .version = 0x0100, .layout = 58 }, // 8Bitdo SFC30 Gamepad
    .{ .vendor = 0x2dc8, .product = 0x2840, .version = 0x0100, .layout = 58 }, // 8BitDo SN30
    .{ .vendor = 0x2dc8, .product = 0x2865, .version = 0x0100, .layout = 130, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x2869, .version = 0x0100, .layout = 131 }, // 8BitDo N64
    .{ .vendor = 0x2dc8, .product = 0x286a, .version = 0x0100, .layout = 132 }, // 8BitDo GameCube
    .{ .vendor = 0x2dc8, .product = 0x3011, .version = 0x0200, .layout = 33 }, // 8BitDo Ultimate Wired Controller
    .{ .vendor = 0x2dc8, .product = 0x3012, .version = 0x0100, .layout = 33 }, // 8BitDo Ultimate
    .{ .vendor = 0x2dc8, .product = 0x3013, .version = 0x0001, .layout = 33 }, // 8BitDo Ultimate
    .{ .vendor = 0x2dc8, .product = 0x3013, .version = 0x0200, .layout = 33 }, // 8BitDo Ultimate Wireless Control
    .{ .vendor = 0x2dc8, .product = 0x3015, .version = 0x0001, .layout = 133 }, // 8BitDo Ultimate C
    .{ .vendor = 0x2dc8, .product = 0x3016, .version = 0x0001, .layout = 33 }, // 8BitDo Ultimate C
    .{ .vendor = 0x2dc8, .product = 0x3017, .version = 0x0001, .layout = 134 }, // 8BitDo Ultimate C
    .{ .vendor = 0x2dc8, .product = 0x3019, .layout = 135 }, // 8BitDo 64 Bluetooth Controller
    .{ .vendor = 0x2dc8, .product = 0x3019, .version = 0x0001, .layout = 136 }, // 8BitDo 64
    .{ .vendor = 0x2dc8, .product = 0x3019, .version = 0x0200, .layout = 136 }, // 8BitDo 64
    .{ .vendor = 0x2dc8, .product = 0x301b, .version = 0x0001, .layout = 33 }, // 8BitDo Ultimate 2C Wireless
    .{ .vendor = 0x2dc8, .product = 0x301d, .version = 0x0001, .layout = 33 }, // 8BitDo Ultimate 2C
    .{ .vendor = 0x2dc8, .product = 0x3100, .version = 0x0001, .layout = 137 }, // 8BitDo Adapter
    .{ .vendor = 0x2dc8, .product = 0x3101, .version = 0x0001, .layout = 138 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3102, .version = 0x0001, .layout = 138 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3103, .version = 0x0001, .layout = 138 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3104, .version = 0x0001, .layout = 138 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3105, .version = 0x0200, .layout = 139 }, // 8BitDo Adapter 2
    .{ .vendor = 0x2dc8, .product = 0x3230, .version = 0x0100, .layout = 99, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x3810, .version = 0x0100, .layout = 140, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x5006, .version = 0x0001, .layout = 141, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x5101, .version = 0x0100, .layout = 142 }, // 8BitDo M30
    .{ .vendor = 0x2dc8, .product = 0x5103, .version = 0x0100, .layout = 143 }, // 8BitDo SN30
    .{ .vendor = 0x2dc8, .product = 0x5104, .version = 0x0100, .layout = 144 }, // 8BitDo N30
    .{ .vendor = 0x2dc8, .product = 0x5107, .version = 0x0100, .layout = 145 }, // 8BitDo P30
    .{ .vendor = 0x2dc8, .product = 0x5108, .version = 0x0100, .layout = 146 }, // 8BitDo P30
    .{ .vendor = 0x2dc8, .product = 0x5109, .version = 0x0100, .layout = 144 }, // 8BitDo Dogbone
    .{ .vendor = 0x2dc8, .product = 0x5111, .version = 0x0100, .layout = 147 }, // 8BitDo Lite SE
    .{ .vendor = 0x2dc8, .product = 0x5111, .version = 0x0200, .layout = 147 }, // 8BitDo Lite SE
    .{ .vendor = 0x2dc8, .product = 0x5112, .version = 0x0100, .layout = 147 }, // 8BitDo Lite 2
    .{ .vendor = 0x2dc8, .product = 0x5112, .version = 0x0200, .layout = 147 }, // 8BitDo Lite 2
    .{ .vendor = 0x2dc8, .product = 0x6001, .version = 0x0001, .layout = 148, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6002, .version = 0x0001, .layout = 138, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6006, .version = 0x0100, .layout = 147 }, // 8BitDo Pro 2
    .{ .vendor = 0x2dc8, .product = 0x6006, .version = 0x0200, .layout = 147, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6009, .layout = 149 }, // 8BitDo Pro 3
    .{ .vendor = 0x2dc8, .product = 0x6101, .version = 0x0100, .layout = 138 }, // 8BitDo SN30 Pro
    .{ .vendor = 0x2dc8, .product = 0x6102, .version = 0x0100, .layout = 138, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6728, .version = 0x0100, .layout = 150 }, // 8BitDo S30
    .{ .vendor = 0x2dc8, .product = 0x9000, .version = 0x0001, .layout = 148, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x9001, .version = 0x0001, .layout = 119 }, // 8BitDo NES30 Pro
    .{ .vendor = 0x2dc8, .product = 0x9012, .version = 0x0001, .layout = 99, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x9015, .version = 0x0001, .layout = 151, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x9018, .version = 0x0001, .layout = 99, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x9020, .version = 0x0100, .layout = 152 }, // 8BitDo Micro
    .{ .vendor = 0x2dc8, .product = 0x9025, .version = 0x0001, .layout = 153 }, // 8BitDo NEOGEO
    .{ .vendor = 0x2dc8, .product = 0x9025, .version = 0x0100, .layout = 154 }, // 8BitDo NEOGEO
    .{ .vendor = 0x2dc8, .product = 0x9026, .version = 0x0100, .layout = 155 }, // 8BitDo NEOGEO
    .{ .vendor = 0x2dc8, .product = 0xab12, .version = 0x0001, .layout = 129 }, // 8BitDo NES30
    .{ .vendor = 0x2e24, .product = 0x0bff, .version = 0x0100, .layout = 156 }, // Hyperkin N64 Adapter
    .{ .vendor = 0x2f24, .product = 0x002d, .version = 0x0107, .layout = 11 }, // JYS Adapter
    .{ .vendor = 0x2f24, .product = 0x0073, .version = 0x0200, .layout = 157 }, // Mayflash Magic NS
    .{ .vendor = 0x3250, .product = 0x1001, .version = 0x0145, .layout = 158 }, // Atari VCS Classic
    .{ .vendor = 0x3250, .product = 0x1001, .version = 0x0147, .layout = 158 }, // Atari VCS Classic Controller
    .{ .vendor = 0x3250, .product = 0x1002, .version = 0x0147, .layout = 159 }, // Atari VCS Modern Controller
    .{ .vendor = 0x3285, .product = 0x0689, .version = 0x0100, .layout = 33 }, // NACON Revolution X Unlimited
    .{ .vendor = 0x3507, .product = 0x0004, .version = 0x0100, .layout = 90 }, // ZENAIM ARCADE CONTROLLER
    .{ .vendor = 0x3537, .product = 0x1046, .version = 0x0001, .layout = 33 }, // Anbernic RG P01
    .{ .vendor = 0x3537, .product = 0x1104, .version = 0x0023, .layout = 33 }, // GameSir X4A Xbox Controller
    .{ .vendor = 0x358a, .product = 0x0102, .version = 0x0100, .layout = 33 }, // Backbone One
    .{ .vendor = 0x358a, .product = 0x0201, .version = 0x0100, .layout = 160 }, // Backbone One
    .{ .vendor = 0x358a, .product = 0x0202, .version = 0x0100, .layout = 160 }, // Backbone One
    .{ .vendor = 0x358a, .product = 0x0203, .version = 0x0100, .layout = 160 }, // Backbone One PlayStation Edition
    .{ .vendor = 0x358a, .product = 0x0204, .version = 0x0100, .layout = 33 }, // Backbone One
    .{ .vendor = 0x3820, .product = 0x0009, .version = 0x0100, .layout = 119, .has_nintendo_letters = true },
    .{ .vendor = 0x6666, .product = 0x0667, .version = 0x0288, .layout = 161 }, // Sony PlayStation Adapter
    .{ .vendor = 0x7545, .product = 0x1122, .version = 0x0100, .layout = 64 }, // SZMY-POWER PC Gamepad
    .{ .vendor = 0xf000, .product = 0x00f1, .layout = 162 }, // SNES RetroPort
};

pub const mac: Table = .{ .pads = &mac_pads, .layouts = &mac_layouts };

const linux_layouts = [_]Layout{
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0b\x0c\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x04\x03\x05\x06\x07\x08\xff\xff\x09\x0a\x0c\x0d\xd0\xd2\xd3\xd1\x0b\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\x02\x03\x04\x05\x0b\x0e\xff\x0f\x0c\x0d\x06\x07\x08\x09\x0a\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x02\x03\x04\x05\x0d\x10\xff\x11\x0e\x0f\x08\x09\x0a\x0b\x0c\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x03\x02\x04\x05\xff\xff\x06\x07\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x02\x03\x04\x05\x06\x07\x08\x09\x0e\x0f\x0a\x0b\x0c\x0d\x10\xc1\xb1\xc0\xb0\xc3\xb3\xc2\xb2".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x0c\x09\xff\xff\xd0\xd2\xd3\xd1\x08\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x01\xff\xff\xff\xff\xff\xff\x08\x09\xff\xff\x84\x80\x81\x82\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\xff\xff\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x03\x00\x01\x04\x05\xff\xff\x06\x07\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x06\x05\x07\x04\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0b\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0f\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\xff\x07\x83\x84\xff\x09\xff\xff\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x01\x00\x02\x03\xff\x07\x83\x84\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x01\x00\x02\x03\xff\x07\x04\x05\xff\x09\xff\xff\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xb5\xc5\xb2\xc2".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\xb5\xb4\x11\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x12\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x20\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x09\x06\x07\x08\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x0b\x0c\x0d\x0e\x11\x12\x85\x82\x0f\x10\x15\x16\x05\x06\x03\x04\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x04\x01\x05\x06\x07\xff\xff\x02\x03\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\xff\xff\xff\xff\xff\xff\x02\x03\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x02\x01\x03\x04\x06\x05\x07\x09\x0a\x0b\x0c\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x02\x01\x03\x04\x06\x08\x09\xff\xff\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x02\x01\x03\x04\x06\x05\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\x09\x08\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x09\x08\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\xff\xff\x04\x05\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x03\x02\x01\x00\x06\x07\x08\xff\x04\x05\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xc0\xb0\xb1\xc1".*,
    "\x00\x01\x03\x04\x05\x02\x82\x85\x06\x07\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\xd2\xd0\xd1\xd3\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\x0c\x0d\x0e\x0f\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\x0d\x0e\x0b\x0c\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x08\x09\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\x86\x85\xff\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0f\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x86\x85\x11\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x02\x04\x05\x06\x07\x08\x09\x0b\x0c\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x05\x07\x02\x08\xff\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\x09\x0a\x02\x08\xff\xff\xd0\xd2\xd3\xd1\x05\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x09\x08\xff\xff\xc3\xb3\xc5\xb5\xff\xc0\xb0\xc1\xb1\xc4\xb4\xc2\xb2".*,
    "\x82\x02\x04\x05\x06\x07\xff\xff\x08\x09\x00\xff\xff\xff\xff\xff\x03\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x05\x08\xff\xff\xff\xff\xff\xff\x02\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0c\x0d\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0e\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x02\xff\xff\xff\xff\x04\x05\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\xff\xff\xff\xff\x04\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\x0f\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x06\x05\x07\x08\x0a\x0c\x0b\xd0\xd2\xd3\xd1\x09\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x0e\x0d\x0f\x0c\x0a\x0b\x08\x09\x00\x03\x01\x02\x04\x06\x07\x05\x10\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x0e\x0d\x0f\x0c\x0a\x0b\x8c\x8d\x00\x03\x01\x02\x04\x06\x07\x05\x10\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x02\x04\x05\x82\x85\x08\x09\x0b\x0c\x0d\x0e\x0f\x10\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x02\x04\x05\x82\x85\x08\x09\x0b\x0c\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\x00\x03\x04\x05\xff\xff\x08\x09\xff\xff\x0c\x0d\x0f\x0e\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x0a\x0b\x08\x09\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x02\x04\x05\x06\x07\x0a\x09\xff\xff\x0b\x0e\x0c\x0d\x08\xc0\xb0\xb1\xc1\xc2\xb2\xb3\xc3".*,
    "\x01\x00\x09\x0a\xff\xff\xff\xff\x04\x03\xff\xff\x05\x08\x06\x07\x02\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x02\x04\x05\x06\x07\x08\x09\x0b\x0c\x0d\x0e\x0f\x10\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x02\xff\x06\x82\x85\xff\x07\xff\xff\x08\x09\x0a\x0b\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x02\x04\x05\xff\xff\x08\x09\xff\xff\x0a\x0b\x0c\x0d\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x0d\x08\x0a\xff\xff\xff\xff\xff\xff\xd3\xd1\xd0\xd2\xff\xff\xff\xff".*,
    "\x10\x0f\x0e\x11\x06\x08\xff\xff\xff\x09\x0c\xff\xff\xff\xff\xff\x04\xc1\xb1\xb0\xc0\xff\xff\xff\xff".*,
    "\x00\x01\x03\x02\x05\x06\x07\x08\x09\x0a\x0c\x0d\x0e\x0f\x10\x11\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x0c\x09\x0b\xff\xff\xff\xff\xff\xff\xd3\xd1\xd0\xd2\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x06\xff\xff\xff\x08\x0a\xff\xff\xff\xff\xff\x09\xb1\xc1\xc0\xb0\xff\xff\xff\xff".*,
    "\x00\x01\x03\x02\x05\x06\x07\x08\x09\x0a\x0c\x0d\x0e\x0f\x10\x11\x0b\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x02\x09\x0a\x84\x85\x04\x06\x07\x08\x0b\x0c\x0d\x0e\x05\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x02\x05\x06\x07\x08\x09\x0a\x0c\x0d\xd0\xd2\xd3\xd1\x0b\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x02\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x02\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x02\x05\x06\x07\x08\x09\x0a\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\xff\xff\xff\x02\xff\x04\xff\x05\xff\xff\xd0\xd2\xd3\xd1\x06\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\xff\xff\x06\x07\x08\x09\xff\x0b\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\x04\x02\x0a\x03".*,
    "\x00\x01\x04\x0a\x06\x07\x08\x03\x02\x0b\x09\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\xff\xff\x04\x05\x06\x0a\xff\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\x03\x08\x02\x07".*,
    "\x00\x01\x02\x03\x0c\x04\x0d\x05\x0e\x06\x0f\x07\x0b\x08\x0a\x09\x10\xc0\xb0\xb1\xc1\xc2\xb2\xb3\xc3".*,
    "\x01\x03\x00\x02\x0d\x05\x0c\x04\xff\x06\xff\xff\x0b\x08\x0a\x09\x10\xc0\xb0\xb1\xc1\xc2\xb2\xb3\xc3".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x0a\x0b\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x02\x04\x05\xff\xff\x06\x07\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\x75\x7a\x77\x78\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x21\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x10\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0f\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x06\x07\x04\x05\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x0a\x0b\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x03\x04\x00\x01\x06\x07\x08\x09\x0a\x0b\x02\x05\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x03\x04\x00\x01\xff\x02\xff\x05\x06\x07\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x03\x00\x01\x06\x04\x07\x05\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\xff\xff\x08\x09\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x09\x08\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x01\x02\x00\x03\x06\x07\x04\x05\x08\x0c\x0a\x0b\xd0\xd2\xd3\xd1\x09\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x03\x04\x07\x02\x06\x05\xff\xff\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x09\x08\xff\xff\xd0\xd2\xd3\xd1\x0b\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x01\x02\x00\x03\x04\x05\x82\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc4\xb4".*,
    "\x01\x02\x00\x03\x04\x05\xb3\xc3\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc4\xb4".*,
    "\x02\x03\x00\x01\x04\x05\x06\x07\x0b\xff\x08\x09\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x03\xff\xff\x06\x07\x09\xff\xff\x08\xff\xff\x0a\x0b\x0c\x0d\xff\xc0\xb0\xc1\xb1\x04\x02\x05\x01".*,
    "\x01\x02\x00\x03\x04\x06\x05\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x80\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x02\x01\x03\x06\x09\x04\x05\x07\x08\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x03\x00\x01\x04\x06\x05\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x03\x00\x01\x04\x06\x05\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x04\x03\x05\x06\x08\x07\x09\x0b\x01\x0a\x00\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x06\xff\xff\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x09\x08\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x02\x84\x85\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\xff\xff\x05\x07\x09\xff\xff\x08\xff\xff\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xb2\xc2\xc3\xb3".*,
    "\x00\x01\x02\x03\xff\x06\x84\x85\xff\x07\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xb3\xc3".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x0e\x07\x08\x09\xd0\xd2\xd3\xd1\x0f\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x83\x84\x0e\x06\x07\x08\xd0\xd2\xd3\xd1\x10\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x04\x02\x08\x03\xff\x00\xff\x01\x06\x07\xff\xff\xff\xff\xff\xff\x09\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x09\x0a\x07\x08\xd0\xd2\xd3\xd1\x06\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\x0a\x0b\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\xff\xff\xff\xff\xff\x05\xff\x09\xff\xff\xc4\xb4\xc3\xb3\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\xff\x04\xff\x05\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\xff\x04\xff\x05\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\xff\xff\xff\xff\xff\xff\x03\x02\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\xff\xff\xff\xff\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x00\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\xff\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\x0e\x0d\x0e\x0d\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x02\x03\x01\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x06\x05\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x0b\x09\x0a\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x03\x04\x05\x06\x07\x02\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\xff\x03\x02\x00\x09\x05\x0a\x01\x06\x07\xff\xff\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\xff\xff\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0a\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\xb2\xb5\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\xff\xff\xc1\xb1\xc0\xb0\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x09\x0a\x84\x85\x04\x06\x07\x08\xd0\xd2\xd3\xd1\x05\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0d\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x02\x04\x05\x82\x85\x06\x07\xff\xff\xd0\xd2\xd3\xd1\x08\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\xff\xff\xff\xff\xff\xff\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x02\x03\x05\x04\x07\x06\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x00\x01\x03\x05\x07\x04\x06\x0a\x09\xff\xff\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc4\xb4".*,
    "\x00\x01\x03\x04\x06\x07\x82\x83\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x07\x06\xff\xff\x0d\x0c\x05\xff\xff\x04\xff\xff\x03\x02\x01\x00\xff\xc0\xb0\xc1\xb1\x09\x08\x0b\x0a".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0b\x0c\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x03\x02\xff\xff\xff\xff\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x0c\xff\xff\xff\xff\xff\xff\x09\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x02\x04\x05\x06\x07\x08\x09\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x15\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x0c\x0a\x0d\x0b\x09\x08\x06\x07\x04\x05\x0e\x0f\x00\x02\x03\x01\xff\xc1\xb1\xc0\xb0\xc2\xb2\xc3\xb3".*,
    "\x04\x03\x01\x00\x02\x05\xff\xff\x06\x07\xff\xff\x0b\x0c\x0d\x0e\x09\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\xff\x04\xff\x05\x09\x08\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x05\x03\x04\x02\x06\x07\xc4\xc5\x08\x01\xff\xff\x09\x0a\x0c\x0b\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0c\x0d\xd0\xd2\xd3\xd1\x15\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x11\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x17\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x83\x84\x06\x07\x0a\x0b\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x00\x02\x03\xff\x07\x83\x84\xff\x09\xff\xff\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\xff\xff\xd0\xd2\xd3\xd1\x08\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\xff\xff\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\xff\xff\xff\xff\xff\xff\x0a\xd3\xd1\xd0\xd2\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\xff\xff\x06\x07\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\xff\xff\x06\x07\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x05\x03\x04\x02\x08\x09\x06\x07\x0c\x0d\x0a\x0b\xd0\xd2\xd3\xd1\x0f\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x04\x05\x06\x02\x07\x03\x08\x09\x0a\x0b\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\xff\xff\xff\xff\x08\x09\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x1e\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\xff\x06\x07\x08\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x07\x06\x09\x0a\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\x07\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x09\x06\x07\x08\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x02\x04\x05\x06\x07\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc5\xb5\xc2\xb2".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc2\xb2".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x16\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x01\x03\x00\x04\x05\x06\x07\x08\x09\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x87\x86\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x14\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x03\x01\x02\x04\x05\x82\x85\xff\xff\x06\x07\x08\x09\x0a\x0b\x0e\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x03\x01\x02\x04\x05\x0c\x0d\x0e\x10\x06\x07\x08\x09\x0a\x0b\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x04\x01\x05\x06\x07\xff\xff\x02\x03\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x07\x01\x08\xff\x02\x04\x05\xff\x03\xff\xff\x0a\x0b\x0c\x0d\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\xff\xff\x04\x05\x02\xff\xff\x03\xff\xff\x0a\x0b\x0c\x0d\xff\xc0\xb0\xc1\xb1\x08\x09\x06\x07".*,
    "\x00\x01\xff\xff\xff\xff\xff\xff\x02\x03\xff\xff\xc1\xb1\xc0\xb0\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x04\x00\x05\x06\x07\xff\xff\x02\x03\xff\xff\x0c\x0d\x0e\x0f\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x82\x83\x06\x07\x09\xff\x0c\x0e\x0f\x0d\x08\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x02\x03\x04\x05\x06\x07\x87\x86\x0a\x0b\x0d\x0e\xc5\xb5\xc4\xb4\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\x0c\x0e\x0f\x0d\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x03\x04\x05\x06\x07\x08\x89\x88\x0b\x0c\x0e\x0f\x10\x11\x12\x13\x0d\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\x00\x03\x04\x05\x83\x84\x08\x09\x0a\xff\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x01\x02\x00\x03\x04\x05\x06\x84\x08\x09\x0a\x0b\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x00\x04\x03\x06\x07\x85\x84\x0a\x0b\xff\xff\xff\xff\xff\xff\x02\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x07\x09\x06\x08\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x82\x85\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x04\x03\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\xff\xff\x06\x07\x08\x09\xff\x0b\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x03\x01\x04\xff\x0a\x85\x84\xff\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\xb3\xc2\x06\x07\x85\x84\xc3\x0b\x0d\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x85\x84\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x08\x09\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\xff\x06\xff\x07\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\xff\xff\xff\xff\xff\xff\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x04\x06\x07\x88\x09\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x03\x04\x08\x06\x09\x07\xff\x0a\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x84\x85\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x84\x85\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x02\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\xff\xff\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x04\x03\x06\x07\x08\x09\x0a\x0b\xff\xff\xc1\xb1\xc0\xb0\x0c\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x03\x04\x06\x07\xff\xff\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x02\xff\xff\x04\x05\x06\xff\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\xff\xff\x04\x05\x0e\xff\xff\x09\xff\xff\xd0\xd2\xd3\xd1\xff\xc0\xb0\xc1\xb1\x08\x0b\x0c\x0d".*,
    "\x00\x01\xff\xff\x02\x03\xff\xff\x04\x05\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x02\x01\x03\x0a\x0b\x83\x84\x11\x10\x08\x09\x04\x05\x06\x07\x12\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x00\x03\x02\x0a\x0b\x83\x84\x11\x10\x08\x09\x04\x05\x06\x07\x12\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x08\x09\x0a\x0b\xff\xff\xff\xff\x0c\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x83\x84\x06\x07\x08\x09\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc5\xb5".*,
    "\x01\x04\x00\x03\x06\x07\x08\x09\x0a\x0b\x0d\x0e\xd0\xd2\xd3\xd1\x0c\xff\xff\xff\xff\xc2\xb2\xc3\xb3".*,
    "\x00\xff\x01\xff\xff\xff\xff\xff\x02\x03\xff\xff\xd0\xd2\xd3\xd1\x04\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\xff\xff\xff\xff\xff\xff\x02\x03\xff\xff\xd0\xd2\xd3\xd1\x04\xff\xff\xff\xff\xff\xff\xff\xff".*,
    "\x00\x01\x02\x03\x04\x05\x85\x84\x09\x08\x06\x07\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x03\x02\x04\x05\x82\x85\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc3\xb3\xc4\xb4".*,
    "\x00\x01\x02\x03\x04\x05\xb5\xc4\x09\x08\x06\x07\xd0\xd2\xd3\xd1\x0a\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x00\x01\x02\x03\x04\x05\xb2\xb5\x06\x07\x09\x0a\xd0\xd2\xd3\xd1\x08\xc0\xb0\xc1\xb1\xc4\xb4\xc4\xb4".*,
    "\x01\x00\x02\x03\x04\x05\x0c\x0d\x0a\x0f\xff\xff\x06\x07\x08\x09\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x01\x00\x02\x03\x04\x05\x0e\x0f\x0c\x11\x0d\x10\x08\x09\x0a\x0b\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
    "\x00\x01\x03\x02\x04\x05\x06\x07\x0c\x0d\x0e\x0f\x08\x09\x0a\x0b\x10\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x00\x02\x03\x04\x05\x06\x07\x08\x09\x0b\x0c\x0d\x0e\x0f\x10\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x08\x0b\x09\x0a\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x02\x01\x03\x00\x06\x07\x04\x05\x09\x08\x0a\x0b\x0c\x0e\x0f\x0d\xff\xc0\xb0\xc1\xb1\xc2\xb2\xc3\xb3".*,
    "\x01\x05\x00\x04\x06\x07\xff\xff\x02\x03\xff\xff\xff\xff\xff\xff\xff\xc0\xb0\xc1\xb1\xff\xff\xff\xff".*,
};

const linux_pads = [_]Pad{
    .{ .vendor = 0x0001, .product = 0x0001, .version = 0x0003, .layout = 0, .bus = 5 }, // Nintendo Wiimote
    .{ .vendor = 0x0001, .product = 0x0001, .version = 0x0100, .layout = 1, .bus = 25 }, // Anbernic RG28XX Controller
    .{ .vendor = 0x0001, .product = 0x0001, .version = 0x0101, .layout = 2, .bus = 25 }, // ODROID Go 2
    .{ .vendor = 0x0001, .product = 0x0002, .version = 0x0011, .layout = 3, .bus = 25 }, // ODROID Go 2
    .{ .vendor = 0x0003, .product = 0x0003, .version = 0x0002, .layout = 4 }, // Miroof
    .{ .vendor = 0x0003, .product = 0x0003, .version = 0x0302, .layout = 5, .bus = 25 }, // GameForce Controller
    .{ .vendor = 0x0010, .product = 0x0082, .version = 0x0111, .layout = 6 }, // Akishop Customs PS360+ v1.66
    .{ .vendor = 0x0078, .product = 0x0006, .version = 0x0110, .layout = 7 }, // Microntek USB Joystick
    .{ .vendor = 0x0079, .product = 0x0006, .version = 0x0107, .layout = 8 }, // USB Gamepad
    .{ .vendor = 0x0079, .product = 0x0011, .version = 0x0100, .layout = 9 }, // USB Gamepad1
    .{ .vendor = 0x0079, .product = 0x0011, .version = 0x0110, .layout = 10, .has_nintendo_letters = true },
    .{ .vendor = 0x0079, .product = 0x0011, .version = 0x0110, .name_crc = 0xe86c, .layout = 11 }, // Elecom Gamepad
    .{ .vendor = 0x0079, .product = 0x0011, .version = 0x0111, .layout = 12 }, // Sega Saturn
    .{ .vendor = 0x0079, .product = 0x0016, .version = 0x0111, .layout = 13 }, // Retro Fighters D6
    .{ .vendor = 0x0079, .product = 0x0122, .version = 0x0111, .layout = 14 }, // ZhiXu GuliKit Controller D
    .{ .vendor = 0x0079, .product = 0x0126, .version = 0x0111, .layout = 10 }, // SNES Controller
    .{ .vendor = 0x0079, .product = 0x1800, .version = 0x0111, .layout = 15 }, // Mayflash Wii U Pro Adapter
    .{ .vendor = 0x0079, .product = 0x1803, .version = 0x0111, .layout = 16 }, // Mayflash Wii DolphinBar
    .{ .vendor = 0x0079, .product = 0x181a, .version = 0x0111, .layout = 17 }, // Venom PS4 Arcade Joystick
    .{ .vendor = 0x0079, .product = 0x181b, .version = 0x0111, .layout = 18 }, // Venom PS4 Arcade Joystick
    .{ .vendor = 0x0079, .product = 0x181c, .version = 0x0110, .layout = 19 }, // Mobapad Chitu HD
    .{ .vendor = 0x0079, .product = 0x181c, .version = 0x0111, .layout = 20 }, // TGZ Controller
    .{ .vendor = 0x0079, .product = 0x1830, .version = 0x0111, .layout = 21 }, // Arcade Fightstick F300
    .{ .vendor = 0x0079, .product = 0x1843, .version = 0x0110, .layout = 22 }, // Nintendo GameCube Controller
    .{ .vendor = 0x0079, .product = 0x1844, .version = 0x0110, .layout = 22 }, // Nintendo GameCube Controller
    .{ .vendor = 0x0079, .product = 0x1845, .version = 0x0110, .layout = 23 }, // NEXiLUX GameCube Adapter
    .{ .vendor = 0x0079, .product = 0x1846, .version = 0x0110, .layout = 24 }, // Nintendo GameCube Adapter
    .{ .vendor = 0x0079, .product = 0x18d2, .version = 0x0111, .layout = 17 }, // Mayflash Magic NS
    .{ .vendor = 0x0079, .product = 0x18d4, .version = 0x0100, .layout = 25 }, // GPD Win 2 Controller
    .{ .vendor = 0x00ff, .product = 0x01cb, .version = 0x0110, .layout = 26 }, // Sony PlayStation Portable
    .{ .vendor = 0x0111, .product = 0x1419, .version = 0x0109, .layout = 27, .bus = 5 }, // SteelSeries Stratus XL
    .{ .vendor = 0x0111, .product = 0x1431, .version = 0x011b, .layout = 28, .bus = 5 }, // SteelSeries Stratus Duo
    .{ .vendor = 0x0171, .product = 0x0419, .version = 0x0100, .layout = 29, .bus = 5 }, // Amazon Luna Controller
    .{ .vendor = 0x0378, .product = 0x0003, .version = 0x0003, .layout = 30 }, // TRBot Virtual Joypad
    .{ .vendor = 0x03f0, .product = 0x038d, .version = 0x0111, .layout = 31 }, // HyperX Clutch
    .{ .vendor = 0x03f0, .product = 0x048d, .version = 0x0100, .layout = 31, .bus = 5 }, // HyperX Clutch
    .{ .vendor = 0x0403, .product = 0x97c1, .version = 0x0111, .layout = 32 }, // Retrode Adapter
    .{ .vendor = 0x040b, .product = 0x6533, .version = 0x0100, .layout = 33 }, // Competition Pro
    .{ .vendor = 0x0428, .product = 0x4001, .version = 0x0100, .layout = 13 }, // Gravis Gamepad Pro USB
    .{ .vendor = 0x044f, .product = 0xb300, .version = 0x0110, .layout = 34 }, // Thrustmaster Firestorm Dual Powe
    .{ .vendor = 0x044f, .product = 0xb303, .version = 0x0110, .layout = 35 }, // Thrustmaster Firestorm Dual Anal
    .{ .vendor = 0x044f, .product = 0xb304, .version = 0x0110, .layout = 36 }, // Thrustmaster Firestorm Dual Powe
    .{ .vendor = 0x044f, .product = 0xb312, .version = 0x0110, .layout = 36 }, // Thrustmaster Vibrating Gamepad
    .{ .vendor = 0x044f, .product = 0xb315, .version = 0x0101, .layout = 36 }, // Thrustmaster Dual Analog 3.2
    .{ .vendor = 0x044f, .product = 0xb315, .version = 0x0110, .layout = 36 }, // Thrustmaster Dual Analog 4
    .{ .vendor = 0x044f, .product = 0xb320, .version = 0x0110, .layout = 36 }, // Thrustmaster 2 in 1 DT
    .{ .vendor = 0x044f, .product = 0xb323, .version = 0x0100, .layout = 37 }, // Thrustmaster Dual Trigger 3-in-1
    .{ .vendor = 0x044f, .product = 0xb326, .version = 0x0402, .layout = 25 }, // Thrustmaster GP XID
    .{ .vendor = 0x044f, .product = 0xd007, .version = 0x0100, .layout = 17 }, // Thrustmaster T Mini
    .{ .vendor = 0x044f, .product = 0xd008, .version = 0x0100, .layout = 37 }, // Thrustmaster Run N Drive Wireles
    .{ .vendor = 0x044f, .product = 0xd009, .version = 0x0100, .layout = 17 }, // Thrustmaster Run N Drive Wireles
    .{ .vendor = 0x044f, .product = 0xd00e, .version = 0x0111, .layout = 18 }, // ThrustMaster eSwap PRO Controlle
    .{ .vendor = 0x045e, .product = 0x0003, .version = 0x0100, .layout = 38 }, // Microsoft SideWinder
    .{ .vendor = 0x045e, .product = 0x0007, .version = 0x0100, .layout = 39 }, // Microsoft SideWinder
    .{ .vendor = 0x045e, .product = 0x000e, .version = 0x0100, .layout = 40 }, // Microsoft SideWinder
    .{ .vendor = 0x045e, .product = 0x0027, .version = 0x0100, .layout = 41 }, // Microsoft SideWinder Plug and Pl
    .{ .vendor = 0x045e, .product = 0x0028, .version = 0x0100, .layout = 42 }, // Microsoft Dual Strike
    .{ .vendor = 0x045e, .product = 0x0202, .version = 0x0100, .layout = 43 }, // Xbox Controller
    .{ .vendor = 0x045e, .product = 0x0285, .version = 0x0100, .layout = 43 }, // Microsoft Xbox Controller
    .{ .vendor = 0x045e, .product = 0x0289, .version = 0x0121, .layout = 43 }, // Microsoft Xbox Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0001, .layout = 44 }, // Microsoft Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0100, .layout = 25 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0101, .layout = 25 }, // GPD Win Max 2 6800U Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0102, .layout = 25 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0104, .layout = 25 }, // Microsoft Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0110, .layout = 25 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0114, .layout = 25 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0120, .layout = 25 }, // XInput Adapter
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0147, .layout = 25 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0210, .layout = 45 }, // MSI GC20 V2
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0303, .layout = 25 }, // Be1 GC101 Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0570, .layout = 25 }, // Torid
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0572, .layout = 25 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x0573, .layout = 25 }, // Speedlink Torid
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x2020, .layout = 25 }, // SpeedLink Xeox Pro Analog
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x2156, .layout = 25 }, // Microsoft Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x2362, .layout = 25 }, // Microsoft Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x028e, .version = 0x1130, .layout = 25, .bus = 5 }, // Microsoft Xbox One Elite 2
    .{ .vendor = 0x045e, .product = 0x0291, .version = 0x0107, .layout = 46 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x02a1, .version = 0x0100, .layout = 46 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x02a1, .version = 0x0107, .layout = 25 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x02a1, .version = 0x0114, .layout = 46 }, // Xbox 360 Receiver
    .{ .vendor = 0x045e, .product = 0x02a1, .version = 0x0630, .layout = 25 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x02d1, .version = 0x0101, .layout = 25 }, // Microsoft Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02d1, .version = 0x0102, .layout = 25 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02d1, .version = 0x0203, .layout = 25 }, // Microsoft Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02dd, .version = 0x0203, .layout = 25 }, // Microsoft Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02dd, .version = 0x0203, .layout = 25, .bus = 6 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02e0, .version = 0x0903, .layout = 47, .bus = 5 }, // Xbox One Wireless Controller
    .{ .vendor = 0x045e, .product = 0x02e3, .version = 0x0203, .layout = 25 }, // Microsoft Xbox One Elite
    .{ .vendor = 0x045e, .product = 0x02e3, .version = 0x0902, .layout = 48, .bus = 5 }, // Xbox One Elite
    .{ .vendor = 0x045e, .product = 0x02ea, .layout = 25 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02ea, .version = 0x0301, .layout = 25 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02ea, .version = 0x0408, .layout = 25 }, // Microsoft Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02ea, .version = 0x050f, .layout = 25 }, // Microsoft Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02ea, .version = 0x0511, .layout = 25 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02ea, .version = 0x0515, .layout = 25 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02ea, .version = 0x0517, .layout = 25 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02ea, .version = 0x050b, .layout = 25, .bus = 6 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02ea, .version = 0x050d, .layout = 25, .bus = 6 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02ea, .version = 0x0516, .layout = 25, .bus = 6 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x02fd, .version = 0x0903, .layout = 49, .bus = 5 }, // Xbox One Wireless Controller
    .{ .vendor = 0x045e, .product = 0x02fd, .version = 0x1130, .layout = 25, .bus = 5 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x0719, .version = 0x0100, .layout = 46 }, // Xbox 360 Controller
    .{ .vendor = 0x045e, .product = 0x0b00, .version = 0x0407, .layout = 25 }, // Microsoft Xbox One Elite 2
    .{ .vendor = 0x045e, .product = 0x0b00, .version = 0x0408, .layout = 25 }, // Microsoft Xbox One Elite 2
    .{ .vendor = 0x045e, .product = 0x0b05, .version = 0x0902, .layout = 48, .bus = 5 }, // Xbox One Elite Series 2
    .{ .vendor = 0x045e, .product = 0x0b05, .version = 0x0903, .layout = 50, .bus = 5 }, // Microsoft Xbox One Elite 2
    .{ .vendor = 0x045e, .product = 0x0b0a, .version = 0x0405, .layout = 51 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0501, .layout = 25 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0505, .layout = 25 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0507, .layout = 25 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0509, .layout = 25 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x050b, .layout = 25 }, // Microsoft Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x050d, .layout = 25 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x050f, .layout = 25 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0511, .layout = 25 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0514, .layout = 25 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0515, .layout = 25 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0516, .layout = 25 }, // Microsoft Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0517, .layout = 25 }, // Microsoft Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0501, .layout = 25, .bus = 6 },
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0507, .layout = 25, .bus = 6 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0509, .layout = 25, .bus = 6 },
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x050b, .layout = 25, .bus = 6 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x050d, .layout = 25, .bus = 6 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x050f, .layout = 25, .bus = 6 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0511, .layout = 25, .bus = 6 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b12, .version = 0x0514, .layout = 25, .bus = 6 },
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0505, .layout = 31 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0501, .layout = 31, .bus = 5 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0505, .layout = 31, .bus = 5 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0507, .layout = 31, .bus = 5 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0509, .layout = 31, .bus = 5 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0511, .layout = 31, .bus = 5 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0513, .layout = 31, .bus = 5 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0515, .layout = 31, .bus = 5 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0517, .layout = 31, .bus = 5 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0522, .layout = 31, .bus = 5 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b13, .version = 0x0523, .layout = 31, .bus = 5 }, // Xbox Series Controller
    .{ .vendor = 0x045e, .product = 0x0b20, .version = 0x0513, .layout = 31, .bus = 5 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x0b20, .version = 0x0517, .layout = 31, .bus = 5 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x0b20, .version = 0x0523, .layout = 31, .bus = 5 }, // Xbox One Controller
    .{ .vendor = 0x045e, .product = 0x0b22, .version = 0x0513, .layout = 31, .bus = 5 }, // Xbox One Elite 2 Controller
    .{ .vendor = 0x045e, .product = 0x0b22, .version = 0x0517, .layout = 31, .bus = 5 }, // Xbox One Controller
    .{ .vendor = 0x046d, .product = 0xc20a, .version = 0x0110, .layout = 52 }, // Logitech WingMan RumblePad
    .{ .vendor = 0x046d, .product = 0xc211, .version = 0x0110, .layout = 53 }, // Logitech WingMan Cordless Rumble
    .{ .vendor = 0x046d, .product = 0xc216, .version = 0x0110, .layout = 15 }, // Logitech Dual Action
    .{ .vendor = 0x046d, .product = 0xc216, .version = 0x0111, .layout = 15 }, // Logitech Dual Action
    .{ .vendor = 0x046d, .product = 0xc218, .version = 0x0110, .layout = 15 }, // Logitech RumblePad 2
    .{ .vendor = 0x046d, .product = 0xc219, .version = 0x0110, .layout = 15 }, // Logitech Cordless RumblePad 2
    .{ .vendor = 0x046d, .product = 0xc219, .version = 0x0111, .layout = 15 }, // Logitech F710 Gamepad (DInput)
    .{ .vendor = 0x046d, .product = 0xc21a, .version = 0x0110, .layout = 54 }, // Logitech Precision
    .{ .vendor = 0x046d, .product = 0xc21d, .version = 0x4014, .layout = 25 }, // Logitech F310
    .{ .vendor = 0x046d, .product = 0xc21e, .version = 0x2019, .layout = 25 }, // Logitech F510
    .{ .vendor = 0x046d, .product = 0xc21e, .version = 0x2020, .layout = 25 }, // Logitech F510
    .{ .vendor = 0x046d, .product = 0xc21f, .version = 0x0305, .layout = 25 }, // Logitech F710
    .{ .vendor = 0x046d, .product = 0xcad1, .layout = 15 }, // Logitech Chillstream
    .{ .vendor = 0x046d, .product = 0xcad1, .version = 0x0111, .layout = 15 }, // Logitech Chillstream
    .{ .vendor = 0x046d, .product = 0xcad2, .version = 0x0111, .layout = 15 }, // Precision Controller
    .{ .vendor = 0x047d, .product = 0x4005, .version = 0x0100, .layout = 54 }, // Gravis Eliminator Pro
    .{ .vendor = 0x047d, .product = 0x4006, .version = 0x0110, .layout = 55 }, // Eliminator AfterShock
    .{ .vendor = 0x047d, .product = 0x4007, .version = 0x0100, .layout = 56 }, // Gravis Xterminator Force
    .{ .vendor = 0x04b4, .product = 0x010a, .version = 0x0100, .layout = 57 }, // CYPRESS USB Gamepad
    .{ .vendor = 0x04b4, .product = 0x2411, .version = 0x0111, .layout = 58 }, // Flydigi Vader 2
    .{ .vendor = 0x04b4, .product = 0x2412, .version = 0x0111, .layout = 58 }, // Flydigi Vader 2
    .{ .vendor = 0x04b4, .product = 0x2412, .version = 0x0101, .layout = 59, .bus = 5 }, // Flydigi APEX 4
    .{ .vendor = 0x04d8, .product = 0x0082, .version = 0x0003, .layout = 60 }, // IMS PCU#0 Gamepad Interface
    .{ .vendor = 0x04d8, .product = 0xea4a, .version = 0x0111, .layout = 61 }, // icedragon.io STAC Dance Pad
    .{ .vendor = 0x04d8, .product = 0xea4b, .version = 0x0111, .layout = 61 }, // icedragon.io STAC Dance Pad
    .{ .vendor = 0x04d9, .product = 0x0f16, .version = 0x0100, .layout = 62 }, // Sony PlayStation Adapter
    .{ .vendor = 0x04e8, .product = 0x046e, .version = 0x011b, .layout = 19, .bus = 5 }, // Mocute 053X M59
    .{ .vendor = 0x04e8, .product = 0xa000, .version = 0x011b, .layout = 63, .bus = 5 }, // Samsung EIGP20
    .{ .vendor = 0x0502, .product = 0x1309, .version = 0x0110, .layout = 31 }, // Anbernic RG P01
    .{ .vendor = 0x050d, .product = 0x0803, .version = 0x0110, .layout = 64 }, // Nostromo n45 Dual Analog Gamepad
    .{ .vendor = 0x054c, .product = 0x0268, .version = 0x0110, .layout = 65 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .version = 0x0111, .layout = 66 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .version = 0x8110, .layout = 67 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .version = 0x8111, .layout = 67 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .layout = 65, .bus = 5 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .version = 0x0100, .layout = 66, .bus = 5 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .version = 0x8000, .layout = 67, .bus = 5 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .version = 0x8100, .layout = 67, .bus = 5 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x0268, .version = 0x0100, .layout = 65, .bus = 6 }, // PS3 Controller
    .{ .vendor = 0x054c, .product = 0x05c4, .version = 0x0111, .layout = 18 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x05c4, .version = 0x8100, .layout = 68 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x05c4, .version = 0x8111, .layout = 68 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x05c4, .version = 0x0100, .layout = 18, .bus = 5 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x05c4, .version = 0x8001, .layout = 68, .bus = 5 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x05c4, .version = 0x8100, .layout = 68, .bus = 5 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x09cc, .version = 0x0100, .layout = 18 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x09cc, .version = 0x0111, .layout = 18 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x09cc, .version = 0x8111, .layout = 68 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x09cc, .version = 0x0001, .layout = 18, .bus = 5 }, // Sony DualShock 4
    .{ .vendor = 0x054c, .product = 0x09cc, .version = 0x0100, .layout = 18, .bus = 5 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x09cc, .version = 0x8001, .layout = 68, .bus = 5 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x09cc, .version = 0x8100, .layout = 68, .bus = 5 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x0ba0, .version = 0x0111, .layout = 18 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x0ba0, .version = 0x8111, .layout = 68 }, // PS4 Controller
    .{ .vendor = 0x054c, .product = 0x0cda, .version = 0x0111, .layout = 7 }, // Playstation Controller
    .{ .vendor = 0x054c, .product = 0x0ce6, .version = 0x0100, .layout = 18 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0ce6, .version = 0x0111, .layout = 18 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0ce6, .version = 0x8111, .layout = 68 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0ce6, .version = 0x0100, .layout = 18, .bus = 5 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0ce6, .version = 0x8100, .layout = 68, .bus = 5 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0df2, .version = 0x0111, .layout = 18 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0df2, .version = 0x8111, .layout = 68 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x0df2, .version = 0x0100, .layout = 18, .bus = 5 },
    .{ .vendor = 0x054c, .product = 0x0df2, .version = 0x8100, .layout = 68, .bus = 5 }, // PS5 Controller
    .{ .vendor = 0x054c, .product = 0x1337, .version = 0x0111, .layout = 69 }, // Sony PlayStation Vita
    .{ .vendor = 0x056e, .product = 0x2003, .version = 0x0110, .layout = 70 }, // JC-U3613M - DirectInput Mode
    .{ .vendor = 0x056e, .product = 0x2007, .version = 0x0110, .layout = 71 }, // Elecom W01U
    .{
        .vendor = 0x057e,
        .product = 0x0306,
        .version = 0x0600,
        .name_crc = 0x0d8a,
        .layout = 72,
        .bus = 5,
        .has_nintendo_letters = true,
    },
    .{ .vendor = 0x057e, .product = 0x0306, .version = 0x0600, .name_crc = 0x60be, .layout = 73, .bus = 5 },
    .{ .vendor = 0x057e, .product = 0x0330, .version = 0x0001, .layout = 74, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x057e, .product = 0x0337, .layout = 75 }, // GameCube Adapter
    .{ .vendor = 0x057e, .product = 0x1337, .layout = 76, .bus = 6 }, // Nintendo 3DS
    .{ .vendor = 0x057e, .product = 0x2006, .version = 0x0001, .layout = 77 }, // Nintendo Switch Joy-Con (L)
    .{ .vendor = 0x057e, .product = 0x2006, .version = 0x0001, .layout = 77, .bus = 5 }, // Nintendo Switch Joy-Con (L)
    .{ .vendor = 0x057e, .product = 0x2006, .version = 0x8001, .layout = 78, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x057e, .product = 0x2006, .layout = 79, .bus = 6, .has_nintendo_letters = true },
    .{ .vendor = 0x057e, .product = 0x2007, .version = 0x0001, .layout = 80 }, // Nintendo Switch Joy-Con (R)
    .{ .vendor = 0x057e, .product = 0x2007, .version = 0x0001, .layout = 80, .bus = 5 }, // Nintendo Switch Joy-Con (R)
    .{ .vendor = 0x057e, .product = 0x2007, .version = 0x8001, .layout = 81, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x057e, .product = 0x2008, .layout = 82, .bus = 6, .has_nintendo_letters = true },
    .{ .vendor = 0x057e, .product = 0x2009, .version = 0x0200, .layout = 83 }, // Nintendo Switch Pro Controller
    .{ .vendor = 0x057e, .product = 0x2009, .version = 0x8111, .layout = 84, .has_nintendo_letters = true },
    .{ .vendor = 0x057e, .product = 0x2009, .version = 0x0001, .layout = 85, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x057e, .product = 0x2009, .version = 0x8001, .layout = 84, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x057e, .product = 0x2017, .version = 0x8111, .layout = 86 }, // NSO SNES Controller
    .{
        .vendor = 0x057e,
        .product = 0x2017,
        .version = 0x8111,
        .name_crc = 0xf648,
        .layout = 86,
        .has_nintendo_letters = true,
    },
    .{ .vendor = 0x057e, .product = 0x2017, .version = 0x0001, .layout = 87, .bus = 5 }, // NSO SNES Controller
    .{ .vendor = 0x057e, .product = 0x2017, .version = 0x8001, .layout = 86, .bus = 5 }, // NSO SNES Controller
    .{ .vendor = 0x057e, .product = 0x2017, .version = 0x8001, .name_crc = 0xc1bf, .layout = 88, .bus = 5 },
    .{
        .vendor = 0x057e,
        .product = 0x2017,
        .version = 0x8001,
        .name_crc = 0xdbc0,
        .layout = 86,
        .bus = 5,
        .has_nintendo_letters = true,
    },
    .{ .vendor = 0x057e, .product = 0x2019, .version = 0x8111, .layout = 89 }, // NSO N64 Controller
    .{ .vendor = 0x057e, .product = 0x2019, .version = 0x8111, .name_crc = 0xd670, .layout = 90 },
    .{ .vendor = 0x057e, .product = 0x2019, .version = 0x0001, .layout = 91, .bus = 5 }, // NSO N64 Controller
    .{ .vendor = 0x057e, .product = 0x2019, .version = 0x8001, .layout = 89, .bus = 5 }, // NSO N64 Controller
    .{ .vendor = 0x057e, .product = 0x2019, .version = 0x8001, .name_crc = 0x5e1c, .layout = 90, .bus = 5 },
    .{ .vendor = 0x057e, .product = 0x201e, .version = 0x8111, .layout = 88 }, // NSO Sega Genesis Controller
    .{ .vendor = 0x057e, .product = 0x201e, .version = 0x8111, .name_crc = 0xbb22, .layout = 88 },
    .{ .vendor = 0x057e, .product = 0x2069, .version = 0x0111, .layout = 92 }, // Nintendo Switch 2 Pro Controller
    .{ .vendor = 0x057e, .product = 0x2073, .version = 0x0111, .layout = 93 }, // NSO GameCube Controller
    .{ .vendor = 0x0583, .product = 0x2050, .version = 0x0110, .layout = 94 }, // Rockfire PlayStation Bridge
    .{ .vendor = 0x0583, .product = 0x2060, .version = 0x0110, .layout = 95, .has_nintendo_letters = true },
    .{ .vendor = 0x0583, .product = 0xa000, .version = 0x0110, .layout = 96 }, // Rockfire MaxFire G08XU
    .{ .vendor = 0x05a0, .product = 0x3232, .version = 0x0001, .layout = 97, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x05a0, .product = 0x3232, .version = 0x0108, .layout = 98, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x05ac, .product = 0x022d, .version = 0x011b, .layout = 99, .bus = 5 }, // GameSir G4s
    .{ .vendor = 0x05ac, .product = 0x055b, .version = 0x0110, .layout = 100 }, // GameSir G3w
    .{ .vendor = 0x05ac, .product = 0x057a, .version = 0x0111, .layout = 101 }, // GameSir G5
    .{ .vendor = 0x05ac, .product = 0x061a, .version = 0x0111, .layout = 102 }, // GameSir-T3 2.02
    .{ .vendor = 0x05ac, .product = 0x3232, .version = 0x0001, .layout = 103, .bus = 5 }, // VR-BOX
    .{ .vendor = 0x05ef, .product = 0x0003, .version = 0x0100, .layout = 104 }, // InterAct AxisPad
    .{ .vendor = 0x05fd, .product = 0x262a, .version = 0x0100, .layout = 105 }, // InterAct HammerHead FX
    .{ .vendor = 0x05fd, .product = 0x3000, .version = 0x0100, .layout = 106 }, // InterAct GoPad I-73000 (Fighting
    .{ .vendor = 0x06a3, .product = 0x0107, .version = 0x0100, .layout = 107 }, // Saitek P220
    .{ .vendor = 0x06a3, .product = 0x0109, .version = 0x0100, .layout = 108 }, // Saitek P880
    .{ .vendor = 0x06a3, .product = 0x040b, .version = 0x0100, .layout = 109 }, // Saitek P990 Dual Analog Pad
    .{ .vendor = 0x06a3, .product = 0x040c, .version = 0x0111, .layout = 110 }, // Saitek P2900 Wireless Pad
    .{ .vendor = 0x06a3, .product = 0x0510, .version = 0x0100, .layout = 111 }, // Saitek P150
    .{ .vendor = 0x06a3, .product = 0x5f0d, .version = 0x0110, .layout = 112 }, // Saitek P2600
    .{ .vendor = 0x06a3, .product = 0xf518, .version = 0x0110, .layout = 113 }, // Saitek PLC Saitek P3200 Rumble P
    .{ .vendor = 0x06a3, .product = 0xf620, .version = 0x0111, .layout = 114 }, // Saitek PS2700 Rumble
    .{ .vendor = 0x06a3, .product = 0xf622, .version = 0x0111, .layout = 115 }, // Cyborg V.3 Rumble Pad
    .{ .vendor = 0x06a3, .product = 0xf623, .version = 0x0111, .layout = 114 }, // Saitek Cyborg V.1 Game Pad
    .{ .vendor = 0x06a3, .product = 0xff0c, .version = 0x0110, .layout = 116 }, // Saitek P2500 Force Rumble Pad
    .{ .vendor = 0x06f0, .product = 0x0003, .version = 0x0003, .layout = 30 }, // TRBot Virtual Joypad
    .{ .vendor = 0x06f7, .product = 0x0001, .version = 0x0100, .layout = 117 }, // N64 Adaptoid
    .{ .vendor = 0x0738, .product = 0x3180, .version = 0x0111, .layout = 17 }, // Mad Catz FightStick Alpha PS3
    .{ .vendor = 0x0738, .product = 0x3250, .version = 0x0111, .layout = 17 }, // Mad Catz FightPad PRO (PS3)
    .{ .vendor = 0x0738, .product = 0x3285, .version = 0x0110, .layout = 118 }, // Mad Catz Fightpad
    .{ .vendor = 0x0738, .product = 0x3384, .version = 0x0111, .layout = 17 }, // Mad Catz FightStick TE S+ (PS3)
    .{ .vendor = 0x0738, .product = 0x3480, .version = 0x0111, .layout = 119 }, // Mad Catz fightstick (PS3)
    .{ .vendor = 0x0738, .product = 0x4716, .version = 0x0410, .layout = 25 }, // Mad Catz Xbox 360 Controller
    .{ .vendor = 0x0738, .product = 0x4738, .version = 0x0490, .layout = 120 }, // Mad Catz Xbox 360 Controller
    .{ .vendor = 0x0738, .product = 0x5266, .version = 0x0125, .layout = 17, .bus = 5 }, // Mad Catz C.T.R.L.R
    .{ .vendor = 0x0738, .product = 0x8180, .version = 0x0111, .layout = 17 }, // Mad Catz FightStick Alpha PS4
    .{ .vendor = 0x0738, .product = 0x8250, .version = 0x0111, .layout = 18 }, // Mad Catz FightPad PRO (PS4)
    .{ .vendor = 0x0738, .product = 0x8384, .version = 0x0111, .layout = 18 }, // Mad Catz FightStick TE S+ (PS4)
    .{ .vendor = 0x0738, .product = 0x8480, .version = 0x0111, .layout = 121 }, // Mad Catz fightstick (PS4)
    .{ .vendor = 0x0738, .product = 0x8818, .version = 0x0110, .layout = 119 }, // MadCatz PC USB Wired Stick 8818
    .{ .vendor = 0x0738, .product = 0x8838, .version = 0x0110, .layout = 122 }, // MadCatz PC USB Wired Stick 8838
    .{ .vendor = 0x073b, .product = 0xa104, .version = 0x0100, .layout = 123 }, // Suncom SFX Plus
    .{ .vendor = 0x07b5, .product = 0x004f, .version = 0x0100, .layout = 124 }, // Mega World Logic 3 Controller
    .{ .vendor = 0x07b5, .product = 0x0312, .version = 0x0110, .layout = 125 }, // Mega World Logic 3 Controller
    .{ .vendor = 0x07b5, .product = 0x0315, .version = 0x0110, .layout = 125 }, // impact
    .{ .vendor = 0x07b5, .product = 0x9903, .version = 0x0100, .layout = 126 }, // Thrustmaster Firestorm Digital 2
    .{ .vendor = 0x0810, .product = 0x0001, .version = 0x0110, .layout = 62 }, // Twin USB PS2 Adapter
    .{ .vendor = 0x0810, .product = 0x0003, .version = 0x0110, .layout = 62 }, // USB Gamepad
    .{ .vendor = 0x0810, .product = 0xe501, .version = 0x0110, .layout = 127 }, // NEXT SNES Controller
    .{ .vendor = 0x081f, .product = 0xe401, .version = 0x0110, .layout = 10 }, // Super Famicom Controller
    .{ .vendor = 0x0925, .product = 0x0005, .version = 0x0100, .layout = 128 }, // Sony PS2 pad with SmartJoy adapt
    .{ .vendor = 0x0925, .product = 0x03e8, .version = 0x0101, .layout = 129 }, // Mayflash Wii Classic Adapter
    .{ .vendor = 0x0925, .product = 0x1700, .version = 0x0110, .layout = 130 }, // PS SS N64 Adapter
    .{ .vendor = 0x0925, .product = 0x8866, .version = 0x0100, .layout = 128 }, // MP-8866 Super Dual Box
    .{ .vendor = 0x0926, .product = 0x8888, .version = 0x0100, .layout = 131 }, // Cyber Gadget GameCube Controller
    .{ .vendor = 0x0955, .product = 0x7210, .version = 0x0111, .layout = 132 }, // NVIDIA Controller v01.03
    .{ .vendor = 0x0955, .product = 0x7214, .version = 0x0111, .layout = 133 }, // NVIDIA Controller v01.04
    .{ .vendor = 0x0955, .product = 0x7214, .version = 0x0001, .layout = 133, .bus = 5 }, // NVIDIA Controller v01.04
    .{ .vendor = 0x0a68, .product = 0x0003, .version = 0x0003, .layout = 30 }, // TRBot Virtual Joypad
    .{ .vendor = 0x0ae4, .product = 0x0702, .version = 0x0111, .layout = 134 }, // Taito Egret II Mini Controller
    .{ .vendor = 0x0ae4, .product = 0x0703, .version = 0x0111, .layout = 134 }, // Taito Egret II Mini Control Pane
    .{ .vendor = 0x0b05, .product = 0x4500, .version = 0x0031, .layout = 135, .bus = 5 }, // ASUS Gamepad
    .{ .vendor = 0x0b05, .product = 0x4500, .version = 0x0040, .layout = 135, .bus = 5 }, // ASUS Gamepad
    .{ .vendor = 0x0b05, .product = 0x7905, .version = 0x0111, .layout = 31 }, // ASUS ROG Kunai 3 Gamepad
    .{ .vendor = 0x0b05, .product = 0x7906, .version = 0x0100, .layout = 31, .bus = 5 }, // ASUS ROG Kunai 3 Gamepad
    .{ .vendor = 0x0b43, .product = 0x0003, .version = 0x0100, .layout = 136 }, // EMS Production PS2 Adapter
    .{ .vendor = 0x0c12, .product = 0x0005, .version = 0x0100, .layout = 137 }, // Manta DualShock 2
    .{ .vendor = 0x0c12, .product = 0x0005, .version = 0x0110, .layout = 104 }, // InterAct AxisPad
    .{ .vendor = 0x0c12, .product = 0x0e10, .version = 0x0111, .layout = 18 }, // ZEROPLUS P4 Gamepad
    .{ .vendor = 0x0c12, .product = 0x0e16, .version = 0x0111, .layout = 138 }, // PS3 Controller
    .{ .vendor = 0x0c12, .product = 0x0e20, .version = 0x0111, .layout = 18 }, // Brook Mars PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x0e21, .version = 0x0111, .layout = 17 }, // Brook Mars PS4 Controller
    .{ .vendor = 0x0c12, .product = 0x0e30, .version = 0x0111, .layout = 17 }, // Brook Audio Fighting Board PS3
    .{ .vendor = 0x0c12, .product = 0x0e31, .version = 0x0111, .layout = 18 }, // Brook Audio Fighting Board PS4
    .{ .vendor = 0x0c12, .product = 0x0ef7, .version = 0x0111, .layout = 139 }, // Brook Universal Fighting Board
    .{ .vendor = 0x0c12, .product = 0x1e10, .version = 0x0111, .layout = 18 }, // ZEROPLUS P4 Wired Gamepad
    .{ .vendor = 0x0c12, .product = 0x2e18, .version = 0x0111, .layout = 18 }, // ZEROPLUS P4 Wired Gamepad
    .{ .vendor = 0x0c45, .product = 0x4320, .version = 0x0110, .layout = 14 }, // XEOX Gamepad SL-6556-BK
    .{ .vendor = 0x0ca3, .product = 0x0025, .version = 0x0111, .layout = 140 }, // Sega Genesis Mini 3B Controller
    .{ .vendor = 0x0ca3, .product = 0x0027, .version = 0x0111, .layout = 141 }, // Astro City Mini
    .{ .vendor = 0x0ca3, .product = 0x0028, .version = 0x0111, .layout = 142 }, // Astro City Mini
    .{ .vendor = 0x0de0, .product = 0x0003, .version = 0x0003, .layout = 30 }, // TRBot Virtual Joypad
    .{ .vendor = 0x0e19, .product = 0x1001, .version = 0x0110, .layout = 143 }, // Aquaplus Piece
    .{ .vendor = 0x0e6a, .product = 0x4011, .version = 0x0110, .layout = 144 }, // Atari CX Controller
    .{ .vendor = 0x0e6f, .product = 0x0109, .version = 0x0111, .layout = 145 }, // PDP Versus Fighting Pad
    .{ .vendor = 0x0e6f, .product = 0x011e, .version = 0x0111, .layout = 17 }, // Rock Candy PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x011f, .version = 0x0100, .layout = 25 }, // Rock Candy
    .{ .vendor = 0x0e6f, .product = 0x0128, .version = 0x0111, .layout = 15 }, // PDP PS3 Rock Candy Controller
    .{ .vendor = 0x0e6f, .product = 0x012f, .version = 0x0111, .layout = 17 }, // PDP PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x0130, .version = 0x0101, .layout = 17 }, // EA Sports PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x0131, .version = 0x0100, .layout = 25 }, // PDP EA Sports Controller
    .{ .vendor = 0x0e6f, .product = 0x0139, .version = 0x0213, .layout = 25 }, // Afterglow Prismatic Controller 0
    .{ .vendor = 0x0e6f, .product = 0x0139, .version = 0x0620, .layout = 25 }, // Afterglow Xbox One Controller
    .{ .vendor = 0x0e6f, .product = 0x0139, .version = 0x4300, .layout = 25 }, // Afterglow Prismatic Controller
    .{ .vendor = 0x0e6f, .product = 0x0146, .version = 0x0101, .layout = 146 }, // Rock Candy Xbox One Controller
    .{ .vendor = 0x0e6f, .product = 0x0164, .version = 0x0101, .layout = 25 }, // PDP Battlefield One
    .{ .vendor = 0x0e6f, .product = 0x0180, .version = 0x0111, .layout = 17 }, // Faceoff Pro Nintendo Switch Cont
    .{ .vendor = 0x0e6f, .product = 0x0181, .version = 0x0111, .layout = 17 }, // Faceoff Deluxe Pro Nintendo Swit
    .{ .vendor = 0x0e6f, .product = 0x0184, .version = 0x0111, .layout = 17 }, // Faceoff Deluxe Nintendo Switch C
    .{ .vendor = 0x0e6f, .product = 0x0185, .version = 0x0111, .layout = 147 }, // PDP Fightpad Pro Gamecube Contro
    .{ .vendor = 0x0e6f, .product = 0x0187, .version = 0x0111, .layout = 17 }, // Rock Candy Nintendo Switch Contr
    .{ .vendor = 0x0e6f, .product = 0x0188, .version = 0x0111, .layout = 17 }, // Afterglow Deluxe Nintendo Switch
    .{ .vendor = 0x0e6f, .product = 0x0203, .version = 0x0111, .layout = 145 }, // Victrix Pro Fight Stick for PS4
    .{ .vendor = 0x0e6f, .product = 0x0207, .version = 0x0111, .layout = 148 }, // Victrix Pro Fight Stick for PS4
    .{ .vendor = 0x0e6f, .product = 0x0213, .version = 0x0100, .layout = 25 }, // Afterglow Xbox 360 Controller
    .{ .vendor = 0x0e6f, .product = 0x0214, .version = 0x0111, .layout = 17 }, // PS3 Controller
    .{ .vendor = 0x0e6f, .product = 0x02a7, .version = 0x0223, .layout = 25 }, // PDP Xbox One Raven Black
    .{ .vendor = 0x0e6f, .product = 0x02a8, .version = 0x0223, .layout = 0 }, // PDP Xbox One Controller
    .{ .vendor = 0x0e6f, .product = 0x02b8, .version = 0x0101, .layout = 25 }, // PDP Afterglow Xbox One Controlle
    .{ .vendor = 0x0e6f, .product = 0x02b8, .version = 0x0213, .layout = 25 }, // PDP Afterglow Xbox One Controlle
    .{ .vendor = 0x0e6f, .product = 0x02c8, .version = 0x0112, .layout = 25 }, // PDP Kingdom Hearts Controller
    .{ .vendor = 0x0e6f, .product = 0x02d7, .version = 0x6406, .layout = 149 }, // PDP Black Camo Xbox Series Contr
    .{ .vendor = 0x0e6f, .product = 0x02d8, .version = 0x6406, .layout = 25 }, // PDP Xbox Series Controller
    .{ .vendor = 0x0e6f, .product = 0x02da, .version = 0x6408, .layout = 25 }, // Logic3 Afterglow Xbox Series Con
    .{ .vendor = 0x0e6f, .product = 0x02ef, .version = 0x6407, .layout = 25 }, // PDP Xbox Series Kinetic Controll
    .{ .vendor = 0x0e6f, .product = 0x02f1, .layout = 25 }, // PDP Xbox Atomic
    .{ .vendor = 0x0e6f, .product = 0x0301, .version = 0x0200, .layout = 25 }, // Logic3 Controller
    .{ .vendor = 0x0e6f, .product = 0x0315, .version = 0x0200, .layout = 25 }, // Xbox 360 Controller
    .{ .vendor = 0x0e6f, .product = 0x0401, .version = 0x0100, .layout = 25 }, // Gamestop Logic3 Controller
    .{ .vendor = 0x0e6f, .product = 0x0413, .version = 0x0100, .layout = 25 }, // Xbox Controller
    .{ .vendor = 0x0e6f, .product = 0x1113, .version = 0x0111, .layout = 150 }, // Saffun Controller
    .{ .vendor = 0x0e6f, .product = 0xf501, .version = 0x0110, .layout = 25 }, // Logic3 Gamepad
    .{ .vendor = 0x0e8f, .product = 0x0003, .version = 0x0110, .layout = 151 }, // PS3 Controller
    .{ .vendor = 0x0e8f, .product = 0x0008, .version = 0x0110, .layout = 151 }, // Gasia Co. Ltd PS(R) Gamepad
    .{ .vendor = 0x0e8f, .product = 0x0012, .version = 0x0110, .layout = 152 }, // GreenAsia Inc. USB Joystick
    .{ .vendor = 0x0e8f, .product = 0x1006, .version = 0x0100, .layout = 153 }, // GreenAsia Electronics 4Axes 12Ke
    .{ .vendor = 0x0e8f, .product = 0x3010, .version = 0x0110, .layout = 154 }, // Mayflash Saturn Adapter
    .{ .vendor = 0x0e8f, .product = 0x3013, .version = 0x0101, .layout = 155 }, // iCode Retro Adapter
    .{ .vendor = 0x0e8f, .product = 0x3013, .version = 0x0110, .layout = 156 }, // HuiJia SNES Controller
    .{ .vendor = 0x0e8f, .product = 0x310d, .version = 0x0110, .layout = 17 }, // SZMY Power 3 Turbo
    .{ .vendor = 0x0e8f, .product = 0x3114, .version = 0x0110, .layout = 17 }, // SZMY Power PS3
    .{ .vendor = 0x0f0d, .product = 0x0009, .version = 0x0110, .layout = 17 }, // Natec Genesis P44
    .{ .vendor = 0x0f0d, .product = 0x0010, .version = 0x0111, .layout = 145 }, // HORI CO. LTD. FIGHTING STICK 3
    .{ .vendor = 0x0f0d, .product = 0x0011, .version = 0x0111, .layout = 17 }, // Hori Real Arcade Pro 3
    .{ .vendor = 0x0f0d, .product = 0x0016, .version = 0x0100, .layout = 157 }, // Hori Real Arcade Pro EXSE
    .{ .vendor = 0x0f0d, .product = 0x0022, .version = 0x0111, .layout = 145 }, // HORI CO. LTD. REAL ARCADE Pro.V3
    .{ .vendor = 0x0f0d, .product = 0x004d, .version = 0x0111, .layout = 17 }, // Hori Gem Pad 3
    .{ .vendor = 0x0f0d, .product = 0x005e, .version = 0x0111, .layout = 121 }, // Hori Fighting Commander 4 (PS4)
    .{ .vendor = 0x0f0d, .product = 0x005f, .version = 0x0111, .layout = 119 }, // Hori Fighting Commander 4 (PS3)
    .{ .vendor = 0x0f0d, .product = 0x0066, .version = 0x0111, .layout = 18 }, // HORIPAD 4 (PS4)
    .{ .vendor = 0x0f0d, .product = 0x0067, .version = 0x0101, .layout = 25 }, // Horipad One
    .{ .vendor = 0x0f0d, .product = 0x006a, .version = 0x0111, .layout = 18 }, // HORI CO. LTD. Real Arcade Pro.4
    .{ .vendor = 0x0f0d, .product = 0x006b, .version = 0x0111, .layout = 17 }, // HORI CO. LTD. Real Arcade Pro.4
    .{ .vendor = 0x0f0d, .product = 0x006d, .version = 0x0120, .layout = 158 }, // Hori EDGE 301
    .{ .vendor = 0x0f0d, .product = 0x006e, .version = 0x0111, .layout = 17 }, // HORIPAD 4 (PS3)
    .{ .vendor = 0x0f0d, .product = 0x0084, .version = 0x0111, .layout = 18 }, // HORI Fighting Commander
    .{ .vendor = 0x0f0d, .product = 0x0085, .version = 0x0110, .layout = 17 }, // HORI Fighting Commander
    .{ .vendor = 0x0f0d, .product = 0x0086, .version = 0x0102, .layout = 0 }, // Hori Fighting Commander
    .{ .vendor = 0x0f0d, .product = 0x0087, .version = 0x0111, .layout = 159 }, // HORI Fighting Stick mini 4 (PS4)
    .{ .vendor = 0x0f0d, .product = 0x0088, .version = 0x0111, .layout = 139 }, // HORI Fighting Stick mini 4 (PS3)
    .{ .vendor = 0x0f0d, .product = 0x0092, .version = 0x0111, .layout = 160 }, // Hori Pokken Tournament DX Pro
    .{ .vendor = 0x0f0d, .product = 0x00aa, .version = 0x0111, .layout = 100 }, // HORI Real Arcade Pro
    .{ .vendor = 0x0f0d, .product = 0x00c1, .version = 0x0110, .layout = 161 }, // Retro Bit Legacy16
    .{ .vendor = 0x0f0d, .product = 0x00c1, .version = 0x0111, .layout = 17 }, // Horipad Nintendo Switch Controll
    .{ .vendor = 0x0f0d, .product = 0x00d8, .version = 0x0572, .layout = 162 }, // HORI Real Arcade Pro S
    .{ .vendor = 0x0f0d, .product = 0x00ee, .version = 0x0111, .layout = 163 }, // Horipad Mini 4
    .{ .vendor = 0x0f0d, .product = 0x00f6, .version = 0x0001, .layout = 164, .bus = 5 }, // Horipad Switch Controller
    .{ .vendor = 0x0f0d, .product = 0x00fb, .version = 0x0111, .layout = 100 }, // Hori Hatsune Miku 39S
    .{ .vendor = 0x0f0d, .product = 0x0137, .version = 0x0113, .layout = 165 }, // Hori Fighting Stick Mini
    .{ .vendor = 0x0f0d, .product = 0x0138, .version = 0x0111, .layout = 166 }, // Hori PC Engine Mini Controller
    .{ .vendor = 0x0f0d, .product = 0x0150, .version = 0x0409, .layout = 25 }, // HORI Fighting Commander OCTA
    .{ .vendor = 0x0f0d, .product = 0x0185, .version = 0x0115, .layout = 25 }, // Hori Switch Split Pad Pro
    .{ .vendor = 0x0f0d, .product = 0x0185, .version = 0x0117, .layout = 25 }, // Hori Split Pad Fit
    .{ .vendor = 0x0f0d, .product = 0x0196, .version = 0x0091, .layout = 31, .bus = 5 }, // Wireless HORIPAD For Steam
    .{ .vendor = 0x0f0d, .product = 0x01ab, .version = 0x0111, .layout = 31 }, // Wireless HORIPAD For Steam
    .{ .vendor = 0x0f30, .product = 0x010b, .version = 0x0110, .layout = 167 }, // Jess Tech GGE909 PC Recoil
    .{ .vendor = 0x0f30, .product = 0x0110, .version = 0x0110, .layout = 125 }, // Jess Tech Dual Analog Rumble Pad
    .{ .vendor = 0x0f30, .product = 0x0111, .version = 0x0110, .layout = 125 }, // Jess Tech Colour Rumble Pad
    .{ .vendor = 0x0f30, .product = 0x0112, .version = 0x0110, .layout = 125 }, // Saitek P380
    .{ .vendor = 0x0f30, .product = 0x1012, .version = 0x0110, .layout = 168 }, // Qanba Joystick Plus
    .{ .vendor = 0x0f30, .product = 0x1112, .version = 0x0111, .layout = 169 }, // QanBa Arcade JoyStick
    .{ .vendor = 0x1002, .product = 0x9000, .version = 0x0111, .layout = 170 }, // 8BitDo FC30 Pro
    .{ .vendor = 0x1008, .product = 0x01e5, .version = 0x0101, .layout = 171 }, // Anbernic Handheld
    .{ .vendor = 0x1038, .product = 0x1412, .version = 0x0001, .layout = 172, .bus = 5 }, // SteelSeries Free
    .{ .vendor = 0x1038, .product = 0x1430, .version = 0x0175, .layout = 25 }, // SteelSeries Stratus Duo
    .{ .vendor = 0x1038, .product = 0x1431, .version = 0x0175, .layout = 25 }, // SteelSeries Stratus Duo
    .{ .vendor = 0x1038, .product = 0x1441, .version = 0x0100, .layout = 102, .bus = 5 }, // SteelSeries Nimbus Cloud
    .{ .vendor = 0x10f5, .product = 0x018f, .version = 0x0001, .layout = 164, .bus = 5 },
    .{ .vendor = 0x10f5, .product = 0x7008, .version = 0x0103, .layout = 25, .bus = 6 }, // Turtle Beach Recon
    .{ .vendor = 0x10f5, .product = 0x7013, .layout = 25 }, // Turtle Beach ReactR
    .{ .vendor = 0x10f5, .product = 0x7013, .version = 0x0100, .layout = 25 }, // Turtle Beach ReactR
    .{ .vendor = 0x11c0, .product = 0x4001, .version = 0x0111, .layout = 18 }, // GameStop PS4 Fun Controller
    .{ .vendor = 0x11c0, .product = 0x5503, .version = 0x0111, .layout = 17 }, // Acrux Gamepad
    .{ .vendor = 0x11c0, .product = 0x9105, .version = 0x0111, .layout = 151 }, // Torid
    .{ .vendor = 0x11c1, .product = 0x9101, .version = 0x0111, .layout = 151 }, // EasySMX
    .{ .vendor = 0x11c2, .product = 0x9107, .version = 0x0111, .layout = 151 }, // Be1 GC101 Controller 1.03
    .{ .vendor = 0x11c3, .product = 0x9107, .version = 0x0111, .layout = 31 }, // Be1 GC101 Controller 1.03
    .{ .vendor = 0x11c9, .product = 0x55f0, .version = 0x0111, .layout = 14 }, // HJC Gamepad
    .{ .vendor = 0x11ec, .product = 0xa7e1, .version = 0x0110, .layout = 14 }, // Nintendo Switch
    .{ .vendor = 0x11ff, .product = 0x3331, .version = 0x0110, .layout = 151 }, // PC Game Controller
    .{ .vendor = 0x11ff, .product = 0x3341, .version = 0x0110, .layout = 7 }, // PS2 Controller
    .{ .vendor = 0x1234, .product = 0x0004, .version = 0x0100, .layout = 173 }, // RetroUSB N64 RetroPort
    .{ .vendor = 0x1235, .product = 0xab12, .version = 0x0110, .layout = 98, .has_nintendo_letters = true },
    .{ .vendor = 0x1235, .product = 0xab20, .version = 0x0110, .layout = 98, .has_nintendo_letters = true },
    .{ .vendor = 0x1235, .product = 0xab21, .version = 0x0110, .layout = 174 }, // 8BitDo SFC30
    .{ .vendor = 0x124b, .product = 0x4d01, .version = 0x0100, .layout = 175 }, // NYKO AIRFLO EX
    .{ .vendor = 0x1292, .product = 0x4e47, .version = 0x0100, .layout = 176 }, // NeoGeo X Arcade Stick
    .{ .vendor = 0x12bd, .product = 0xc003, .version = 0x0110, .layout = 15 }, // Joypad Alpha Shock
    .{ .vendor = 0x12bd, .product = 0xd015, .version = 0x0110, .layout = 10 }, // Tomee SNES USB Controller
    .{ .vendor = 0x1345, .product = 0x1000, .version = 0x0110, .layout = 14 }, // Genius Maxfire Grandias 12
    .{ .vendor = 0x1345, .product = 0x3008, .version = 0x0110, .layout = 138 }, // NYKO CORE
    .{ .vendor = 0x145f, .product = 0x01c5, .version = 0x0110, .layout = 100 }, // Trust Gamepad
    .{ .vendor = 0x145f, .product = 0x0231, .version = 0x0110, .layout = 151 }, // PS3 Controller
    .{ .vendor = 0x146b, .product = 0x0609, .version = 0x0114, .layout = 25 }, // Nacon Asymmetric PS4 Controller
    .{ .vendor = 0x146b, .product = 0x0902, .version = 0x0111, .layout = 15 }, // Bigben
    .{ .vendor = 0x146b, .product = 0x0c01, .version = 0x0110, .layout = 164 }, // NACON GC-400ES
    .{ .vendor = 0x146b, .product = 0x0d01, .version = 0x0111, .layout = 18 }, // Revolution Pro Controller
    .{ .vendor = 0x146b, .product = 0x0d13, .version = 0x0111, .layout = 18 }, // Revolution Pro Controller 3
    .{ .vendor = 0x146b, .product = 0x5500, .version = 0x0111, .layout = 164 }, // Bigben Interactive Gamepad
    .{ .vendor = 0x14d8, .product = 0x6208, .version = 0x0111, .layout = 177 }, // HitBox (PS3/PC) Analog Mode
    .{ .vendor = 0x14d8, .product = 0xcd07, .version = 0x0111, .layout = 178 }, // Toodles 2008 Chimp PC/PS3
    .{ .vendor = 0x1532, .product = 0x0401, .version = 0x0111, .layout = 18 }, // Razer Panthera (PS4)
    .{ .vendor = 0x1532, .product = 0x0402, .version = 0x0111, .layout = 17 }, // Razer Panthera (PS3)
    .{ .vendor = 0x1532, .product = 0x0705, .version = 0x0100, .layout = 179 }, // Razer Raiju Mobile
    .{ .vendor = 0x1532, .product = 0x0900, .version = 0x0111, .layout = 180 }, // Razer Serval
    .{ .vendor = 0x1532, .product = 0x0900, .version = 0x3a16, .layout = 180, .bus = 5 }, // Razer Serval
    .{ .vendor = 0x1532, .product = 0x0a03, .version = 0x0101, .layout = 25 }, // Razer Wildcat
    .{ .vendor = 0x1532, .product = 0x0a14, .version = 0x0101, .layout = 25 }, // Razer Wolverine Ultimate Xbox
    .{ .vendor = 0x1532, .product = 0x1000, .version = 0x0111, .layout = 18 }, // Razer RAIJU
    .{ .vendor = 0x1532, .product = 0x1008, .version = 0x0111, .layout = 163 }, // Razer Panthera PS4 Evo Arcade St
    .{ .vendor = 0x1532, .product = 0x100a, .version = 0x0001, .layout = 163, .bus = 5 },
    .{ .vendor = 0x1532, .product = 0x100b, .version = 0x0111, .layout = 18 }, // Razer Wolverine PS5 Controller
    .{ .vendor = 0x1532, .product = 0x1100, .version = 0x0111, .layout = 18 }, // Razer Raion Fightpad for PS4
    .{ .vendor = 0x1689, .product = 0xfd01, .version = 0x0124, .layout = 46 }, // Razer Onza Classic Edition
    .{ .vendor = 0x1689, .product = 0xfe00, .version = 0x0124, .layout = 25 }, // Razer Sabertooth
    .{ .vendor = 0x16c0, .product = 0x0487, .version = 0x0111, .layout = 181 }, // Serial/Keyboard/Mouse/Joystick
    .{ .vendor = 0x16c0, .product = 0x05e1, .version = 0x0101, .layout = 182 }, // XinMo Dual Arcade
    .{ .vendor = 0x16c0, .product = 0x05e1, .version = 0x0110, .layout = 183 }, // Ultimate Atari Fight Stick
    .{ .vendor = 0x16c0, .product = 0x05e1, .version = 0x0110, .name_crc = 0x82d5, .layout = 183 },
    .{ .vendor = 0x1740, .product = 0x057f, .version = 0x0101, .layout = 184 }, // Raphnet GC and N64 Adapter
    .{ .vendor = 0x1781, .product = 0x0a99, .version = 0x0101, .layout = 144 }, // Retronic Adapter
    .{ .vendor = 0x187c, .product = 0x0600, .version = 0x0110, .layout = 185 }, // Alienware Dual Compatible Game P
    .{ .vendor = 0x18d1, .product = 0x9400, .version = 0x0111, .layout = 180 }, // Google Stadia Controller
    .{ .vendor = 0x18d1, .product = 0x9400, .version = 0x0100, .layout = 180, .bus = 5 }, // Google Stadia Controller
    .{ .vendor = 0x1915, .product = 0x0040, .version = 0x0001, .layout = 186, .bus = 5 }, // Flydigi Vader 2
    .{ .vendor = 0x1915, .product = 0x7856, .version = 0x0110, .layout = 187 }, // Uniplay U6
    .{ .vendor = 0x1949, .product = 0x0402, .layout = 19, .bus = 5 }, // Ipega PG-9087S
    .{ .vendor = 0x1949, .product = 0x0402, .version = 0x0021, .layout = 188, .bus = 5 }, // Amazon Fire Game Controller
    .{ .vendor = 0x1949, .product = 0x0402, .version = 0x011b, .layout = 187, .bus = 5 }, // Ipega PG 9069
    .{ .vendor = 0x1949, .product = 0x0402, .version = 0x011b, .name_crc = 0x8283, .layout = 189, .bus = 5 },
    .{ .vendor = 0x1949, .product = 0x0403, .version = 0x011b, .layout = 19, .bus = 5 }, // Ipega PG9099
    .{ .vendor = 0x1949, .product = 0x0419, .version = 0x0111, .layout = 190 }, // Amazon Luna Controller
    .{ .vendor = 0x1a34, .product = 0x0809, .version = 0x0110, .layout = 14 }, // SL-6566
    .{ .vendor = 0x1a34, .product = 0x0836, .version = 0x0111, .layout = 17 }, // PS3 Controller
    .{ .vendor = 0x1a34, .product = 0xf705, .version = 0x0110, .layout = 191 }, // GameCube {HuiJia USB box}
    .{ .vendor = 0x1bad, .product = 0xf016, .version = 0x0490, .layout = 25 }, // Mad Catz Xbox 360 Controller
    .{ .vendor = 0x1bad, .product = 0xf02e, .version = 0x0490, .layout = 192 }, // Mad Catz Fightpad SFxT
    .{ .vendor = 0x1bad, .product = 0xf038, .version = 0x0490, .layout = 193 }, // Street Fighter IV Fightstick TE
    .{ .vendor = 0x1bad, .product = 0xf501, .version = 0x0533, .layout = 25 }, // Hori Pad EX Turbo 2
    .{ .vendor = 0x1bad, .product = 0xf503, .version = 0x0533, .layout = 194 }, // Hori Fightstick VX
    .{ .vendor = 0x1bad, .product = 0xf904, .version = 0x0100, .layout = 192 }, // PDP Xbox 360 Versus Fighting
    .{ .vendor = 0x1c59, .product = 0x0024, .version = 0x0110, .layout = 195 }, // THEC64 Joystick
    .{ .vendor = 0x1c59, .product = 0x0026, .version = 0x0110, .layout = 196 }, // THEGamepad
    .{ .vendor = 0x1d57, .product = 0x0020, .version = 0x0110, .layout = 197 }, // Tomee SNES Adapter
    .{ .vendor = 0x1d5a, .product = 0x1802, .version = 0x0003, .layout = 31, .bus = 5 }, // Nokia GC 5000
    .{ .vendor = 0x1d79, .product = 0x0301, .version = 0x0110, .layout = 198 }, // Dual Box Wii Classic Adapter
    .{ .vendor = 0x1dd8, .product = 0x000b, .version = 0x0110, .layout = 199 }, // Buffalo BSGP1601
    .{ .vendor = 0x1dd8, .product = 0x000e, .version = 0x0110, .layout = 200 }, // Savior
    .{ .vendor = 0x1eaf, .product = 0x0024, .version = 0x0110, .layout = 201 }, // Clockwork Pi DevTerm
    .{ .vendor = 0x1f4f, .product = 0x0008, .version = 0x0111, .layout = 21 }, // NeoGeo PS3
    .{ .vendor = 0x2002, .product = 0x9000, .version = 0x0111, .layout = 170, .has_nintendo_letters = true },
    .{ .vendor = 0x20bc, .product = 0x1264, .version = 0x0111, .layout = 202 }, // Betop Controller
    .{ .vendor = 0x20bc, .product = 0x504d, .version = 0x0111, .layout = 203 }, // Beitong A1T2 BFM
    .{ .vendor = 0x20bc, .product = 0x5500, .version = 0x0110, .layout = 19 }, // ShanWan Gamepad
    .{ .vendor = 0x20bc, .product = 0x5500, .version = 0x0111, .layout = 187 }, // GameSir G3w
    .{ .vendor = 0x20bc, .product = 0x5500, .version = 0x0001, .layout = 203, .bus = 5 }, // Betop AX1 BFM
    .{ .vendor = 0x20bc, .product = 0x5656, .version = 0x0111, .layout = 17 }, // GameSir T4w
    .{ .vendor = 0x20d6, .product = 0x0dad, .version = 0x0001, .layout = 204, .bus = 5 }, // Moga Pro
    .{ .vendor = 0x20d6, .product = 0x2002, .version = 0x0101, .layout = 205 }, // PowerA Xbox One Controller
    .{ .vendor = 0x20d6, .product = 0x2005, .version = 0x0150, .layout = 25 }, // PowerA Xbox Series Controller
    .{ .vendor = 0x20d6, .product = 0x200b, .version = 0x0101, .layout = 25 }, // PowerA Xbox Series Controller
    .{ .vendor = 0x20d6, .product = 0x200f, .version = 0x0101, .layout = 206 }, // PowerA Xbox Series Controller
    .{ .vendor = 0x20d6, .product = 0x2065, .version = 0x0102, .layout = 25 }, // PowerA Xbox Series Controller
    .{ .vendor = 0x20d6, .product = 0x2802, .version = 0x0101, .layout = 25 }, // PowerA Xbox One Controller
    .{ .vendor = 0x20d6, .product = 0x4001, .version = 0x0101, .layout = 207 }, // PowerA Fusion Pro 2 Controller
    .{ .vendor = 0x20d6, .product = 0x4002, .version = 0x0101, .layout = 207 }, // PowerA Xbox One Spectra Infinity
    .{ .vendor = 0x20d6, .product = 0x4005, .version = 0x0101, .layout = 25 }, // PowerA Advantage Xbox Series Con
    .{ .vendor = 0x20d6, .product = 0x6271, .version = 0x0001, .layout = 208, .bus = 5 }, // Moga Pro 2
    .{ .vendor = 0x20d6, .product = 0x792a, .version = 0x0111, .layout = 18 }, // BDA PS4 Fightpad
    .{ .vendor = 0x20d6, .product = 0x89e5, .version = 0x0001, .layout = 208, .bus = 5 }, // Moga 2
    .{ .vendor = 0x20d6, .product = 0xa710, .version = 0x0111, .layout = 15 }, // Mayflash Magic NS
    .{ .vendor = 0x20d6, .product = 0xa711, .version = 0x0111, .layout = 17 }, // PowerA Wired GameCube Controller
    .{ .vendor = 0x20d6, .product = 0xa712, .version = 0x0111, .layout = 17 }, // PowerA Fusion Nintendo Switch Fi
    .{ .vendor = 0x20d6, .product = 0xa713, .version = 0x0111, .layout = 17, .has_nintendo_letters = true },
    .{ .vendor = 0x20d6, .product = 0xa714, .version = 0x0111, .layout = 17 }, // PowerA Spectra Nintendo Switch C
    .{ .vendor = 0x20d6, .product = 0xca6d, .version = 0x0111, .layout = 17 }, // PowerA Pro Ex
    .{ .vendor = 0x20e8, .product = 0x5860, .version = 0x0101, .layout = 151 }, // Cideko AK08b
    .{ .vendor = 0x2185, .product = 0x0102, .version = 0x0110, .layout = 15 }, // FF GP1
    .{ .vendor = 0x22ba, .product = 0x0107, .version = 0x0101, .layout = 209 }, // Technology Innovation PlayStatio
    .{ .vendor = 0x22ba, .product = 0x1020, .version = 0x0101, .layout = 210 }, // Jess Technology USB Game Control
    .{ .vendor = 0x24c6, .product = 0x5300, .version = 0x0100, .layout = 25 }, // PowerA
    .{ .vendor = 0x24c6, .product = 0x531a, .version = 0x0100, .layout = 25 }, // PowerA Mini Pro Ex
    .{ .vendor = 0x24c6, .product = 0x541a, .version = 0x0101, .layout = 25 }, // PowerA Xbox One Mini Controller
    .{ .vendor = 0x24c6, .product = 0x543a, .version = 0x0101, .layout = 25 }, // PowerA 1428124-01
    .{ .vendor = 0x24c6, .product = 0x581a, .version = 0x0101, .layout = 25 }, // PowerA Xbox One Controller
    .{ .vendor = 0x24c6, .product = 0x5b02, .version = 0x0202, .layout = 25 }, // Thrustmaster GPX
    .{ .vendor = 0x24c6, .product = 0x5d04, .version = 0x0124, .layout = 25 }, // Razer Sabertooth
    .{ .vendor = 0x24c6, .product = 0x5d04, .version = 0x0125, .layout = 25 }, // Razer Sabertooth
    .{ .vendor = 0x24c6, .product = 0x891a, .version = 0x0100, .layout = 31, .bus = 5 }, // MOGA XP5-X Plus
    .{ .vendor = 0x24c6, .product = 0x891b, .version = 0x0111, .layout = 31 }, // BDA MOGA XP5-X Plus
    .{ .vendor = 0x24c6, .product = 0x892a, .version = 0x0100, .layout = 211, .bus = 5 }, // MOGA XP5-A Plus
    .{ .vendor = 0x24c6, .product = 0x892b, .version = 0x0111, .layout = 31 }, // MOGA XP5-A Plus
    .{ .vendor = 0x24c6, .product = 0xfafe, .version = 0x0100, .layout = 25 }, // Rock Candy Xbox 360 Controller
    .{ .vendor = 0x2563, .product = 0x0523, .version = 0x0110, .layout = 151 }, // ShanWan USB Gamepad
    .{ .vendor = 0x2563, .product = 0x0526, .version = 0x0110, .layout = 31 }, // ShanWan Gamepad
    .{ .vendor = 0x2563, .product = 0x0527, .version = 0x0110, .layout = 212 }, // ShanWan Gamepad
    .{ .vendor = 0x2563, .product = 0x0575, .version = 0x0110, .layout = 100 }, // SHANWAN PS3/PC Gamepad
    .{ .vendor = 0x2563, .product = 0x0575, .version = 0x0111, .layout = 100 }, // Ipega PG 9099
    .{ .vendor = 0x2563, .product = 0x0578, .version = 0x0111, .layout = 213 }, // Retro Fighters D6
    .{ .vendor = 0x2563, .product = 0x057a, .version = 0x0201, .layout = 100 }, // Cosmic Byte Ares Controller
    .{ .vendor = 0x2563, .product = 0x0676, .layout = 212, .bus = 5 }, // ShanWan Gamepad
    .{ .vendor = 0x25f0, .product = 0x83c1, .version = 0x0110, .layout = 17 }, // Goodbetterbest Ltd USB Controlle
    .{ .vendor = 0x25f0, .product = 0x83c2, .version = 0x0110, .layout = 17 }, // Gioteck VX2 PS3 Controller
    .{ .vendor = 0x25f0, .product = 0x83c3, .version = 0x0110, .layout = 151 }, // GT VX2
    .{ .vendor = 0x25f0, .product = 0xc121, .version = 0x0110, .layout = 151 }, // ShanWan Gioteck PS3 Wired Contro
    .{ .vendor = 0x2717, .product = 0x3144, .version = 0x0129, .layout = 214, .bus = 5 }, // XiaoMi Game Controller
    .{ .vendor = 0x27f8, .product = 0x0bbf, .version = 0x0111, .layout = 31 }, // Razer Kishi
    .{ .vendor = 0x2810, .product = 0x0009, .version = 0x0100, .layout = 215, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2820, .product = 0x0009, .version = 0x0100, .layout = 97, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2836, .product = 0x0001, .version = 0x0102, .layout = 216, .bus = 5 }, // OUYA Game Controller
    .{ .vendor = 0x2836, .product = 0x0001, .version = 0x0103, .layout = 216, .bus = 5 }, // OUYA Game Controller
    .{ .vendor = 0x2836, .product = 0x0001, .version = 0x0104, .layout = 217, .bus = 5 }, // OUYA Controller
    .{ .vendor = 0x289b, .product = 0x0003, .version = 0x0101, .layout = 218 }, // raphnet.net 4nes4snes v1.5
    .{ .vendor = 0x289b, .product = 0x0032, .version = 0x0101, .layout = 219 }, // Raphnet GC and N64 Adapter
    .{ .vendor = 0x289b, .product = 0x003c, .version = 0x0101, .layout = 220 }, // Raphnet N64 Adapter
    .{ .vendor = 0x289b, .product = 0x0042, .version = 0x0101, .layout = 221 }, // Raphnet Dual NES Adapter
    .{ .vendor = 0x289b, .product = 0x0060, .version = 0x0101, .layout = 219 }, // Raphnet GC and N64 Adapter
    .{ .vendor = 0x289b, .product = 0x0061, .version = 0x0101, .layout = 220 }, // Raphnet N64 Adapter
    .{ .vendor = 0x289b, .product = 0x0063, .version = 0x0101, .layout = 220 }, // Raphnet N64 Adapter
    .{ .vendor = 0x289b, .product = 0x0064, .version = 0x0101, .layout = 220 }, // Raphnet N64 Adapter
    .{ .vendor = 0x289b, .product = 0x0065, .layout = 219 }, // Raphnet GameCube Adapter
    .{ .vendor = 0x289b, .product = 0x0065, .version = 0x0101, .layout = 219 }, // Raphnet GameCube Adapter
    .{ .vendor = 0x289b, .product = 0x0080, .version = 0x0101, .layout = 222 }, // Raphnet Wii Classic Adapter V3
    .{ .vendor = 0x289b, .product = 0x0080, .version = 0x0220, .layout = 222 }, // raphnet technologies 1-player WU
    .{ .vendor = 0x28de, .product = 0x1102, .version = 0x0001, .layout = 223 }, // Steam Controller
    .{ .vendor = 0x28de, .product = 0x1102, .version = 0x0111, .layout = 224 }, // Steam Controller
    .{ .vendor = 0x28de, .product = 0x1105, .version = 0x0001, .layout = 223, .bus = 5 }, // Steam Controller
    .{ .vendor = 0x28de, .product = 0x1106, .version = 0x0001, .layout = 223, .bus = 5 }, // Steam Controller
    .{ .vendor = 0x28de, .product = 0x1142, .version = 0x0001, .layout = 223 }, // Steam Controller
    .{ .vendor = 0x28de, .product = 0x1142, .version = 0x0111, .layout = 224 }, // Steam Controller
    .{ .vendor = 0x28de, .product = 0x11fc, .version = 0x0001, .layout = 225 }, // Steam Controller
    .{ .vendor = 0x28de, .product = 0x11ff, .version = 0x0001, .layout = 25 }, // Steam Virtual Gamepad
    .{ .vendor = 0x28de, .product = 0x1201, .version = 0x0001, .layout = 223 }, // Steam Controller
    .{ .vendor = 0x28de, .product = 0x1201, .version = 0x0111, .layout = 224 }, // Steam Controller
    .{ .vendor = 0x28de, .product = 0x1202, .version = 0x0001, .layout = 223, .bus = 5 }, // Steam Controller
    .{ .vendor = 0x28de, .product = 0x1205, .version = 0x0100, .layout = 162 }, // Steam Deck Controller
    .{ .vendor = 0x28de, .product = 0x1205, .version = 0x0110, .layout = 226 }, // Valve Steam Deck
    .{ .vendor = 0x28de, .product = 0x1205, .version = 0x0111, .layout = 226 }, // Steam Deck
    .{ .vendor = 0x294b, .product = 0x3004, .version = 0x0011, .layout = 25 }, // Snakebyte Xbox Series Controller
    .{ .vendor = 0x2c22, .product = 0x2000, .version = 0x0111, .layout = 227 }, // Qanba Drone Arcade Joystick (PS4
    .{ .vendor = 0x2c22, .product = 0x2010, .version = 0x0111, .layout = 138 }, // Qanba Drone 2 Arcade Joystick (P
    .{ .vendor = 0x2c22, .product = 0x2012, .version = 0x0111, .layout = 228 }, // Qanba Drone 2 Arcade Joystick (P
    .{ .vendor = 0x2c22, .product = 0x2300, .version = 0x0111, .layout = 18 }, // Qanba Obsidian Arcade Joystick (
    .{ .vendor = 0x2c22, .product = 0x2302, .version = 0x0111, .layout = 17 }, // Qanba Obsidian Arcade Joystick (
    .{ .vendor = 0x2c22, .product = 0x2500, .version = 0x0111, .layout = 18 }, // Qanba Dragon Arcade Joystick (PS
    .{ .vendor = 0x2c22, .product = 0x2502, .version = 0x0111, .layout = 17 }, // Qanba Dragon Arcade Joystick (PS
    .{ .vendor = 0x2dc8, .product = 0x0651, .version = 0x0100, .layout = 229, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x1003, .version = 0x0111, .layout = 230 }, // 8BitDo NES30
    .{ .vendor = 0x2dc8, .product = 0x1080, .version = 0x0100, .layout = 230, .bus = 5 }, // 8BitDo NES30
    .{ .vendor = 0x2dc8, .product = 0x2000, .layout = 25 }, // 8BitDo Pro 2 for Xbox
    .{ .vendor = 0x2dc8, .product = 0x2000, .version = 0x0106, .layout = 25, .bus = 6 }, // 8BitDo Pro 2 for Xbox
    .{ .vendor = 0x2dc8, .product = 0x2003, .version = 0x0107, .layout = 25, .bus = 6 },
    .{ .vendor = 0x2dc8, .product = 0x200a, .version = 0x0200, .layout = 231 }, // 8BitDo M30 Xbox
    .{ .vendor = 0x2dc8, .product = 0x2101, .version = 0x0111, .layout = 31 }, // 8BitDo Xbox One SN30 Pro
    .{ .vendor = 0x2dc8, .product = 0x2101, .version = 0x0100, .layout = 31, .bus = 5 }, // 8BitDo Xbox One SN30 Pro
    .{ .vendor = 0x2dc8, .product = 0x2830, .version = 0x0100, .layout = 215, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x2862, .version = 0x0100, .layout = 215, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x2865, .version = 0x0100, .layout = 232, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x2869, .version = 0x0111, .layout = 233 }, // 8BitDo N64
    .{ .vendor = 0x2dc8, .product = 0x2869, .version = 0x0100, .layout = 233, .bus = 5 }, // 8BitDo N64
    .{ .vendor = 0x2dc8, .product = 0x286a, .version = 0x0100, .layout = 234, .bus = 5 }, // 8BitDo GameCube
    .{ .vendor = 0x2dc8, .product = 0x3010, .version = 0x0111, .layout = 235 }, // 8BitDo Pro 2
    .{ .vendor = 0x2dc8, .product = 0x3011, .version = 0x0111, .layout = 31 }, // 8BitDo Ultimate Wired Controller
    .{ .vendor = 0x2dc8, .product = 0x3012, .version = 0x0111, .layout = 31 }, // 8BitDo Ultimate
    .{ .vendor = 0x2dc8, .product = 0x3012, .version = 0x0100, .layout = 31, .bus = 5 }, // 8BitDo Ultimate
    .{ .vendor = 0x2dc8, .product = 0x3013, .version = 0x0111, .layout = 31 }, // 8BitDo Ultimate Wireless Control
    .{ .vendor = 0x2dc8, .product = 0x3015, .version = 0x0111, .layout = 31 }, // 8BitDo Ultimate C
    .{ .vendor = 0x2dc8, .product = 0x3016, .version = 0x0111, .layout = 31 }, // 8BitDo Ultimate C
    .{ .vendor = 0x2dc8, .product = 0x3017, .version = 0x0111, .layout = 31 }, // 8BitDo Ultimate C
    .{ .vendor = 0x2dc8, .product = 0x3019, .version = 0x0111, .layout = 236 }, // 8BitDo 64 Bluetooth Controller
    .{ .vendor = 0x2dc8, .product = 0x3019, .version = 0x0001, .layout = 236, .bus = 5 },
    .{ .vendor = 0x2dc8, .product = 0x301b, .version = 0x0001, .layout = 31, .bus = 5 }, // 8BitDo Ultimate 2C Wireless
    .{ .vendor = 0x2dc8, .product = 0x301d, .version = 0x0111, .layout = 31 }, // 8BitDo Ultimate 2C
    .{ .vendor = 0x2dc8, .product = 0x3100, .version = 0x0111, .layout = 215 }, // 8Bitdo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3101, .version = 0x0111, .layout = 237 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3102, .version = 0x0111, .layout = 237 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3103, .version = 0x0111, .layout = 237 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3104, .version = 0x0111, .layout = 237 }, // 8BitDo Receiver
    .{ .vendor = 0x2dc8, .product = 0x3106, .version = 0x0100, .layout = 25 }, // 8BitDo Adapter 2
    .{ .vendor = 0x2dc8, .product = 0x3106, .version = 0x0110, .layout = 25 }, // 8BitDo Ultimate
    .{ .vendor = 0x2dc8, .product = 0x3106, .version = 0x0114, .layout = 25 }, // 8BitDo Ultimate
    .{ .vendor = 0x2dc8, .product = 0x310a, .version = 0x0114, .layout = 25 }, // 8BitDo Ultimate 2C
    .{ .vendor = 0x2dc8, .product = 0x310b, .version = 0x0114, .layout = 25 }, // 8BitDo Ultimate 2
    .{ .vendor = 0x2dc8, .product = 0x3230, .version = 0x0100, .layout = 215, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x3810, .version = 0x0100, .layout = 238, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x3820, .version = 0x0100, .layout = 232, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x5006, .version = 0x0111, .layout = 239 }, // 8BitDo M30
    .{ .vendor = 0x2dc8, .product = 0x5101, .version = 0x0100, .layout = 240 }, // 8BitDo M30
    .{ .vendor = 0x2dc8, .product = 0x5103, .version = 0x0100, .layout = 241, .bus = 5 }, // 8BitDo SN30
    .{ .vendor = 0x2dc8, .product = 0x5104, .version = 0x0100, .layout = 242 }, // 8BitDo N30
    .{ .vendor = 0x2dc8, .product = 0x5107, .version = 0x0100, .layout = 243 }, // 8BitDo P30
    .{ .vendor = 0x2dc8, .product = 0x5108, .version = 0x0100, .layout = 243, .bus = 5 }, // 8BitDo P30
    .{ .vendor = 0x2dc8, .product = 0x5109, .version = 0x0100, .layout = 242 }, // 8BitDo Dogbone
    .{ .vendor = 0x2dc8, .product = 0x5111, .version = 0x0111, .layout = 244 }, // 8BitDo Lite SE
    .{ .vendor = 0x2dc8, .product = 0x5111, .version = 0x0100, .layout = 244, .bus = 5 }, // 8BitDo Lite SE
    .{ .vendor = 0x2dc8, .product = 0x5112, .version = 0x0111, .layout = 235 }, // 8BitDo Lite 2
    .{ .vendor = 0x2dc8, .product = 0x5112, .version = 0x0100, .layout = 235, .bus = 5 }, // 8BitDo Lite 2
    .{ .vendor = 0x2dc8, .product = 0x6000, .version = 0x0111, .layout = 244 }, // 8BitDo SF30 Pro
    .{ .vendor = 0x2dc8, .product = 0x6000, .version = 0x0100, .layout = 170, .bus = 5 }, // 8BitDo SF30 Pro
    .{ .vendor = 0x2dc8, .product = 0x6001, .layout = 245 }, // 8BitDo SN30 Pro
    .{ .vendor = 0x2dc8, .product = 0x6001, .version = 0x0111, .layout = 170 }, // 8BitDo SN30 Pro
    .{ .vendor = 0x2dc8, .product = 0x6002, .version = 0x0111, .layout = 237, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6006, .version = 0x0111, .layout = 235, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6006, .version = 0x0100, .layout = 235, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6007, .version = 0x0111, .layout = 238 }, // 8BitDo Ultimate
    .{ .vendor = 0x2dc8, .product = 0x6009, .version = 0x0111, .layout = 235, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6012, .version = 0x0111, .layout = 31 }, // 8BitDo Ultimate 2
    .{ .vendor = 0x2dc8, .product = 0x6012, .version = 0x0001, .layout = 31, .bus = 5 }, // 8BitDo Ultimate 2
    .{ .vendor = 0x2dc8, .product = 0x6100, .version = 0x0100, .layout = 232, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6101, .layout = 245 }, // 8BitDo SN30 Pro
    .{ .vendor = 0x2dc8, .product = 0x6101, .version = 0x0100, .layout = 237, .bus = 5 }, // 8BitDo SN30 Pro
    .{ .vendor = 0x2dc8, .product = 0x6102, .version = 0x0100, .layout = 237, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x6728, .version = 0x0100, .layout = 246 }, // 8BitDo S30
    .{ .vendor = 0x2dc8, .product = 0x9000, .version = 0x0111, .layout = 247, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x9001, .version = 0x0111, .layout = 247, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x9012, .version = 0x0111, .layout = 215, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x9015, .version = 0x0111, .layout = 248, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x9018, .version = 0x0111, .layout = 215, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x9020, .version = 0x0111, .layout = 249 }, // 8BitDo Micro
    .{ .vendor = 0x2dc8, .product = 0x9020, .version = 0x0100, .layout = 250, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x2dc8, .product = 0x9025, .version = 0x0001, .layout = 251, .bus = 5 }, // 8BitDo NEOGEO
    .{ .vendor = 0x2dc8, .product = 0xab21, .version = 0x0110, .layout = 98 }, // 8BitDo SFC30
    .{ .vendor = 0x2e24, .product = 0x0bff, .version = 0x0111, .layout = 252 }, // Hyperkin N64 Adapter
    .{ .vendor = 0x2e24, .product = 0x1688, .version = 0x0101, .layout = 25 }, // Hyperkin X91
    .{ .vendor = 0x2e24, .product = 0x200b, .version = 0x0001, .layout = 253, .bus = 5 },
    .{ .vendor = 0x2e24, .product = 0x386a, .version = 0x0110, .layout = 254 }, // Hyperkin Trooper 2
    .{ .vendor = 0x2e8a, .product = 0x10d9, .version = 0x0111, .layout = 61 }, // icedragon.io STAC2 Dance Pad
    .{ .vendor = 0x2e8a, .product = 0x10dd, .version = 0x0111, .layout = 255 }, // Hand Held Legend GC Ultimate
    .{ .vendor = 0x2e8a, .product = 0x10df, .version = 0x0111, .layout = 256 }, // Hand Held Legend ProGCC
    .{ .vendor = 0x2e8a, .product = 0x10e9, .version = 0x0111, .layout = 257 }, // icedragon.io STAC2 Dance Pad
    .{ .vendor = 0x2e95, .product = 0x434b, .version = 0x0111, .layout = 258 }, // Scuf Envision
    .{ .vendor = 0x2e95, .product = 0x434d, .version = 0x0111, .layout = 258 }, // Scuf Envision
    .{ .vendor = 0x2e95, .product = 0x434e, .version = 0x0111, .layout = 258 }, // Scuf Envision
    .{ .vendor = 0x2f24, .product = 0x002d, .version = 0x0111, .layout = 100 }, // JYS Adapter
    .{ .vendor = 0x2f24, .product = 0x0073, .version = 0x0111, .layout = 259 }, // Mayflash Magic NS
    .{ .vendor = 0x2f24, .product = 0x008a, .version = 0x0111, .layout = 259 }, // JYS Adapter
    .{ .vendor = 0x2f24, .product = 0x0091, .version = 0x0100, .layout = 25 }, // EasySMX ESM-9101
    .{ .vendor = 0x2f24, .product = 0x00f7, .version = 0x0101, .layout = 25 }, // Mayflash Magic S Pro
    .{ .vendor = 0x3250, .product = 0x1001, .layout = 260 }, // Atari Classic Controller
    .{ .vendor = 0x3250, .product = 0x1001, .version = 0x0111, .layout = 261 }, // Atari VCS Classic Controller
    .{ .vendor = 0x3250, .product = 0x1001, .layout = 260, .bus = 5 }, // Atari Classic Controller
    .{ .vendor = 0x3250, .product = 0x1001, .version = 0x0144, .layout = 261, .bus = 5 },
    .{ .vendor = 0x3250, .product = 0x1001, .version = 0x0146, .layout = 261, .bus = 5 },
    .{ .vendor = 0x3250, .product = 0x1002, .layout = 262 }, // Atari Game Controller
    .{ .vendor = 0x3250, .product = 0x1002, .version = 0x0111, .layout = 263 }, // Atari VCS Modern Controller
    .{ .vendor = 0x3250, .product = 0x1002, .layout = 263, .bus = 5 }, // Atari Game Controller
    .{ .vendor = 0x3250, .product = 0x1002, .version = 0x0145, .layout = 263, .bus = 5 }, // Atari VCS Modern Controller
    .{ .vendor = 0x3250, .product = 0x1002, .version = 0x0146, .layout = 263, .bus = 5 }, // Atari VCS Modern Controller
    .{ .vendor = 0x3250, .product = 0x1002, .version = 0x0147, .layout = 264, .bus = 5 }, // Atari VCS Modern Controller
    .{ .vendor = 0x3285, .product = 0x0305, .version = 0x0100, .layout = 31, .bus = 5 }, // Nacon MGX Pro
    .{ .vendor = 0x3285, .product = 0x0607, .version = 0x0112, .layout = 25 }, // Nacon GC100
    .{ .vendor = 0x3285, .product = 0x0c03, .version = 0x0111, .layout = 100 }, // Nacon GC100
    .{ .vendor = 0x3285, .product = 0x0d16, .version = 0x0111, .layout = 18 }, // Nacon Revolution 5 Pro
    .{ .vendor = 0x3285, .product = 0x0d17, .version = 0x0111, .layout = 18 }, // Nacon Revolution 5 Pro
    .{ .vendor = 0x3285, .product = 0x0d18, .version = 0x0111, .layout = 18 }, // Nacon Revolution 5 Pro
    .{ .vendor = 0x3285, .product = 0x0d19, .version = 0x0111, .layout = 18 }, // Nacon Revolution 5 Pro
    .{ .vendor = 0x3507, .product = 0x0004, .version = 0x0111, .layout = 139 }, // ZENAIM ARCADE CONTROLLER
    .{ .vendor = 0x3537, .product = 0x1004, .version = 0x0144, .layout = 25 }, // GameSir T4 Kaleid
    .{ .vendor = 0x3537, .product = 0x1007, .version = 0x0110, .layout = 31 }, // Anbernic RG P01
    .{ .vendor = 0x3537, .product = 0x100b, .version = 0x0119, .layout = 25 }, // GameSir Cyclone 2
    .{ .vendor = 0x3537, .product = 0x1046, .version = 0x0001, .layout = 31, .bus = 5 }, // Anbernic RG P01
    .{ .vendor = 0x3537, .product = 0x1058, .version = 0x0201, .layout = 31 }, // GameSir K1
    .{ .vendor = 0x3537, .product = 0x1094, .version = 0x0110, .layout = 31 }, // GameSir Tegenaria Lite
    .{ .vendor = 0x3537, .product = 0x1097, .version = 0x0201, .layout = 31 }, // GameSir-K1 FLUX
    .{ .vendor = 0x358a, .product = 0x0102, .version = 0x0111, .layout = 31 }, // Backbone One
    .{ .vendor = 0x358a, .product = 0x0202, .version = 0x0111, .layout = 31 }, // Backbone One
    .{ .vendor = 0x358a, .product = 0x0203, .version = 0x0111, .layout = 31 }, // Backbone One
    .{ .vendor = 0x358a, .product = 0x0204, .version = 0x0111, .layout = 31 }, // Backbone One
    .{ .vendor = 0x3820, .product = 0x0009, .version = 0x0100, .layout = 170, .bus = 5, .has_nintendo_letters = true },
    .{ .vendor = 0x4131, .product = 0x3519, .version = 0x0100, .layout = 265 }, // LeadJoy Xeno Plus
    .{ .vendor = 0x484b, .product = 0x1000, .version = 0x0100, .layout = 266, .bus = 25 }, // GO-Advance Controller
    .{ .vendor = 0x484b, .product = 0x1000, .version = 0x0101, .layout = 267, .bus = 25 }, // GO-Advance Controller
    .{ .vendor = 0x484b, .product = 0x1100, .version = 0x0100, .layout = 268, .bus = 25 }, // GO-Super Gamepad
    .{ .vendor = 0x484b, .product = 0x1101, .version = 0x0100, .layout = 269, .bus = 25 }, // RetroGame Joypad
    .{ .vendor = 0x62dd, .product = 0xa715, .version = 0x0111, .layout = 17 }, // PowerA Fusion Nintendo Switch Ar
    .{ .vendor = 0x62dd, .product = 0xa716, .layout = 17 }, // PowerA Fusion Pro Nintendo Switc
    .{ .vendor = 0x6666, .product = 0x0667, .version = 0x0100, .layout = 270 }, // boom PSX to PC Converter
    .{ .vendor = 0x6666, .product = 0x8804, .version = 0x0100, .layout = 271 }, // Super Joy Box 5 Pro
    .{ .vendor = 0x7545, .product = 0x0104, .version = 0x0111, .layout = 18 }, // SZMY Power DS4 Controller
    .{ .vendor = 0x7545, .product = 0x1122, .version = 0x0110, .layout = 17 }, // SZMY-POWER PC Gamepad
    .{ .vendor = 0x8000, .product = 0x1002, .version = 0x0111, .layout = 54 }, // 8BitDo NES30
    .{ .vendor = 0x8555, .product = 0x061b, .version = 0x0110, .layout = 19 }, // GameSir G4 Pro
    .{ .vendor = 0xdead, .product = 0xbeef, .version = 0x0102, .layout = 25, .bus = 6 }, // Hidromancer Game Controller
    .{ .vendor = 0xf000, .product = 0x0003, .version = 0x0100, .layout = 272 }, // RetroPad
    .{ .vendor = 0xf000, .product = 0x00f1, .version = 0x0100, .layout = 272 }, // Super RetroPort
    .{ .vendor = 0xfade, .product = 0xc001, .layout = 25 }, // Flydigi Vader 5 Pro
    .{ .vendor = 0xffff, .product = 0xffff, .version = 0x0100, .layout = 43 }, // Chinese-made Xbox Controller
};

pub const linux: Table = .{ .pads = &linux_pads, .layouts = &linux_layouts };

pub const makes = [_]Make{
    .{ .vendor = 0x0079, .product = 0x181a, .kind = .playstation_3 },
    .{ .vendor = 0x044f, .product = 0xb315, .kind = .playstation_3 },
    .{ .vendor = 0x044f, .product = 0xd007, .kind = .playstation_3 },
    .{ .vendor = 0x046d, .product = 0xcad1, .kind = .playstation_3 },
    .{ .vendor = 0x054c, .product = 0x0268, .kind = .playstation_3 },
    .{ .vendor = 0x056e, .product = 0x200f, .kind = .playstation_3 },
    .{ .vendor = 0x056e, .product = 0x2013, .kind = .playstation_3 },
    .{ .vendor = 0x05b8, .product = 0x1004, .kind = .playstation_3 },
    .{ .vendor = 0x05b8, .product = 0x1006, .kind = .playstation_3 },
    .{ .vendor = 0x06a3, .product = 0xf622, .kind = .playstation_3 },
    .{ .vendor = 0x0738, .product = 0x3180, .kind = .playstation_3 },
    .{ .vendor = 0x0738, .product = 0x3250, .kind = .playstation_3 },
    .{ .vendor = 0x0738, .product = 0x3481, .kind = .playstation_3 },
    .{ .vendor = 0x0738, .product = 0x8180, .kind = .playstation_3 },
    .{ .vendor = 0x0738, .product = 0x8838, .kind = .playstation_3 },
    .{ .vendor = 0x0810, .product = 0x0001, .kind = .playstation_3 },
    .{ .vendor = 0x0810, .product = 0x0003, .kind = .playstation_3 },
    .{ .vendor = 0x0925, .product = 0x0005, .kind = .playstation_3 },
    .{ .vendor = 0x0925, .product = 0x8866, .kind = .playstation_3 },
    .{ .vendor = 0x0925, .product = 0x8888, .kind = .playstation_3 },
    .{ .vendor = 0x0e6f, .product = 0x0109, .kind = .playstation_3 },
    .{ .vendor = 0x0e6f, .product = 0x011e, .kind = .playstation_3 },
    .{ .vendor = 0x0e6f, .product = 0x0128, .kind = .playstation_3 },
    .{ .vendor = 0x0e6f, .product = 0x0214, .kind = .playstation_3 },
    .{ .vendor = 0x0e6f, .product = 0x1314, .kind = .playstation_3 },
    .{ .vendor = 0x0e6f, .product = 0x6302, .kind = .playstation_3 },
    .{ .vendor = 0x0e8f, .product = 0x0008, .kind = .playstation_3 },
    .{ .vendor = 0x0e8f, .product = 0x3075, .kind = .playstation_3 },
    .{ .vendor = 0x0e8f, .product = 0x310d, .kind = .playstation_3 },
    .{ .vendor = 0x0f0d, .product = 0x0009, .kind = .playstation_3 },
    .{ .vendor = 0x0f0d, .product = 0x004d, .kind = .playstation_3 },
    .{ .vendor = 0x0f0d, .product = 0x005f, .kind = .playstation_3 },
    .{ .vendor = 0x0f0d, .product = 0x006a, .kind = .playstation_3 },
    .{ .vendor = 0x0f0d, .product = 0x006e, .kind = .playstation_3 },
    .{ .vendor = 0x0f0d, .product = 0x0085, .kind = .playstation_3 },
    .{ .vendor = 0x0f0d, .product = 0x0086, .kind = .playstation_3 },
    .{ .vendor = 0x0f0d, .product = 0x0088, .kind = .playstation_3 },
    .{ .vendor = 0x0f30, .product = 0x1100, .kind = .playstation_3 },
    .{ .vendor = 0x11ff, .product = 0x3331, .kind = .playstation_3 },
    .{ .vendor = 0x1345, .product = 0x1000, .kind = .playstation_3 },
    .{ .vendor = 0x1345, .product = 0x6005, .kind = .playstation_3 },
    .{ .vendor = 0x146b, .product = 0x5500, .kind = .playstation_3 },
    .{ .vendor = 0x1a34, .product = 0x0836, .kind = .playstation_3 },
    .{ .vendor = 0x20bc, .product = 0x5500, .kind = .playstation_3 },
    .{ .vendor = 0x20d6, .product = 0x576d, .kind = .playstation_3 },
    .{ .vendor = 0x20d6, .product = 0xca6d, .kind = .playstation_3 },
    .{ .vendor = 0x2563, .product = 0x0523, .kind = .playstation_3 },
    .{ .vendor = 0x2563, .product = 0x0575, .kind = .playstation_3 },
    .{ .vendor = 0x25f0, .product = 0x83c3, .kind = .playstation_3 },
    .{ .vendor = 0x25f0, .product = 0xc121, .kind = .playstation_3 },
    .{ .vendor = 0x2c22, .product = 0x2003, .kind = .playstation_3 },
    .{ .vendor = 0x2c22, .product = 0x2302, .kind = .playstation_3 },
    .{ .vendor = 0x2c22, .product = 0x2502, .kind = .playstation_3 },
    .{ .vendor = 0x8380, .product = 0x0003, .kind = .playstation_3 },
    .{ .vendor = 0x8888, .product = 0x0308, .kind = .playstation_3 },
    .{ .vendor = 0x0079, .product = 0x181b, .kind = .playstation_4 },
    .{ .vendor = 0x044f, .product = 0xd00e, .kind = .playstation_4 },
    .{ .vendor = 0x054c, .product = 0x05c4, .kind = .playstation_4 },
    .{ .vendor = 0x054c, .product = 0x05c5, .kind = .playstation_4 },
    .{ .vendor = 0x054c, .product = 0x09cc, .kind = .playstation_4 },
    .{ .vendor = 0x054c, .product = 0x0ba0, .kind = .playstation_4 },
    .{ .vendor = 0x0738, .product = 0x8250, .kind = .playstation_4 },
    .{ .vendor = 0x0738, .product = 0x8384, .kind = .playstation_4 },
    .{ .vendor = 0x0738, .product = 0x8480, .kind = .playstation_4 },
    .{ .vendor = 0x0738, .product = 0x8481, .kind = .playstation_4 },
    .{ .vendor = 0x0c12, .product = 0x0e10, .kind = .playstation_4 },
    .{ .vendor = 0x0c12, .product = 0x0e13, .kind = .playstation_4 },
    .{ .vendor = 0x0c12, .product = 0x0e15, .kind = .playstation_4 },
    .{ .vendor = 0x0c12, .product = 0x0e20, .kind = .playstation_4 },
    .{ .vendor = 0x0c12, .product = 0x0ef6, .kind = .playstation_4 },
    .{ .vendor = 0x0c12, .product = 0x1cf6, .kind = .playstation_4 },
    .{ .vendor = 0x0c12, .product = 0x1e10, .kind = .playstation_4 },
    .{ .vendor = 0x0c12, .product = 0x2e18, .kind = .playstation_4 },
    .{ .vendor = 0x0e6f, .product = 0x0203, .kind = .playstation_4 },
    .{ .vendor = 0x0e6f, .product = 0x0207, .kind = .playstation_4 },
    .{ .vendor = 0x0e6f, .product = 0x020a, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x0055, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x005e, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x0066, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x0084, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x0087, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x008a, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x009c, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x00a0, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x00ed, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x00ee, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x011c, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x0123, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x0162, .kind = .playstation_4 },
    .{ .vendor = 0x0f0d, .product = 0x0164, .kind = .playstation_4 },
    .{ .vendor = 0x11c0, .product = 0x4001, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0603, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0604, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0605, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0606, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0609, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0d01, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0d02, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0d06, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0d08, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0d09, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0d10, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x0d13, .kind = .playstation_4 },
    .{ .vendor = 0x146b, .product = 0x1103, .kind = .playstation_4 },
    .{ .vendor = 0x1532, .product = 0x0401, .kind = .playstation_4 },
    .{ .vendor = 0x1532, .product = 0x1000, .kind = .playstation_4 },
    .{ .vendor = 0x1532, .product = 0x1004, .kind = .playstation_4 },
    .{ .vendor = 0x1532, .product = 0x1007, .kind = .playstation_4 },
    .{ .vendor = 0x1532, .product = 0x1008, .kind = .playstation_4 },
    .{ .vendor = 0x1532, .product = 0x1009, .kind = .playstation_4 },
    .{ .vendor = 0x1532, .product = 0x100a, .kind = .playstation_4 },
    .{ .vendor = 0x1532, .product = 0x1100, .kind = .playstation_4 },
    .{ .vendor = 0x20d6, .product = 0x792a, .kind = .playstation_4 },
    .{ .vendor = 0x2c22, .product = 0x2000, .kind = .playstation_4 },
    .{ .vendor = 0x2c22, .product = 0x2300, .kind = .playstation_4 },
    .{ .vendor = 0x2c22, .product = 0x2303, .kind = .playstation_4 },
    .{ .vendor = 0x2c22, .product = 0x2500, .kind = .playstation_4 },
    .{ .vendor = 0x2c22, .product = 0x2503, .kind = .playstation_4 },
    .{ .vendor = 0x3285, .product = 0x0d16, .kind = .playstation_4 },
    .{ .vendor = 0x3285, .product = 0x0d17, .kind = .playstation_4 },
    .{ .vendor = 0x7545, .product = 0x0104, .kind = .playstation_4 },
    .{ .vendor = 0x9886, .product = 0x0024, .kind = .playstation_4 },
    .{ .vendor = 0x9886, .product = 0x0025, .kind = .playstation_4 },
    .{ .vendor = 0x054c, .product = 0x0ce6, .kind = .playstation_5 },
    .{ .vendor = 0x054c, .product = 0x0df2, .kind = .playstation_5 },
    .{ .vendor = 0x054c, .product = 0x0e5f, .kind = .playstation_5 },
    .{ .vendor = 0x0e6f, .product = 0x0209, .kind = .playstation_5 },
    .{ .vendor = 0x0f0d, .product = 0x0163, .kind = .playstation_5 },
    .{ .vendor = 0x0f0d, .product = 0x0184, .kind = .playstation_5 },
    .{ .vendor = 0x1532, .product = 0x100b, .kind = .playstation_5 },
    .{ .vendor = 0x1532, .product = 0x100c, .kind = .playstation_5 },
    .{ .vendor = 0x1532, .product = 0x1012, .kind = .playstation_5 },
    .{ .vendor = 0x1532, .product = 0x1024, .kind = .playstation_5 },
    .{ .vendor = 0x1532, .product = 0x1026, .kind = .playstation_5 },
    .{ .vendor = 0x3285, .product = 0x0d18, .kind = .playstation_5 },
    .{ .vendor = 0x3285, .product = 0x0d19, .kind = .playstation_5 },
    .{ .vendor = 0x358a, .product = 0x0104, .kind = .playstation_5 },
    .{ .vendor = 0x0079, .product = 0x18d4, .kind = .xbox_360 },
    .{ .vendor = 0x03eb, .product = 0xff02, .kind = .xbox_360 },
    .{ .vendor = 0x044f, .product = 0xb326, .kind = .xbox_360 },
    .{ .vendor = 0x045e, .product = 0x028e, .kind = .xbox_360 },
    .{ .vendor = 0x045e, .product = 0x028f, .kind = .xbox_360 },
    .{ .vendor = 0x045e, .product = 0x0291, .kind = .xbox_360 },
    .{ .vendor = 0x045e, .product = 0x02a0, .kind = .xbox_360 },
    .{ .vendor = 0x045e, .product = 0x02a1, .kind = .xbox_360 },
    .{ .vendor = 0x045e, .product = 0x02a9, .kind = .xbox_360 },
    .{ .vendor = 0x045e, .product = 0x0719, .kind = .xbox_360 },
    .{ .vendor = 0x046d, .product = 0xc21d, .kind = .xbox_360 },
    .{ .vendor = 0x046d, .product = 0xc21e, .kind = .xbox_360 },
    .{ .vendor = 0x046d, .product = 0xc21f, .kind = .xbox_360 },
    .{ .vendor = 0x046d, .product = 0xc242, .kind = .xbox_360 },
    .{ .vendor = 0x056e, .product = 0x2004, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0x4716, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0x4718, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0x4726, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0x4728, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0x4736, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0x4738, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0x4740, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0xb726, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0xbeef, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0xcb02, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0xcb03, .kind = .xbox_360 },
    .{ .vendor = 0x0738, .product = 0xf738, .kind = .xbox_360 },
    .{ .vendor = 0x0955, .product = 0x7210, .kind = .xbox_360 },
    .{ .vendor = 0x0955, .product = 0xb400, .kind = .xbox_360 },
    .{ .vendor = 0x0b05, .product = 0x1b4c, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0105, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0113, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x011f, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0125, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0127, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0131, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0133, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0143, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0147, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0201, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0213, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x021f, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0301, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0313, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0314, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0401, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0413, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0501, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0xf900, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x000a, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x000c, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x000d, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x0016, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x001b, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x008c, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x00db, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x011e, .kind = .xbox_360 },
    .{ .vendor = 0x1038, .product = 0x1430, .kind = .xbox_360 },
    .{ .vendor = 0x1038, .product = 0x1431, .kind = .xbox_360 },
    .{ .vendor = 0x1038, .product = 0xb360, .kind = .xbox_360 },
    .{ .vendor = 0x11c9, .product = 0x55f0, .kind = .xbox_360 },
    .{ .vendor = 0x12ab, .product = 0x0004, .kind = .xbox_360 },
    .{ .vendor = 0x12ab, .product = 0x0301, .kind = .xbox_360 },
    .{ .vendor = 0x12ab, .product = 0x0303, .kind = .xbox_360 },
    .{ .vendor = 0x1430, .product = 0x02a0, .kind = .xbox_360 },
    .{ .vendor = 0x1430, .product = 0x4748, .kind = .xbox_360 },
    .{ .vendor = 0x1430, .product = 0xf801, .kind = .xbox_360 },
    .{ .vendor = 0x146b, .product = 0x0601, .kind = .xbox_360 },
    .{ .vendor = 0x15e4, .product = 0x3f00, .kind = .xbox_360 },
    .{ .vendor = 0x15e4, .product = 0x3f0a, .kind = .xbox_360 },
    .{ .vendor = 0x15e4, .product = 0x3f10, .kind = .xbox_360 },
    .{ .vendor = 0x162e, .product = 0xbeef, .kind = .xbox_360 },
    .{ .vendor = 0x1689, .product = 0xfd00, .kind = .xbox_360 },
    .{ .vendor = 0x1689, .product = 0xfd01, .kind = .xbox_360 },
    .{ .vendor = 0x1689, .product = 0xfe00, .kind = .xbox_360 },
    .{ .vendor = 0x1949, .product = 0x041a, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0x0002, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0x0003, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf016, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf018, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf019, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf021, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf023, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf025, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf027, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf028, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf02e, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf036, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf038, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf039, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf03a, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf03d, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf03e, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf03f, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf042, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf080, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf501, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf502, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf503, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf504, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf505, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf506, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf900, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf901, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf902, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf903, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf904, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xf906, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xfa01, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xfd00, .kind = .xbox_360 },
    .{ .vendor = 0x1bad, .product = 0xfd01, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5000, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5300, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5303, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x530a, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x531a, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5397, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5500, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5501, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5502, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5503, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5506, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x550d, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x550e, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5508, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5510, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5b00, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5b02, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5b03, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0x5d04, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0xfafa, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0xfafb, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0xfafc, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0xfafd, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0xfafe, .kind = .xbox_360 },
    .{ .vendor = 0x03f0, .product = 0x0495, .kind = .xbox_one },
    .{ .vendor = 0x044f, .product = 0xd012, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x02d1, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x02dd, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x02e0, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x02e3, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x02ea, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x02fd, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x02ff, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x0b00, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x0b05, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x0b0a, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x0b0c, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x0b12, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x0b13, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x0b20, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x0b21, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x0b22, .kind = .xbox_one },
    .{ .vendor = 0x0738, .product = 0x4a01, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0139, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x013b, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x013a, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0145, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0146, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x015b, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x015c, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x015d, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x015f, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0160, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0161, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0162, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0163, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0164, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0165, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0166, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0167, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0205, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0206, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0246, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0261, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0262, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02a0, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02a1, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02a2, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02a3, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02a4, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02a5, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02a6, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02a7, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02a8, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02a9, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02aa, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02ab, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02ac, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02ad, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02ae, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02af, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02b0, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02b1, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02b3, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02b5, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02b6, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02bd, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02be, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02bf, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02c0, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02c1, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02c2, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02c3, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02c4, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02c5, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02c6, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02c7, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02c8, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02c9, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02ca, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02cb, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02cd, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02ce, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02cf, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02d5, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0346, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0446, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02da, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02d6, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02d9, .kind = .xbox_one },
    .{ .vendor = 0x0f0d, .product = 0x0063, .kind = .xbox_one },
    .{ .vendor = 0x0f0d, .product = 0x0067, .kind = .xbox_one },
    .{ .vendor = 0x0f0d, .product = 0x0078, .kind = .xbox_one },
    .{ .vendor = 0x0f0d, .product = 0x00c5, .kind = .xbox_one },
    .{ .vendor = 0x0f0d, .product = 0x0150, .kind = .xbox_one },
    .{ .vendor = 0x10f5, .product = 0x7009, .kind = .xbox_one },
    .{ .vendor = 0x10f5, .product = 0x7013, .kind = .xbox_one },
    .{ .vendor = 0x1532, .product = 0x0a00, .kind = .xbox_one },
    .{ .vendor = 0x1532, .product = 0x0a03, .kind = .xbox_one },
    .{ .vendor = 0x1532, .product = 0x0a14, .kind = .xbox_one },
    .{ .vendor = 0x1532, .product = 0x0a15, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2001, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2002, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2003, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2004, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2005, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2006, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2009, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x200a, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x200b, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x200c, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x200d, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x200e, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x200f, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2011, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2012, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2015, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2016, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2017, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2018, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x2019, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x201a, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x4001, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x4002, .kind = .xbox_one },
    .{ .vendor = 0x20d6, .product = 0x890b, .kind = .xbox_one },
    .{ .vendor = 0x24c6, .product = 0x541a, .kind = .xbox_one },
    .{ .vendor = 0x24c6, .product = 0x542a, .kind = .xbox_one },
    .{ .vendor = 0x24c6, .product = 0x543a, .kind = .xbox_one },
    .{ .vendor = 0x24c6, .product = 0x551a, .kind = .xbox_one },
    .{ .vendor = 0x24c6, .product = 0x561a, .kind = .xbox_one },
    .{ .vendor = 0x24c6, .product = 0x581a, .kind = .xbox_one },
    .{ .vendor = 0x24c6, .product = 0x591a, .kind = .xbox_one },
    .{ .vendor = 0x24c6, .product = 0x592a, .kind = .xbox_one },
    .{ .vendor = 0x24c6, .product = 0x791a, .kind = .xbox_one },
    .{ .vendor = 0x2dc8, .product = 0x2002, .kind = .xbox_one },
    .{ .vendor = 0x2dc8, .product = 0x3106, .kind = .xbox_one },
    .{ .vendor = 0x2dc8, .product = 0x310a, .kind = .xbox_one },
    .{ .vendor = 0x2e24, .product = 0x0652, .kind = .xbox_one },
    .{ .vendor = 0x2e24, .product = 0x1618, .kind = .xbox_one },
    .{ .vendor = 0x2e24, .product = 0x1688, .kind = .xbox_one },
    .{ .vendor = 0x146b, .product = 0x0611, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x02a2, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x1414, .kind = .xbox_360 },
    .{ .vendor = 0x0e6f, .product = 0x0159, .kind = .xbox_360 },
    .{ .vendor = 0x24c6, .product = 0xfaff, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x006d, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x00a4, .kind = .xbox_360 },
    .{ .vendor = 0x0079, .product = 0x1832, .kind = .xbox_360 },
    .{ .vendor = 0x0079, .product = 0x187f, .kind = .xbox_360 },
    .{ .vendor = 0x0079, .product = 0x1883, .kind = .xbox_360 },
    .{ .vendor = 0x03eb, .product = 0xff01, .kind = .xbox_360 },
    .{ .vendor = 0x0c12, .product = 0x0ef8, .kind = .xbox_360 },
    .{ .vendor = 0x046d, .product = 0x1000, .kind = .xbox_360 },
    .{ .vendor = 0x11ff, .product = 0x0511, .kind = .xbox_360 },
    .{ .vendor = 0x1345, .product = 0x6006, .kind = .xbox_360 },
    .{ .vendor = 0x056e, .product = 0x2012, .kind = .xbox_360 },
    .{ .vendor = 0x146b, .product = 0x0602, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x00ae, .kind = .xbox_360 },
    .{ .vendor = 0x046d, .product = 0x0401, .kind = .xbox_360 },
    .{ .vendor = 0x046d, .product = 0x0301, .kind = .xbox_360 },
    .{ .vendor = 0x046d, .product = 0xcaa3, .kind = .xbox_360 },
    .{ .vendor = 0x046d, .product = 0xc261, .kind = .xbox_360 },
    .{ .vendor = 0x046d, .product = 0x0291, .kind = .xbox_360 },
    .{ .vendor = 0x0079, .product = 0x18d3, .kind = .xbox_360 },
    .{ .vendor = 0x0f0d, .product = 0x00b1, .kind = .xbox_360 },
    .{ .vendor = 0x0079, .product = 0x188e, .kind = .xbox_360 },
    .{ .vendor = 0x0079, .product = 0x187c, .kind = .xbox_360 },
    .{ .vendor = 0x0079, .product = 0x189c, .kind = .xbox_360 },
    .{ .vendor = 0x0079, .product = 0x1874, .kind = .xbox_360 },
    .{ .vendor = 0x2f24, .product = 0x0050, .kind = .xbox_one },
    .{ .vendor = 0x2f24, .product = 0x002e, .kind = .xbox_one },
    .{ .vendor = 0x2f24, .product = 0x0091, .kind = .xbox_one },
    .{ .vendor = 0x1430, .product = 0x0719, .kind = .xbox_one },
    .{ .vendor = 0x0f0d, .product = 0x00c0, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x0152, .kind = .xbox_one },
    .{ .vendor = 0x046d, .product = 0x1007, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02b8, .kind = .xbox_one },
    .{ .vendor = 0x0079, .product = 0x18a1, .kind = .xbox_one },
    .{ .vendor = 0x0000, .product = 0x6686, .kind = .xbox_one },
    .{ .vendor = 0x12ab, .product = 0x0304, .kind = .xbox_one },
    .{ .vendor = 0x1430, .product = 0x0291, .kind = .xbox_one },
    .{ .vendor = 0x1430, .product = 0x02a9, .kind = .xbox_one },
    .{ .vendor = 0x1430, .product = 0x070b, .kind = .xbox_one },
    .{ .vendor = 0x1bad, .product = 0x028e, .kind = .xbox_one },
    .{ .vendor = 0x1bad, .product = 0x02a0, .kind = .xbox_one },
    .{ .vendor = 0x1bad, .product = 0x5500, .kind = .xbox_one },
    .{ .vendor = 0x20ab, .product = 0x55ef, .kind = .xbox_one },
    .{ .vendor = 0x24c6, .product = 0x5509, .kind = .xbox_one },
    .{ .vendor = 0x2516, .product = 0x0069, .kind = .xbox_one },
    .{ .vendor = 0x25b1, .product = 0x0360, .kind = .xbox_one },
    .{ .vendor = 0x2c22, .product = 0x2203, .kind = .xbox_one },
    .{ .vendor = 0x2f24, .product = 0x0011, .kind = .xbox_one },
    .{ .vendor = 0x2f24, .product = 0x0053, .kind = .xbox_one },
    .{ .vendor = 0x2f24, .product = 0x00b7, .kind = .xbox_one },
    .{ .vendor = 0x046d, .product = 0x0000, .kind = .xbox_one },
    .{ .vendor = 0x046d, .product = 0x1004, .kind = .xbox_one },
    .{ .vendor = 0x046d, .product = 0x1008, .kind = .xbox_one },
    .{ .vendor = 0x046d, .product = 0xf301, .kind = .xbox_one },
    .{ .vendor = 0x0738, .product = 0x02a0, .kind = .xbox_one },
    .{ .vendor = 0x0738, .product = 0x7263, .kind = .xbox_one },
    .{ .vendor = 0x0738, .product = 0xb738, .kind = .xbox_one },
    .{ .vendor = 0x0738, .product = 0xcb29, .kind = .xbox_one },
    .{ .vendor = 0x0738, .product = 0xf401, .kind = .xbox_one },
    .{ .vendor = 0x0079, .product = 0x18c2, .kind = .xbox_one },
    .{ .vendor = 0x0079, .product = 0x18c8, .kind = .xbox_one },
    .{ .vendor = 0x0079, .product = 0x18cf, .kind = .xbox_one },
    .{ .vendor = 0x0c12, .product = 0x0e17, .kind = .xbox_one },
    .{ .vendor = 0x0c12, .product = 0x0e1c, .kind = .xbox_one },
    .{ .vendor = 0x0c12, .product = 0x0e22, .kind = .xbox_one },
    .{ .vendor = 0x0c12, .product = 0x0e30, .kind = .xbox_one },
    .{ .vendor = 0xd2d2, .product = 0xd2d2, .kind = .xbox_one },
    .{ .vendor = 0x0d62, .product = 0x9a1a, .kind = .xbox_one },
    .{ .vendor = 0x0d62, .product = 0x9a1b, .kind = .xbox_one },
    .{ .vendor = 0x0e00, .product = 0x0e00, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x012a, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0x02b2, .kind = .xbox_one },
    .{ .vendor = 0x0f0d, .product = 0x0097, .kind = .xbox_one },
    .{ .vendor = 0x0f0d, .product = 0x00ba, .kind = .xbox_one },
    .{ .vendor = 0x0f0d, .product = 0x00d8, .kind = .xbox_one },
    .{ .vendor = 0x0fff, .product = 0x02a1, .kind = .xbox_one },
    .{ .vendor = 0x045e, .product = 0x0867, .kind = .xbox_one },
    .{ .vendor = 0x16d0, .product = 0x0f3f, .kind = .xbox_one },
    .{ .vendor = 0x2f24, .product = 0x008f, .kind = .xbox_one },
    .{ .vendor = 0x0e6f, .product = 0xf501, .kind = .xbox_one },
    .{ .vendor = 0x057e, .product = 0x2006, .kind = .joycon_left },
    .{ .vendor = 0x057e, .product = 0x2067, .kind = .joycon_left },
    .{ .vendor = 0x057e, .product = 0x2007, .kind = .joycon_right },
    .{ .vendor = 0x057e, .product = 0x2066, .kind = .joycon_right },
    .{ .vendor = 0x057e, .product = 0x2008, .kind = .joycon_pair },
    .{ .vendor = 0x057e, .product = 0x2068, .kind = .joycon_pair },
    .{ .vendor = 0x057e, .product = 0x2009, .kind = .switch_pro },
    .{ .vendor = 0x057e, .product = 0x2069, .kind = .switch_pro },
    .{ .vendor = 0x0f0d, .product = 0x00c1, .kind = .switch_pro },
    .{ .vendor = 0x0f0d, .product = 0x0092, .kind = .switch_pro },
    .{ .vendor = 0x0f0d, .product = 0x00f6, .kind = .switch_pro },
    .{ .vendor = 0x0f0d, .product = 0x00dc, .kind = .switch_pro },
    .{ .vendor = 0x0e6f, .product = 0x0180, .kind = .switch_pro },
    .{ .vendor = 0x0e6f, .product = 0x0181, .kind = .switch_pro },
    .{ .vendor = 0x0e6f, .product = 0x0184, .kind = .switch_pro },
    .{ .vendor = 0x0e6f, .product = 0x0185, .kind = .switch_pro },
    .{ .vendor = 0x0e6f, .product = 0x0186, .kind = .switch_pro },
    .{ .vendor = 0x0e6f, .product = 0x0187, .kind = .switch_pro },
    .{ .vendor = 0x0e6f, .product = 0x0188, .kind = .switch_pro },
    .{ .vendor = 0x0e6f, .product = 0x018c, .kind = .switch_pro },
    .{ .vendor = 0x0f0d, .product = 0x00aa, .kind = .switch_pro },
    .{ .vendor = 0x20d6, .product = 0xa711, .kind = .switch_pro },
    .{ .vendor = 0x20d6, .product = 0xa712, .kind = .switch_pro },
    .{ .vendor = 0x20d6, .product = 0xa713, .kind = .switch_pro },
    .{ .vendor = 0x20d6, .product = 0xa714, .kind = .switch_pro },
    .{ .vendor = 0x20d6, .product = 0xa715, .kind = .switch_pro },
    .{ .vendor = 0x20d6, .product = 0xa716, .kind = .switch_pro },
    .{ .vendor = 0x20d6, .product = 0xa718, .kind = .switch_pro },
    .{ .vendor = 0x33dd, .product = 0x0001, .kind = .switch_pro },
    .{ .vendor = 0x33dd, .product = 0x0002, .kind = .switch_pro },
    .{ .vendor = 0x33dd, .product = 0x0003, .kind = .switch_pro },
    .{ .vendor = 0x0f0d, .product = 0x00f0, .kind = .switch_pro },
};

/// Keyboards, mice and tablets that call themselves gamepads: vendor and product.
pub const impostors = [_][2]u16{
    .{ 0x045e, 0x009d },
    .{ 0x045e, 0x00b0 },
    .{ 0x045e, 0x00b4 },
    .{ 0x045e, 0x0730 },
    .{ 0x045e, 0x0745 },
    .{ 0x045e, 0x0748 },
    .{ 0x045e, 0x0750 },
    .{ 0x045e, 0x0768 },
    .{ 0x045e, 0x0773 },
    .{ 0x045e, 0x07a5 },
    .{ 0x045e, 0x07b2 },
    .{ 0x045e, 0x0800 },
    .{ 0x046d, 0xc30a },
    .{ 0x04d9, 0xa0df },
    .{ 0x056a, 0x0010 },
    .{ 0x056a, 0x0011 },
    .{ 0x056a, 0x0012 },
    .{ 0x056a, 0x0013 },
    .{ 0x056a, 0x0014 },
    .{ 0x056a, 0x0015 },
    .{ 0x056a, 0x0016 },
    .{ 0x056a, 0x0017 },
    .{ 0x056a, 0x0018 },
    .{ 0x056a, 0x0019 },
    .{ 0x056a, 0x00d1 },
    .{ 0x056a, 0x030e },
    .{ 0x09da, 0x054f },
    .{ 0x09da, 0x1410 },
    .{ 0x09da, 0x3043 },
    .{ 0x09da, 0x31b5 },
    .{ 0x09da, 0x3997 },
    .{ 0x09da, 0x3f8b },
    .{ 0x09da, 0x51f4 },
    .{ 0x09da, 0x5589 },
    .{ 0x09da, 0x7b22 },
    .{ 0x09da, 0x7f2d },
    .{ 0x09da, 0x8090 },
    .{ 0x09da, 0x9033 },
    .{ 0x09da, 0x9066 },
    .{ 0x09da, 0x9090 },
    .{ 0x09da, 0x90c0 },
    .{ 0x09da, 0xf012 },
    .{ 0x09da, 0xf32a },
    .{ 0x09da, 0xf613 },
    .{ 0x09da, 0xf624 },
    .{ 0x1b1c, 0x1b3c },
    .{ 0x1d57, 0xad03 },
    .{ 0x1e7d, 0x2e4a },
    .{ 0x20a0, 0x422d },
    .{ 0x2516, 0x001f },
    .{ 0x2516, 0x0028 },
    .{ 0x04d9, 0x8008 },
    .{ 0x04d9, 0x8009 },
    .{ 0x04d9, 0xa292 },
    .{ 0x04d9, 0xa293 },
    .{ 0x04f2, 0xa13c },
    .{ 0x0e6f, 0x018a },
    .{ 0x1532, 0x0266 },
    .{ 0x1532, 0x0282 },
    .{ 0x26ce, 0x01a2 },
    .{ 0x20d6, 0x0002 },
    .{ 0x31e3, 0x1310 },
    .{ 0x3297, 0x1969 },
    .{ 0x3434, 0x0211 },
    .{ 0x3434, 0x0353 },
    .{ 0x3434, 0xd030 },
    .{ 0x0b05, 0x18e3 },
    .{ 0x0b05, 0x18e5 },
    .{ 0x0b05, 0x1906 },
    .{ 0x0b05, 0x1958 },
    .{ 0x0b05, 0x1a18 },
    .{ 0x0b05, 0x1a1a },
    .{ 0x0b05, 0x1a1c },
};
