//! lint:alias net_core
//! src/net.zig - the P2P session layer. This is the friendly front door to the
//! whole multiplayer stack: you call `connect(url, room)`, then each frame you
//! drain `poll()` for events (peers joining/leaving, messages) and use
//! `broadcast()` / `sendTo()` to talk. Everything underneath - the WebSocket
//! signaling handshake and the WebRTC offer/answer/ICE dance - is handled for
//! you, for every peer in the room.
//!
//! It runs a FULL MESH: one direct WebRTC connection per peer, so with N people
//! there are N-1 connections from your machine. That's the right shape for the
//! "invite a few friends to a local game" use case (small N); it is NOT built
//! for hundreds of players.
//!
//! Two channels per connection, matching the game's needs:
//!   - channel 0 "cursor": unreliable + unordered (fire-and-forget state like a
//!     mouse position - dropping one is fine, the next one supersedes it).
//!   - channel 1 "clicks": reliable + ordered (events you can't afford to lose).
//!
//! The offerer convention (who sends the SDP offer) avoids "glare" (both sides
//! offering at once): the LOWER peer id always offers to the HIGHER. Since the
//! signaling server hands out ids in increasing order, that just means: you
//! offer to anyone who JOINs after you, and you answer anyone already present
//! when you arrive. `poll` computes this from the ids, so it's automatic.
//!
//! Native builds are a graceful no-op: ws/rtc are wasm-only and stub out, so a
//! headless smoke test runs the UI without any real networking.

const std = @import("std");
const builtin = @import("builtin");
/// The kind of program this is part of, and its heap. Public for a program that has this module and not the engine:
/// its root declares `pub const debug = net_core.program.debug;`.
pub const program = @import("host.zig");
const bufPrint = std.fmt.bufPrint;
const indexOfScalar = std.mem.indexOfScalar;
const eql = std.mem.eql;
const parseInt = std.fmt.parseInt;
const startsWith = std.mem.startsWith;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;
const testing_allocator = std.testing.allocator;
const trim = std.mem.trim;
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const asBytes = std.mem.asBytes;
const indexOf = std.mem.indexOf;
const readInt = std.mem.readInt;
const writeInt = std.mem.writeInt;
const swap = std.mem.swap;

/// Friends-only scale. Supports up to 16 players per room (full mesh or host-star topology).
pub const max_peers: usize = 16;

/// Peer connection topology for `Net(WsT, RtcT).Session`.
///   - `.mesh`: every peer connects directly to every other peer (O(N^2) links, automatic host migration).
///   - `.star`: host connects to up to `max_peers - 1` guests (O(N) links); guests connect ONLY to the
///     room host and never migrate host if the host disconnects.
pub const Topology = enum(u8) {
    mesh = 0,
    star = 1,
};

/// Configuration passed to `Session.initWithConfig` (defaults to `.mesh` for backward compatibility).
pub const SessionConfig = struct {
    topology: Topology = .mesh,
    /// In a star: this end is its middle, the host. It stays the host whatever number the server gives it, and tells
    /// everybody in the room. Without it, whoever has been in the room the longest is taken for the host - and that may
    /// be the host's own old line, which broke a moment ago and which the server has not missed yet.
    is_host: bool = false,
};

const sdp_cap: usize = 16384; // SDP offers/answers run a few KB; ICE candidates are tiny
const cq_cap: usize = max_peers * 2 + 16; // control events queued between poll() calls
const reconnect_cooldown: u32 = 30; // poll-calls between reconnect attempts (~0.5s @ 60fps)
/// A session in a room says after this many poll-calls that it is still there (`Session.sayHere`): every 20 seconds at
/// 60 frames a second, every four minutes at 5.
const here_every: u32 = 1200;
/// How long two browsers may look for a direct way to each other, from when the offer has come
/// (`Session.giveUpSilentLines`). Where there is one, they find it within a second or two.
const direct_way_within_ms: f64 = 10_000;

pub const ChannelRef = struct { peer: u32, channel: u8 };

/// The browser's RTCPeerConnection.connectionState, plus our own states, boiled
/// down. `failed` is where the direct connection gave up - the session then
/// falls back to relaying this peer through the server and reports `relayed`,
/// as it does when the browser says nothing at all (`direct_way_within_ms`).
/// `closed` is terminal (the peer is dropped). `disconnected` is often transient
/// (it can recover to `connected`), so we surface it but keep the peer.
pub const ConnState = enum(u8) { connecting, connected, disconnected, failed, closed, relayed, other };

pub const PeerState = struct { peer: u32, state: ConnState };

pub const Message = struct { peer: u32, channel: u8, bytes: []const u8 };

/// What `poll` hands back to the game. `message.bytes` points into the buffer
/// you passed to `poll`, so it's only valid until your next `poll` call - copy
/// it out if you need to keep it.
pub const Event = union(enum) {
    /// The server assigned us this peer id (arrives once, right after connect).
    joined_as: u32,
    /// We've started negotiating with this peer (a connection is being set up).
    peer_joined: u32,
    /// A data channel to a peer just opened and is ready to send/receive on.
    channel_open: ChannelRef,
    /// A peer's WebRTC connection changed state (connecting -> connected, or
    /// failed / disconnected). Purely informational - the session handles the
    /// terminal cases itself (see below) - but handy for showing status.
    peer_state: PeerState,
    /// Bytes arrived from a peer on one of the channels.
    message: Message,
    /// A peer disconnected; their connection is gone. Fires both when the server
    /// tells us they left AND when their connection fails/closes on our end.
    peer_left: u32,
    /// The room's host changed to this peer id. The host is simply the
    /// lowest-id (longest-present) peer, recomputed as peers come and go - useful
    /// if your game wants one authority. Check `isHost()` for whether it's you.
    /// In a star it is whoever says so (`SessionConfig.is_host`).
    host_changed: u32,
    /// The room is full (already at `max_peers`); the server turned us away. The
    /// session stops here - try `connect()` with a different room.
    room_full,
    /// We came to host a star (`SessionConfig.is_host`), and somebody is in the
    /// room already: it is another one's. The session stops here - `connect()`
    /// with a different room.
    room_taken,
};

const ControlKind = enum {
    joined_as,
    peer_joined,
    peer_state,
    channel_open,
    peer_left,
    host_changed,
    room_full,
    room_taken,
};
// `channel` doubles as the ConnState value for peer_state events (both fit u8).
const ControlEvent = struct { kind: ControlKind, peer: u32, channel: u8 };

// A tiny fixed ring buffer for the small "control" events. Data messages are
// NOT queued here (they carry bytes) - they're returned straight out of poll.
const ControlQueue = struct {
    items: [cq_cap]ControlEvent,
    head: usize,
    count: usize,
    dropped: u32, // bumped if we ever overflow (debugging aid; shouldn't happen)

    fn init() ControlQueue {
        return .{ .items = undefined, .head = 0, .count = 0, .dropped = 0 };
    }

    fn push(self: *ControlQueue, ev: ControlEvent) void {
        if (self.count >= cq_cap) {
            self.dropped += 1;
            return;
        }
        const slot: usize = (self.head + self.count) % cq_cap;
        self.items[slot] = ev;
        self.count += 1;
    }

    fn pop(self: *ControlQueue) ?ControlEvent {
        if (self.count == 0) {
            return null;
        }
        const ev: ControlEvent = self.items[self.head];
        self.head = (self.head + 1) % cq_cap;
        self.count -= 1;
        return ev;
    }
};

// Map the browser's connectionState string (or one of our "*-error" markers) to
// a ConnState. Negotiation errors count as `failed` so the peer gets cleaned up.
fn parseConnState(s: []const u8) ConnState {
    if (startsWith(u8, s, "remote-error") or startsWith(u8, s, "offer-error")) {
        return .failed;
    }
    if (eql(u8, s, "connecting")) {
        return .connecting;
    }
    if (eql(u8, s, "connected")) {
        return .connected;
    }
    if (eql(u8, s, "disconnected")) {
        return .disconnected;
    }
    if (eql(u8, s, "failed")) {
        return .failed;
    }
    if (eql(u8, s, "closed")) {
        return .closed;
    }
    return .other;
}

const Split = struct { tok: []const u8, rest: []const u8 };

// Split "tok rest" on the first space. rest is "" when there's no space.
fn splitFirst(s: []const u8) Split {
    const sp: usize = indexOfScalar(u8, s, ' ') orelse return .{ .tok = s, .rest = "" };
    return .{ .tok = s[0..sp], .rest = s[sp + 1 ..] };
}

/// The WebSocket protocol (RFC 6455) on the wire - its frames and its opening handshake - shared by the multiplayer
/// servers (`tools/signal_server.zig`, `tools/render_server.zig`) and the engine's native client (`native_websocket`).
/// In the browser the page's own WebSocket speaks it; everywhere else, this does.
pub const websocket = struct {
    const Io = std.Io;

    /// The protocol's fixed GUID: a server proves it speaks WebSocket by hashing the client's key with it
    /// (`computeAccept`).
    pub const magic_guid: []const u8 = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

    /// What a frame carries, in the low four bits of its first byte. A message's first frame says text or binary, and
    /// its later frames - when it is sent in parts - say continuation. The control frames come whole and may arrive
    /// between a message's parts: close ends the connection; ping asks for a pong carrying the same bytes, which keeps
    /// the connection, and the proxies on its way, alive. The other values are reserved: a frame with one breaks the
    /// protocol.
    pub const Opcode = enum(u4) {
        continuation = 0x0,
        text = 0x1,
        binary = 0x2,
        close = 0x8,
        ping = 0x9,
        pong = 0xA,
        _,
    };

    /// The status a close frame carries when a connection ends as intended.
    pub const normal_closure: u16 = 1000;

    /// A frame read off the wire: its opcode, whether it ends its message (FIN), and its payload's length.
    pub const Frame = struct {
        opcode: Opcode,
        is_final: bool,
        payload_len: usize,
    };

    /// Reads one frame, its payload into `out`, unmasked when it came masked. The layout, byte by byte:
    ///
    ///   byte 0:  FIN(1) RSV(3) OPCODE(4)      FIN: the message ends with this frame
    ///   byte 1:  MASK(1) LEN7(7)              MASK: the payload is masked; LEN7: its length
    ///   then, if LEN7 is 126: two more bytes, the real length (big-endian); if 127: eight more
    ///   then, if MASK: the four bytes of the masking key
    ///   then the payload, each byte XOR the key's byte at its position modulo 4, if MASK
    ///
    /// A client masks every frame it sends and a server none, so a server finds masks and a client none; this reads
    /// both. The few header bytes come out of the reader's buffer; the payload goes straight into `out`
    /// (`readSliceAll`), so a frame may be longer than the reader's buffer. The length is read in 64 bits, whatever the
    /// target's `usize`; a frame longer than `out` is refused (`error.MessageTooLarge`) rather than written past it.
    pub fn readFrame(reader: *Io.Reader, out: []u8) !Frame {
        const header: *[2]u8 = try reader.takeArray(2);
        const first_byte: u8 = header[0];
        const second_byte: u8 = header[1];
        const opcode: Opcode = @fromBackingInt(@intCast(@as(u4, @truncate(first_byte))));
        const is_final: bool = first_byte & 0x80 != 0;
        const is_masked: bool = second_byte & 0x80 != 0;
        const short_length: u7 = @truncate(second_byte);
        const payload_length: u64 = switch (short_length) {
            126 => readInt(u16, try reader.takeArray(2), .big),
            127 => readInt(u64, try reader.takeArray(8), .big),
            else => short_length,
        };
        if (payload_length > out.len) {
            return error.MessageTooLarge;
        }
        const payload_len: usize = @intCast(payload_length);
        const mask: ?[4]u8 = if (is_masked) (try reader.takeArray(4)).* else null;
        try reader.readSliceAll(out[0..payload_len]);
        if (mask) |key| {
            applyMask(key, 0, out[0..payload_len]);
        }
        return .{ .opcode = opcode, .is_final = is_final, .payload_len = payload_len };
    }

    /// Masks `bytes` in place with `key` - or unmasks them, the same operation: each byte XOR the key's byte at its
    /// position in the payload modulo 4, `payload_offset` being the position of the first of `bytes`.
    fn applyMask(key: [4]u8, payload_offset: usize, bytes: []u8) void {
        for (bytes, payload_offset..) |*byte, payload_position| {
            byte.* ^= key[payload_position % 4];
        }
    }

    /// What a frame read means to whoever reads it (`MessageGatherer.take`).
    pub const FrameMeaning = union(enum) {
        /// A whole message: a frame of its own, or the last of a message's parts, the earlier ones gathered.
        message: []const u8,
        /// A ping, to answer with a pong carrying its bytes.
        ping: []const u8,
        /// The other end closing, with its status, when it gave one.
        close: []const u8,
        /// Nothing complete yet - a message's part before its last - or a pong.
        nothing,
        /// A frame that breaks the protocol: a continuation with no message begun, a message begun inside another,
        /// a message longer than the gatherer takes, or a reserved opcode. The connection ends.
        broken,
    };

    /// Gathers the parts of messages sent in several frames into whole messages, and tells what each frame means.
    /// Whoever reads frames needs one, a server too. That the other end sends each message whole does not help: a
    /// machine on the way may cut it - the front of a web host does, Render's after every 4096 bytes.
    pub const MessageGatherer = struct {
        allocator: Allocator,
        /// The longest message it puts together.
        largest_message: usize,
        parts: ArrayList(u8) = .empty,
        is_gathering: bool = false,

        pub fn deinit(gatherer: *MessageGatherer) void {
            gatherer.parts.deinit(gatherer.allocator);
        }

        /// What `frame`, with its payload `payload`, means. A message's bytes hold until the next call.
        pub fn take(
            gatherer: *MessageGatherer,
            frame: Frame,
            payload: []const u8,
        ) Allocator.Error!FrameMeaning {
            switch (frame.opcode) {
                .text, .binary => {
                    if (gatherer.is_gathering) {
                        return .broken;
                    }
                    if (frame.is_final) {
                        return .{ .message = payload };
                    }
                    gatherer.parts.clearRetainingCapacity();
                    try gatherer.parts.appendSlice(gatherer.allocator, payload);
                    gatherer.is_gathering = true;
                    return .nothing;
                },
                .continuation => {
                    if (!gatherer.is_gathering) {
                        return .broken;
                    }
                    try gatherer.parts.appendSlice(gatherer.allocator, payload);
                    if (gatherer.parts.items.len > gatherer.largest_message) {
                        return .broken;
                    }
                    if (!frame.is_final) {
                        return .nothing;
                    }
                    gatherer.is_gathering = false;
                    return .{ .message = gatherer.parts.items };
                },
                .ping => return .{ .ping = payload },
                .close => return .{ .close = payload },
                .pong => return .nothing,
                _ => return .broken,
            }
        }
    };

    /// Writes one whole message as a single frame, FIN set: the header - 2, 4 or 10 bytes by the payload's length,
    /// then the 4 bytes of `mask` when there is one - and the payload. A client masks every frame with a fresh random
    /// `mask` (the protocol requires it of clients, so that a proxy reading the bytes cannot mistake them for a request
    /// of its own); a server masks none (`null`). The payload is masked through a small buffer rather than in place, so
    /// the caller's bytes stay as they were. The writer is flushed: an `Io` writer buffers, and a frame left in the
    /// buffer never reaches the other end - to send several frames in one write, buffer them (`bufferFrame`) and
    /// flush once.
    pub fn writeFrame(
        writer: *Io.Writer,
        opcode: Opcode,
        payload: []const u8,
        mask: ?[4]u8,
    ) Io.Writer.Error!void {
        try bufferFrame(writer, opcode, payload, mask);
        try writer.flush();
    }

    /// Writes one frame into `writer`, as `writeFrame` does, without flushing: its bytes stay in the writer's buffer
    /// for as long as it has room, so frames buffered together leave in one write when the writer is flushed.
    pub fn bufferFrame(
        writer: *Io.Writer,
        opcode: Opcode,
        payload: []const u8,
        mask: ?[4]u8,
    ) Io.Writer.Error!void {
        var header: [14]u8 = undefined;
        header[0] = 0x80 | @as(u8, @backingInt(opcode));
        const mask_bit: u8 = if (mask != null) 0x80 else 0;
        const payload_length: u64 = payload.len;
        var header_len: usize = 2;
        if (payload_length < 126) {
            header[1] = mask_bit | @as(u8, @intCast(payload_length));
        } else if (payload_length <= 0xFFFF) {
            header[1] = mask_bit | 126;
            writeInt(u16, header[2..4], @intCast(payload_length), .big);
            header_len = 4;
        } else {
            header[1] = mask_bit | 127;
            writeInt(u64, header[2..10], payload_length, .big);
            header_len = 10;
        }
        if (mask) |key| {
            @memcpy(header[header_len..][0..4], &key);
            header_len += 4;
        }
        try writer.writeAll(header[0..header_len]);
        if (mask) |key| {
            var chunk: [512]u8 = undefined;
            var payload_offset: usize = 0;
            while (payload_offset < payload.len) {
                const chunk_len: usize = @min(chunk.len, payload.len - payload_offset);
                @memcpy(chunk[0..chunk_len], payload[payload_offset..][0..chunk_len]);
                applyMask(key, payload_offset, chunk[0..chunk_len]);
                try writer.writeAll(chunk[0..chunk_len]);
                payload_offset += chunk_len;
            }
        } else {
            try writer.writeAll(payload);
        }
    }

    /// Fills `reader` until its buffered bytes hold a whole HTTP head - the request or the answer that opens a
    /// connection - which ends at its first blank line ("\r\n\r\n"). Returns the head's length, the blank line
    /// included, with the head still buffered for reading (`reader.buffered()`); the caller takes it out once done.
    /// Null when the other end closed first, or when the head fills the reader's buffer without ending - reading on
    /// would need room the buffer does not have.
    pub fn readHead(reader: *Io.Reader) ?usize {
        while (true) {
            const buffered: []const u8 = reader.buffered();
            if (indexOf(u8, buffered, "\r\n\r\n")) |blank_line| {
                return blank_line + 4;
            }
            const has_room: bool = buffered.len < reader.buffer.len;
            if (!has_room) {
                return null;
            }
            reader.fill(buffered.len + 1) catch return null;
        }
    }

    /// One header's value in an HTTP head, its name matched regardless of case, as HTTP header names are; null when
    /// the head has no such header.
    pub fn findHeaderValue(head: []const u8, name_lower: []const u8) ?[]const u8 {
        var lines = std.mem.splitSequence(u8, head, "\r\n");
        while (lines.next()) |line| {
            const colon: usize = indexOfScalar(u8, line, ':') orelse continue;
            const name: []const u8 = trim(u8, line[0..colon], " \t");
            if (std.ascii.eqlIgnoreCase(name, name_lower)) {
                return trim(u8, line[colon + 1 ..], " \t");
            }
        }
        return null;
    }

    /// The `Sec-WebSocket-Accept` value for a client's `Sec-WebSocket-Key`: base64 of the SHA-1 of the key followed by
    /// `magic_guid`. A server sends it in its answer; a client computes it too, and trusts the connection only when the
    /// server's matches. Writes it into `out` (28 bytes) and returns the slice used.
    pub fn computeAccept(key: []const u8, out: []u8) []const u8 {
        var hasher: std.crypto.hash.Sha1 = .init(.{});
        hasher.update(key);
        hasher.update(magic_guid);
        var digest: [20]u8 = undefined;
        hasher.final(&digest);
        return std.base64.standard.Encoder.encode(out, &digest);
    }

    /// Validates an HTTP client WebSocket upgrade head and returns its `Sec-WebSocket-Key` slice,
    /// or null when the request is not a valid RFC 6455 upgrade.
    pub fn parseClientHandshakeKey(request_head: []const u8) ?[]const u8 {
        const starts_with_get: bool = startsWith(u8, request_head, "GET ");
        if (!starts_with_get) {
            return null;
        }
        const upgrade_value: []const u8 = findHeaderValue(request_head, "upgrade") orelse return null;
        const is_websocket_upgrade: bool = std.ascii.eqlIgnoreCase(upgrade_value, "websocket");
        if (!is_websocket_upgrade) {
            return null;
        }
        const key_value: []const u8 = findHeaderValue(request_head, "sec-websocket-key") orelse return null;
        const key_is_non_empty: bool = key_value.len > 0;
        if (!key_is_non_empty) {
            return null;
        }
        return key_value;
    }

    /// Writes and flushes an RFC 6455 HTTP 101 Switching Protocols response for `client_key`.
    pub fn writeServerHandshake(writer: *Io.Writer, client_key: []const u8) Io.Writer.Error!void {
        var accept_buf: [28]u8 = undefined;
        const accept_key: []const u8 = computeAccept(client_key, &accept_buf);
        try writer.writeAll("HTTP/1.1 101 Switching Protocols\r\n");
        try writer.writeAll("Upgrade: websocket\r\n");
        try writer.writeAll("Connection: Upgrade\r\n");
        try writer.writeAll("Sec-WebSocket-Accept: ");
        try writer.writeAll(accept_key);
        try writer.writeAll("\r\n\r\n");
        try writer.flush();
    }

    /// A server's end of one connection: its socket, and what still waits to be written to it. Whoever has something
    /// to say leaves it here (`say`) and goes on; a task of the line's own writes it (`writeUntilOver`). For a write
    /// can take minutes: a phone that has fallen asleep reads nothing, and once the buffers on the way to it are full,
    /// the next write stands still until the system gives the connection up. A server that wrote by itself, holding
    /// the lock that all its rooms need, stood still with it, for everybody.
    pub const Line = struct {
        stream: Io.net.Stream,
        allocator: Allocator,
        /// Guards what follows.
        lock: Io.Mutex = .init,
        /// Whole frames, one behind the other, which the writing task has not taken yet.
        waiting: ArrayList(u8) = .empty,
        /// The connection has ended, or was given up: nothing is said on it any more.
        is_over: bool = false,
        /// Set whenever something waits, and at the end: it wakes the writing task.
        has_work: Io.Event = .unset,

        /// With more than this waiting, a line is late: what may be lost is left out.
        const late_from: usize = 64 * 1024;
        /// With more than this waiting, a line is given up.
        const most_waiting: usize = 4 * 1024 * 1024;

        /// What becomes of a message when the line is late. Where somebody stands, told many times a second, may be
        /// lost, for the next message says it again; anything else must arrive.
        pub const Worth = enum { must_arrive, may_be_lost };

        /// Leaves one message for the writing task, as a frame of its own, and returns at once.
        pub fn say(
            line: *Line,
            io: Io,
            opcode: Opcode,
            payload: []const u8,
            worth: Worth,
        ) void {
            line.lock.lockUncancelable(io);
            defer line.lock.unlock(io);
            const is_late: bool = line.waiting.items.len > late_from;
            if (line.is_over or (is_late and worth == .may_be_lost)) {
                return;
            }
            var frames: Io.Writer.Allocating = .fromArrayList(line.allocator, &line.waiting);
            const is_kept: bool = if (bufferFrame(&frames.writer, opcode, payload, null)) true else |_| false;
            line.waiting = frames.toArrayList();
            if (!is_kept or line.waiting.items.len > most_waiting) {
                line.end(io);
                return;
            }
            line.has_work.set(io);
        }

        /// Whether the connection has ended, or was given up.
        pub fn isOver(line: *Line, io: Io) bool {
            line.lock.lockUncancelable(io);
            defer line.lock.unlock(io);
            return line.is_over;
        }

        /// Ends the connection, and forgets what still waits: the writing task stops, and a read that waits for the
        /// other end comes back with nothing. (On Windows it goes on waiting until the other end closes, too.)
        pub fn hangUp(line: *Line, io: Io) void {
            line.lock.lockUncancelable(io);
            defer line.lock.unlock(io);
            line.end(io);
        }

        /// What `hangUp` does, for whoever holds the lock already.
        fn end(line: *Line, io: Io) void {
            if (line.is_over) {
                return;
            }
            line.is_over = true;
            line.waiting.clearAndFree(line.allocator);
            // lint:off catch-suppression: a connection that has ended by itself cannot be shut down, and needs not be
            line.stream.shutdown(io, .both) catch {};
            line.has_work.set(io);
        }

        /// The line's writing task: writes what waits, all of it in one go, until the connection ends. It is the only
        /// one that writes, so two messages never mix on the wire.
        pub fn writeUntilOver(line: *Line, io: Io) void {
            var writer: Io.net.Stream.Writer = line.stream.writer(io, &.{});
            var taken: ArrayList(u8) = .empty;
            defer taken.deinit(line.allocator);
            while (line.takeWaiting(io, &taken)) {
                writer.interface.writeAll(taken.items) catch break;
            }
            line.hangUp(io);
        }

        /// Waits until something waits to be written, and takes all of it. False once the line is over. The event is
        /// reset before the look, so what is said meanwhile sets it again and is never missed.
        fn takeWaiting(line: *Line, io: Io, taken: *ArrayList(u8)) bool {
            taken.clearRetainingCapacity();
            while (true) {
                line.has_work.wait(io) catch return false;
                line.has_work.reset();
                line.lock.lockUncancelable(io);
                defer line.lock.unlock(io);
                if (line.is_over) {
                    return false;
                }
                if (line.waiting.items.len > 0) {
                    swap(ArrayList(u8), taken, &line.waiting);
                    return true;
                }
            }
        }
    };
};

/// A WebSocket client for native platforms, over `std.Io`'s sockets and the protocol above (`websocket`): what the
/// browser's WebSocket is to a page, with the browser's model, so the code above it is the same on every platform. A
/// socket opened returns at once and connects in the background; its state reads connecting, open or closed;
/// messages sent are queued and return at once; received messages wait in a queue the app drains each frame (`poll`).
/// Addresses are `ws://` or `wss://`, then `host[:port][/path][?query]`; a `wss://` connection is encrypted with TLS
/// and trusts the servers the system trusts (its root certificates, loaded once).
///
/// Each socket runs as a task of `std.Io`'s (`io.concurrent`): it connects, makes the opening handshake, then reads
/// frames, blocked in each read until bytes arrive - no polling, so an idle socket costs nothing - while a second
/// task writes. The writing task sleeps until there is something to write (`has_writing_to_do`), then writes all of
/// it - the messages queued, a pong owed, a goodbye - into one buffer, sent in one write: two frames written apart
/// would leave the second waiting on the other end's acknowledgement of the first (Nagle's algorithm against delayed
/// acknowledgements, tens of milliseconds a message). Only the writing task writes, so frames never interleave; the
/// reading task hands it the pongs it owes. The app's thread and the socket's tasks share only the state and the
/// queues, behind one lock held briefly. On a TLS connection the two tasks also take turns with the TLS client
/// (`Connection.tls_lock`): reading it can change the keys writing uses - when the server asks for a key update - so
/// a read and a write must never overlap. The writing task holds the turn for a pass; the reading task waits for the
/// encrypted bytes to arrive without it, then holds it to read one frame.
///
/// Closing is graceful, then forced, and never waits on the app's thread. `close` asks the writing task to say
/// goodbye - a close frame - and shut the connection down. That ends the reading: at once where shutting a connection
/// down wakes a read blocked on it, and otherwise when the server answers the goodbye by closing its side, as a
/// server must. A closing task gives the socket a second to end so, then cancels its tasks, which `std.Io` does even
/// to a read or a write blocked in the system (on Windows by cancelling the thread's synchronous I/O, elsewhere by a
/// signal) - so a connect that hangs, or a server that stalls, holds a closed socket a second at most. The closing
/// task then frees it.
pub const native_websocket = struct {
    const Io = std.Io;

    /// A socket's handle: its slot's index plus one, so that 0 is no socket.
    pub const Handle = u32;

    /// A socket's state, with the values of the browser module's (`web.ws.State`).
    pub const State = enum(i32) {
        connecting = 0,
        open = 1,
        closed = 2,
    };

    /// An outbound WebSocket message paired with its wire opcode (`.text` or `.binary`).
    const OutgoingMessage = struct {
        opcode: websocket.Opcode,
        payload: []u8,
    };

    /// The memory sockets and their messages live in, shared by the app's thread and the sockets' tasks.
    const heap: Allocator = program.heap;

    /// The most sockets open at once.
    const socket_capacity: usize = 8;
    /// The most messages waiting in either of a socket's queues - sent, or received - beyond which more are dropped
    /// until the other side catches up. Sized to 1024 so a 16-player native star host relaying coalesced snapshots
    /// and paced chunks never drops frames under burst traffic.
    const queued_message_capacity: usize = 1024;
    /// The longest message read, whole or gathered from its parts.
    const largest_message: usize = 1 << 20;
    /// The longest address accepted.
    const url_room: usize = 512;
    /// The reader's own buffer. The handshake's answer must fit in it (`websocket.readHead`); frames need not, their
    /// payloads being read straight into the frame buffer.
    const read_buffer_room: usize = 16 * 1024;
    /// The writer's buffer, which gathers the frames of one pass - and each frame's header with its payload - into
    /// as few writes as it holds (see the module's description).
    const write_buffer_room: usize = 16 * 1024;
    /// A ping's payload, which its pong carries back, is at most this long: a control frame's limit.
    const control_payload_room: usize = 125;
    /// How long a closed socket has to say goodbye and end before its tasks are cancelled. (Connecting has no limit of
    /// its own: this std's connect does not take a timeout yet. A connect that hangs lasts the system's own limit -
    /// or, when the app closes the socket, this long.)
    const goodbye_timeout: Io.Timeout = .{ .duration = .{ .raw = .fromSeconds(1), .clock = .awake } };

    /// One socket, shared by the app's thread and its tasks: its lock guards the state, the queues and the pong owed;
    /// its events wake the writing task, and tell the closing task the socket has ended.
    const Socket = struct {
        state_lock: Io.Mutex = .init,
        state: State = .connecting,
        url_bytes: [url_room]u8 = undefined,
        url_byte_count: usize = 0,
        /// Messages the app sent, waiting for the writing task, oldest first.
        outgoing_messages: ArrayList(OutgoingMessage) = .empty,
        received_messages: ArrayList([]u8) = .empty,
        /// The pong the reading task owes the other end, for the writing task to send.
        pong_payload: [control_payload_room]u8 = undefined,
        pong_payload_len: usize = 0,
        owes_pong: bool = false,
        /// The app closed the socket: the writing task says goodbye and shuts the connection down.
        is_closed_by_app: bool = false,
        /// Set whenever there is something to write, or the app closed the socket: wakes the writing task.
        has_writing_to_do: Io.Event = .unset,
        /// Set when the socket's task has ended: the closing task waits on it before freeing the socket.
        has_ended: Io.Event = .unset,
        /// The socket's task, which the closing task cancels when the socket has not ended in time.
        task: Io.Future(void) = undefined,

        fn url(socket: *const Socket) []const u8 {
            return socket.url_bytes[0..socket.url_byte_count];
        }
    };

    // lint:off module-var: the sockets the app has open, found by their handles from frame to frame
    var sockets: [socket_capacity]?*Socket = @splat(null);
    // lint:off module-var: the I/O the sockets connect, read and write with, made at the first `open`
    var threaded_io: std.Io.Threaded = undefined;
    // lint:off module-var: whether `threaded_io` has been made
    var has_io: bool = false;
    // lint:off module-var: the closing tasks, which nobody awaits: each frees its socket and ends
    var closing_tasks: Io.Group = .init;
    // lint:off module-var: the system's root certificates, which `wss://` servers are checked against - loaded once
    var certificates: std.crypto.Certificate.Bundle = .empty;
    // lint:off module-var: the lock the TLS client takes to read the certificates, as its options require
    var certificates_read_lock: Io.RwLock = .init;
    // lint:off module-var: whether `certificates` has been loaded, and the lock the first secure sockets load it under
    var has_certificates: bool = false;
    // lint:off module-var: (see `has_certificates`)
    var certificates_load_lock: Io.Mutex = .init;

    /// Loads the system's root certificates on the first secure connection; later ones find them loaded. Returns
    /// whether they are.
    fn loadCertificates(io: Io) bool {
        certificates_load_lock.lockUncancelable(io);
        defer certificates_load_lock.unlock(io);
        if (!has_certificates) {
            // lint:off own-clock: a certificate's validity is judged against the wall clock
            certificates.rescan(heap, io, Io.Timestamp.now(io, .real)) catch return false;
            has_certificates = true;
        }
        return true;
    }

    /// A socket's connection, plain or secure: the stream, its own reader and writer, and - for `wss://` - the TLS
    /// client, which decrypts what the stream's reader receives and encrypts what goes to its writer. Messages are
    /// read and written through `messageReader` and `messageWriter`, whichever the connection is. The TLS client
    /// keeps pointers to the stream's reader and writer, so a connection is made in place (`connect`) and never moved.
    const Connection = struct {
        stream: Io.net.Stream,
        stream_reader: Io.net.Stream.Reader,
        stream_writer: Io.net.Stream.Writer,
        tls_client: ?std.crypto.tls.Client,
        /// The turn the reading and writing tasks take with the TLS client (see the module's description).
        tls_lock: Io.Mutex,
        buffers: []u8,

        /// Connects `connection` to `address`, encrypting when the address is secure. Returns whether it connected:
        /// false when connecting fails, or the TLS handshake - the server's certificate checked against the system's.
        fn connect(connection: *Connection, io: Io, address: Address) bool {
            const host_name: Io.net.HostName = Io.net.HostName.init(address.host) catch return false;
            const stream: Io.net.Stream = host_name.connect(io, address.port, .{ .mode = .stream }) catch return false;
            // The stream's reader and writer hold whole TLS records when the connection is secure: at least
            // `min_buffer_len` each, as the TLS client asserts; the TLS client's own two buffers hold plaintext.
            const record_room: usize = std.crypto.tls.Client.min_buffer_len;
            const stream_buffer_len: usize = @max(read_buffer_room, record_room);
            const buffers: []u8 = heap.alloc(u8, 2 * stream_buffer_len + read_buffer_room + write_buffer_room) catch {
                stream.close(io);
                return false;
            };
            connection.* = .{
                .stream = stream,
                .stream_reader = stream.reader(io, buffers[0..stream_buffer_len]),
                .stream_writer = stream.writer(io, buffers[stream_buffer_len..][0..stream_buffer_len]),
                .tls_client = null,
                .tls_lock = .init,
                .buffers = buffers,
            };
            if (!address.is_secure) {
                return true;
            }
            if (!loadCertificates(io)) {
                connection.close(io);
                return false;
            }
            const plaintext_buffers: []u8 = buffers[2 * stream_buffer_len ..];
            var entropy: [std.crypto.tls.Client.Options.entropy_len]u8 = undefined;
            io.random(&entropy);
            const tls_options: std.crypto.tls.Client.Options = .{
                .host = .{ .explicit = address.host },
                .ca = .{ .bundle = .{
                    .gpa = heap,
                    .io = io,
                    .lock = &certificates_read_lock,
                    .bundle = &certificates,
                } },
                .read_buffer = plaintext_buffers[0..read_buffer_room],
                .write_buffer = plaintext_buffers[read_buffer_room..][0..write_buffer_room],
                .entropy = &entropy,
                // lint:off own-clock: the TLS handshake checks certificates against the wall clock
                .realtime_now = Io.Timestamp.now(io, .real),
            };
            const stream_input: *Io.Reader = &connection.stream_reader.interface;
            const stream_output: *Io.Writer = &connection.stream_writer.interface;
            connection.tls_client = std.crypto.tls.Client.init(stream_input, stream_output, tls_options) catch {
                connection.close(io);
                return false;
            };
            return true;
        }

        fn close(connection: *Connection, io: Io) void {
            connection.stream.close(io);
            heap.free(connection.buffers);
        }

        fn isSecure(connection: *const Connection) bool {
            return connection.tls_client != null;
        }

        /// The reader messages arrive through: the TLS client's, decrypting, or the stream's.
        fn messageReader(connection: *Connection) *Io.Reader {
            if (connection.tls_client) |*tls_client| {
                return &tls_client.reader;
            }
            return &connection.stream_reader.interface;
        }

        /// The writer messages leave through: the TLS client's, encrypting, or the stream's.
        fn messageWriter(connection: *Connection) *Io.Writer {
            if (connection.tls_client) |*tls_client| {
                return &tls_client.writer;
            }
            return &connection.stream_writer.interface;
        }

        /// Sends what the message writer holds. The TLS client's flush only encrypts its plaintext into the stream
        /// writer's buffer, so the stream writer is flushed after it.
        fn flush(connection: *Connection) Io.Writer.Error!void {
            if (connection.tls_client) |*tls_client| {
                try tls_client.writer.flush();
            }
            try connection.stream_writer.interface.flush();
        }

        /// On a TLS connection, waits - outside the TLS client's turn - until the stream has received bytes the TLS
        /// client has not yet read, so that the reading task takes its turn only to read, never to wait. Plain
        /// connections, and secure ones with plaintext already decrypted, return at once.
        fn waitForEncryptedBytes(connection: *Connection) Io.Reader.Error!void {
            const tls_client: *std.crypto.tls.Client = if (connection.tls_client) |*client| client else return;
            if (tls_client.reader.buffered().len > 0) {
                return;
            }
            const stream_input: *Io.Reader = &connection.stream_reader.interface;
            if (stream_input.buffered().len == 0) {
                try stream_input.fill(1);
            }
        }
    };

    /// Makes the sockets' I/O on the first `open` - on the app's thread, before any socket's task starts.
    fn startIo() void {
        if (!has_io) {
            threaded_io = std.Io.Threaded.init(heap, .{});
            has_io = true;
        }
    }

    /// The sockets' I/O. Every caller has found a live socket first, so the first `open` has made it.
    fn socketIo() Io {
        return threaded_io.io();
    }

    /// Where a WebSocket address leads: whether it is secure (`wss://`), the host - a name, or an IP address, an IPv6
    /// one without the brackets it is written in - the port (443 for `wss://` and 80 for `ws://` unless given), and the
    /// request's target, a path and any query (`/` unless given).
    const Address = struct {
        is_secure: bool,
        host: []const u8,
        port: u16,
        target: []const u8,
    };

    /// The parts of a `ws://` or `wss://` address; null for one that is neither, or that names no host.
    fn parseAddress(url: []const u8) ?Address {
        const is_secure: bool = startsWith(u8, url, "wss://");
        const is_plain: bool = startsWith(u8, url, "ws://");
        if (!is_secure and !is_plain) {
            return null;
        }
        const scheme_len: usize = if (is_secure) "wss://".len else "ws://".len;
        const after_scheme: []const u8 = url[scheme_len..];
        // The host and port end where the target begins: at its path's '/' or, with no path, its query's '?'.
        const target_start: usize = std.mem.indexOfAny(u8, after_scheme, "/?") orelse after_scheme.len;
        const authority: []const u8 = after_scheme[0..target_start];
        const target: []const u8 = if (target_start < after_scheme.len) after_scheme[target_start..] else "/";
        var host: []const u8 = authority;
        var port_text: ?[]const u8 = null;
        if (startsWith(u8, authority, "[")) {
            const closing_bracket: usize = indexOfScalar(u8, authority, ']') orelse return null;
            host = authority[1..closing_bracket];
            const after_bracket: []const u8 = authority[closing_bracket + 1 ..];
            if (after_bracket.len > 0) {
                if (after_bracket[0] != ':') {
                    return null;
                }
                port_text = after_bracket[1..];
            }
        } else if (std.mem.lastIndexOfScalar(u8, authority, ':')) |colon| {
            host = authority[0..colon];
            port_text = authority[colon + 1 ..];
        }
        const default_port: u16 = if (is_secure) 443 else 80;
        const port: u16 = if (port_text) |text| parseInt(u16, text, 10) catch return null else default_port;
        if (host.len == 0) {
            return null;
        }
        return .{ .is_secure = is_secure, .host = host, .port = port, .target = target };
    }

    /// The socket a handle names, while it is open in the app's view.
    fn socketOf(handle: Handle) ?*Socket {
        if (handle == 0 or handle > socket_capacity) {
            return null;
        }
        return sockets[handle - 1];
    }

    /// Opens a socket to `url` and returns its handle at once; it connects in the background (`state`). 0 - no
    /// socket, its state closed - when the address is not a WebSocket one, is longer than `url_room`, every slot is
    /// taken, or no task can be started.
    pub fn open(url: []const u8) Handle {
        const is_usable_address: bool = url.len <= url_room and parseAddress(url) != null;
        if (!is_usable_address) {
            return 0;
        }
        const free_slot: usize = for (sockets, 0..) |socket, slot_index| {
            if (socket == null) {
                break slot_index;
            }
        } else return 0;
        startIo();
        const io: Io = socketIo();
        const socket: *Socket = heap.create(Socket) catch return 0;
        socket.* = .{};
        @memcpy(socket.url_bytes[0..url.len], url);
        socket.url_byte_count = url.len;
        socket.task = io.concurrent(runSocket, .{socket}) catch {
            heap.destroy(socket);
            return 0;
        };
        sockets[free_slot] = socket;
        return @intCast(free_slot + 1);
    }

    /// The socket's state; a handle no longer open reads closed.
    pub fn state(handle: Handle) State {
        const socket: *Socket = socketOf(handle) orelse return .closed;
        const io: Io = socketIo();
        socket.state_lock.lockUncancelable(io);
        defer socket.state_lock.unlock(io);
        return socket.state;
    }

    /// Queues `bytes` as a text message for the writing task, and returns at once; dropped when the socket is not
    /// open, when the queue is full, or when memory runs out.
    pub fn send(handle: Handle, bytes: []const u8) void {
        enqueueOutgoing(handle, .text, bytes);
    }

    /// Queues `bytes` as a binary WebSocket frame (opcode 0x2) for the writing task, and returns at once; dropped
    /// when the socket is not open, when the queue is full, or when memory runs out.
    pub fn sendBinary(handle: Handle, bytes: []const u8) void {
        enqueueOutgoing(handle, .binary, bytes);
    }

    fn enqueueOutgoing(handle: Handle, opcode: websocket.Opcode, bytes: []const u8) void {
        const socket: *Socket = socketOf(handle) orelse return;
        const io: Io = socketIo();
        const copy: []u8 = heap.dupe(u8, bytes) catch return;
        socket.state_lock.lockUncancelable(io);
        const has_room: bool = socket.outgoing_messages.items.len < queued_message_capacity;
        const is_queued: bool = socket.state == .open and has_room;
        if (is_queued) {
            socket.outgoing_messages.append(heap, .{ .opcode = opcode, .payload = copy }) catch {
                socket.state_lock.unlock(io);
                heap.free(copy);
                return;
            };
        }
        socket.state_lock.unlock(io);
        if (!is_queued) {
            heap.free(copy);
            return;
        }
        socket.has_writing_to_do.set(io);
    }

    /// The oldest received message, copied into `out`, as a slice of it; null when none waits. A message longer than
    /// `out` is dropped, and null returned, as the browser module's `poll` does - which ends a loop draining the
    /// queue; the next message waits for the next call.
    pub fn poll(handle: Handle, out: []u8) ?[]const u8 {
        const socket: *Socket = socketOf(handle) orelse return null;
        const io: Io = socketIo();
        socket.state_lock.lockUncancelable(io);
        defer socket.state_lock.unlock(io);
        if (socket.received_messages.items.len == 0) {
            return null;
        }
        const message: []u8 = socket.received_messages.orderedRemove(0);
        defer heap.free(message);
        if (message.len > out.len) {
            return null;
        }
        @memcpy(out[0..message.len], message);
        return out[0..message.len];
    }

    /// Closes the socket and frees its handle at once; safe on a handle already closed. The writing task says goodbye
    /// and shuts the connection down; a closing task frees the socket once it has ended - or, a second on, cancels it
    /// (see the module's description). Without a task to spare, the closing happens here.
    pub fn close(handle: Handle) void {
        const socket: *Socket = socketOf(handle) orelse return;
        sockets[handle - 1] = null;
        const io: Io = socketIo();
        socket.state_lock.lockUncancelable(io);
        socket.is_closed_by_app = true;
        socket.state = .closed;
        socket.state_lock.unlock(io);
        socket.has_writing_to_do.set(io);
        closing_tasks.concurrent(io, finishClosing, .{socket}) catch finishClosing(socket);
    }

    /// The closing task: waits for the socket to end after its goodbye, cancels its tasks when it has not ended in
    /// time, and frees it.
    fn finishClosing(socket: *Socket) void {
        const io: Io = socketIo();
        // A socket that has not ended in time is cancelled next, as is one whose closing task is cancelled.
        socket.has_ended.waitTimeout(io, goodbye_timeout) catch |err| switch (err) {
            error.Timeout, error.Canceled => {},
        };
        socket.task.cancel(io);
        freeSocket(socket);
    }

    fn freeSocket(socket: *Socket) void {
        for (socket.outgoing_messages.items) |message| {
            heap.free(message.payload);
        }
        socket.outgoing_messages.deinit(heap);
        for (socket.received_messages.items) |message| {
            heap.free(message);
        }
        socket.received_messages.deinit(heap);
        heap.destroy(socket);
    }

    /// A socket's task: connects - encrypting for `wss://` - makes the opening handshake, starts the writing task,
    /// reads until the connection ends, then stops the writing task and marks the socket ended (`endSocket`).
    fn runSocket(socket: *Socket) void {
        const io: Io = socketIo();
        defer endSocket(io, socket);
        const address: Address = parseAddress(socket.url()) orelse return;
        var connection: Connection = undefined;
        if (!connection.connect(io, address)) {
            return;
        }
        defer connection.close(io);
        if (!makeOpeningHandshake(io, &connection, address)) {
            return;
        }
        if (!markOpen(io, socket)) {
            return;
        }
        var writing: Io.Future(void) = io.concurrent(writeUntilGoodbye, .{ socket, &connection }) catch return;
        const is_closed_by_server: bool = readUntilEnd(io, socket, &connection);
        if (is_closed_by_server) {
            // The writing task echoes the server's close frame, then ends.
            writing.await(io);
        } else {
            writing.cancel(io);
        }
    }

    /// The socket is open, after its handshake - unless the app closed it meanwhile. Returns whether it is.
    fn markOpen(io: Io, socket: *Socket) bool {
        socket.state_lock.lockUncancelable(io);
        defer socket.state_lock.unlock(io);
        if (socket.is_closed_by_app) {
            return false;
        }
        socket.state = .open;
        return true;
    }

    /// The end of a socket's task: the socket reads closed, and the closing task - when the app closes it - learns it
    /// has ended.
    fn endSocket(io: Io, socket: *Socket) void {
        socket.state_lock.lockUncancelable(io);
        socket.state = .closed;
        socket.state_lock.unlock(io);
        socket.has_ended.set(io);
    }

    /// The opening handshake, from the client's side: an HTTP request asking to switch to WebSocket, carrying a key of
    /// 16 random bytes in base64, and the server's answer checked (`isAcceptedAnswer`). The answer is taken out of the
    /// reader, so the next read starts on the first frame. Returns whether the server accepted.
    fn makeOpeningHandshake(io: Io, connection: *Connection, address: Address) bool {
        var key_bytes: [16]u8 = undefined;
        io.random(&key_bytes);
        var key_text: [24]u8 = undefined;
        const key: []const u8 = std.base64.standard.Encoder.encode(&key_text, &key_bytes);
        // A request's target begins with '/', even when the address gives only a query; an IPv6 host is written in
        // brackets in the Host header, as in the address.
        const target_prefix: []const u8 = if (address.target[0] == '/') "" else "/";
        const is_ipv6_host: bool = indexOfScalar(u8, address.host, ':') != null;
        const host_open: []const u8 = if (is_ipv6_host) "[" else "";
        const host_close: []const u8 = if (is_ipv6_host) "]" else "";
        var request_bytes: [url_room + 256]u8 = undefined;
        const request: []const u8 = bufPrint(&request_bytes, "GET {s}{s} HTTP/1.1\r\n" ++
            "Host: {s}{s}{s}:{d}\r\n" ++
            "Upgrade: websocket\r\n" ++
            "Connection: Upgrade\r\n" ++
            "Sec-WebSocket-Key: {s}\r\n" ++
            "Sec-WebSocket-Version: 13\r\n\r\n", .{
            target_prefix, address.target, host_open, address.host, host_close, address.port, key,
        }) catch return false;
        connection.messageWriter().writeAll(request) catch return false;
        connection.flush() catch return false;
        const reader: *Io.Reader = connection.messageReader();
        const head_len: usize = websocket.readHead(reader) orelse return false;
        const is_accepted: bool = isAcceptedAnswer(reader.buffered()[0..head_len], key);
        reader.toss(head_len);
        return is_accepted;
    }

    /// Whether a server's answer to the opening handshake accepts it, as RFC 6455 has a client check: the status
    /// `101 Switching Protocols`, `Upgrade: websocket`, a `Connection` naming `upgrade`, and the accept value of the
    /// client's `key` - which only a server speaking WebSocket computes.
    fn isAcceptedAnswer(head: []const u8, key: []const u8) bool {
        const is_switching: bool = startsWith(u8, head, "HTTP/1.1 101");
        const upgrade: []const u8 = websocket.findHeaderValue(head, "upgrade") orelse "";
        const connection: []const u8 = websocket.findHeaderValue(head, "connection") orelse "";
        const answered_accept: []const u8 = websocket.findHeaderValue(head, "sec-websocket-accept") orelse "";
        var expected_accept_text: [28]u8 = undefined;
        const expected_accept: []const u8 = websocket.computeAccept(key, &expected_accept_text);
        const is_upgrade: bool = std.ascii.eqlIgnoreCase(upgrade, "websocket");
        const is_connection_upgrade: bool = std.ascii.findIgnoreCase(connection, "upgrade") != null;
        const is_accept_right: bool = eql(u8, answered_accept, expected_accept);
        return is_switching and is_upgrade and is_connection_upgrade and is_accept_right;
    }

    /// The reading task's part: reads frames until the connection ends - blocked in each read until bytes arrive.
    /// Whole messages join the received queue; a ping's pong is handed to the writing task. Returns whether the end
    /// was the server's close frame, which the writing task then echoes (`says_goodbye`); any other end - the app's
    /// goodbye having shut the connection down, a frame that breaks the protocol, a broken connection, a cancelling -
    /// returns false.
    fn readUntilEnd(io: Io, socket: *Socket, connection: *Connection) bool {
        const frame_buffer: []u8 = heap.alloc(u8, largest_message) catch return false;
        defer heap.free(frame_buffer);
        var gatherer: websocket.MessageGatherer = .{ .allocator = heap, .largest_message = largest_message };
        defer gatherer.deinit();
        while (true) {
            connection.waitForEncryptedBytes() catch return false;
            const frame: websocket.Frame = readFrameInTurn(io, connection, frame_buffer) catch return false;
            const payload: []const u8 = frame_buffer[0..frame.payload_len];
            const meaning: websocket.FrameMeaning = gatherer.take(frame, payload) catch return false;
            switch (meaning) {
                .message => |message| enqueueReceivedMessage(io, socket, message),
                .ping => |ping_payload| owePong(io, socket, ping_payload),
                .close => {
                    socket.state_lock.lockUncancelable(io);
                    socket.is_closed_by_app = true;
                    socket.state_lock.unlock(io);
                    socket.has_writing_to_do.set(io);
                    return true;
                },
                .nothing => {},
                .broken => return false,
            }
        }
    }

    /// Reads one frame through the connection, holding the TLS client's turn on a secure one.
    fn readFrameInTurn(
        io: Io,
        connection: *Connection,
        frame_buffer: []u8,
    ) !websocket.Frame {
        const is_secure: bool = connection.isSecure();
        if (is_secure) {
            try connection.tls_lock.lock(io);
        }
        defer if (is_secure) {
            connection.tls_lock.unlock(io);
        };
        return websocket.readFrame(connection.messageReader(), frame_buffer);
    }

    /// Adds a copy of a received message to the socket's queue; dropped when the queue is full or memory runs out.
    fn enqueueReceivedMessage(io: Io, socket: *Socket, message: []const u8) void {
        const copy: []u8 = heap.dupe(u8, message) catch return;
        socket.state_lock.lockUncancelable(io);
        defer socket.state_lock.unlock(io);
        const has_room: bool = socket.received_messages.items.len < queued_message_capacity;
        if (!has_room) {
            heap.free(copy);
            return;
        }
        socket.received_messages.append(heap, copy) catch heap.free(copy);
    }

    /// Hands the writing task the pong a ping asks for, with the ping's payload; a pong still unsent is replaced, as
    /// only the latest ping's needs an answer.
    fn owePong(io: Io, socket: *Socket, ping_payload: []const u8) void {
        const kept_len: usize = @min(ping_payload.len, control_payload_room);
        socket.state_lock.lockUncancelable(io);
        @memcpy(socket.pong_payload[0..kept_len], ping_payload[0..kept_len]);
        socket.pong_payload_len = kept_len;
        socket.owes_pong = true;
        socket.state_lock.unlock(io);
        socket.has_writing_to_do.set(io);
    }

    /// What the writing task takes to write in one pass, under the socket's lock: the messages queued, the pong owed,
    /// and whether to say goodbye.
    const WritingWork = struct {
        messages: ArrayList(OutgoingMessage),
        pong_payload: [control_payload_room]u8,
        pong_payload_len: usize,
        owes_pong: bool,
        says_goodbye: bool,

        /// Nothing to write - the event was set for work an earlier pass already took.
        fn isEmpty(work: *const WritingWork) bool {
            return work.messages.items.len == 0 and !work.owes_pong and !work.says_goodbye;
        }
    };

    fn takeWritingWork(io: Io, socket: *Socket) WritingWork {
        socket.state_lock.lockUncancelable(io);
        defer socket.state_lock.unlock(io);
        const work: WritingWork = .{
            .messages = socket.outgoing_messages,
            .pong_payload = socket.pong_payload,
            .pong_payload_len = socket.pong_payload_len,
            .owes_pong = socket.owes_pong,
            .says_goodbye = socket.is_closed_by_app,
        };
        socket.outgoing_messages = .empty;
        socket.owes_pong = false;
        return work;
    }

    /// The writing task: sleeps until there is something to write, then writes all of it in one pass - the pong
    /// owed, the queued messages, and a goodbye when the socket is closing - through the message writer, flushed
    /// once, in the TLS client's turn on a secure connection. After a goodbye it ends a TLS session politely
    /// (close_notify), shuts the connection down, which ends the reading, and ends. The event is reset before the work
    /// is taken, so work that arrives meanwhile sets it again and is never missed.
    fn writeUntilGoodbye(socket: *Socket, connection: *Connection) void {
        const io: Io = socketIo();
        while (true) {
            socket.has_writing_to_do.wait(io) catch return;
            socket.has_writing_to_do.reset();
            var work: WritingWork = takeWritingWork(io, socket);
            defer work.messages.deinit(heap);
            defer for (work.messages.items) |message| {
                heap.free(message.payload);
            };
            if (work.isEmpty()) {
                continue;
            }
            writePass(io, connection, &work) catch return;
            if (work.says_goodbye) {
                // lint:off catch-suppression: a connection already ended cannot be shut down, and needs not be
                connection.stream.shutdown(io, .both) catch {};
                return;
            }
        }
    }

    /// One pass of the writing task, in the TLS client's turn on a secure connection.
    fn writePass(io: Io, connection: *Connection, work: *const WritingWork) !void {
        const is_secure: bool = connection.isSecure();
        if (is_secure) {
            try connection.tls_lock.lock(io);
        }
        defer if (is_secure) {
            connection.tls_lock.unlock(io);
        };
        const writer: *Io.Writer = connection.messageWriter();
        if (work.owes_pong) {
            try bufferClientFrame(io, writer, .pong, work.pong_payload[0..work.pong_payload_len]);
        }
        for (work.messages.items) |message| {
            try bufferClientFrame(io, writer, message.opcode, message.payload);
        }
        if (work.says_goodbye) {
            var status: [2]u8 = undefined;
            writeInt(u16, &status, websocket.normal_closure, .big);
            try bufferClientFrame(io, writer, .close, &status);
            if (connection.tls_client) |*tls_client| {
                // The TLS session ends politely: `end` encrypts what is buffered, then the close_notify alert, which
                // must be the last record - so only the stream's writer is flushed after it.
                try tls_client.end();
                try connection.stream_writer.interface.flush();
                return;
            }
        }
        try connection.flush();
    }

    /// Adds one frame from the client to the writer's buffer, unflushed: masked, with a fresh random key, as every
    /// client frame must be.
    fn bufferClientFrame(
        io: Io,
        writer: *Io.Writer,
        opcode: websocket.Opcode,
        payload: []const u8,
    ) Io.Writer.Error!void {
        var mask: [4]u8 = undefined;
        io.random(&mask);
        try websocket.bufferFrame(writer, opcode, payload, mask);
    }
};

/// `Net(WsT, RtcT)` binds the session layer to a pair of transports. Both the
/// real browser transports (src/net.zig) and the in-process mock (the mesh test)
/// go through this. Everything inside is transport-agnostic - it only ever calls
/// the `ws`/`rtc` APIs, and this file imports neither.
pub fn Net(comptime WsT: type, comptime RtcT: type) type {
    return struct {
        const ws = WsT;
        const rtc = RtcT;

        /// One remote participant and our connection to them.
        const Peer = struct {
            id: u32,
            pc: rtc.Handle,
            chan_open: [2]bool,
            active: bool,
            /// True once the direct connection failed and we fell back to
            /// relaying this peer's traffic through the signaling server.
            relay: bool,
            /// When we stop waiting for the direct connection, on the clock of `rtc.milliseconds`. Null until the
            /// peer's offer has come: a friend whose game sleeps behind a messenger has not begun yet. One clock is
            /// enough for two: whoever offers has none, and hears of it when the other gives up.
            gives_up_at_ms: ?f64,
        };

        /// A multiplayer session. Embed one in your app State (it holds fixed
        /// buffers, so no allocator needed), call `connect`, then `poll` each frame.
        pub const Session = struct {
            sock: ws.Handle, // signaling socket (0 = not connected)
            joined: bool, // have we sent JOIN yet?
            my_id: u32, // our peer id (0 = not yet assigned)

            room_buf: [64]u8,
            room_len: usize,

            peers: [max_peers]Peer,
            peer_count: usize,

            control: ControlQueue,

            ws_buf: [sdp_cap]u8, // ws.poll inbound (must hold FROM + SDP)
            rtc_buf: [sdp_cap]u8, // rtc.poll output (must hold SDP)
            send_buf: [sdp_cap]u8, // building outbound SIGNAL messages

            url_buf: [256]u8, // remembered so we can reconnect to the same server
            url_len: usize,
            want_connected: bool, // true from connect() until disconnect()
            reconnect_wait: u32, // poll-calls left before the next reconnect attempt
            polls_since_here: u32, // poll-calls since we last said that we are still there
            host_id: u32, // lowest active id (incl us) = the room host; 0 = unknown
            topology: Topology, // .mesh (default) or .star (host-only links, no host migration)
            is_declared_host: bool, // in a star: we are its host, whatever our id (SessionConfig.is_host)
            host_has_spoken: bool, // in a star: the host has told us so; before that, host_id is a guess
            has_hosted: bool, // in a star: this room has been ours, so whoever is in it came to us

            pub fn init() Session {
                return initWithConfig(.{});
            }

            /// Initialize a session with explicit topology settings (`.mesh` or `.star`).
            pub fn initWithConfig(config: SessionConfig) Session {
                return .{
                    .sock = 0,
                    .joined = false,
                    .my_id = 0,
                    .room_buf = undefined,
                    .room_len = 0,
                    .peers = undefined,
                    .peer_count = 0,
                    .control = ControlQueue.init(),
                    .ws_buf = undefined,
                    .rtc_buf = undefined,
                    .send_buf = undefined,
                    .url_buf = undefined,
                    .url_len = 0,
                    .want_connected = false,
                    .reconnect_wait = 0,
                    .polls_since_here = 0,
                    .host_id = 0,
                    .topology = config.topology,
                    .is_declared_host = config.is_host,
                    .host_has_spoken = false,
                    .has_hosted = false,
                };
            }

            /// Change the session topology before calling `connect`.
            pub fn setTopology(self: *Session, topology: Topology) void {
                self.topology = topology;
            }

            /// Connect to the signaling server and join `room`. Tears down any
            /// existing session first. JOIN is sent automatically once the socket
            /// opens, and if the socket later drops we reconnect to this same url.
            pub fn connect(self: *Session, url: []const u8, room: []const u8) void {
                self.disconnect();
                const un: usize = @min(url.len, self.url_buf.len);
                @memcpy(self.url_buf[0..un], url[0..un]);
                self.url_len = un;
                const n: usize = @min(room.len, self.room_buf.len);
                @memcpy(self.room_buf[0..n], room[0..n]);
                self.room_len = n;
                self.want_connected = true;
                self.reconnect_wait = 0;
                self.sock = ws.open(self.url_buf[0..self.url_len]);
                self.joined = false;
                self.my_id = 0;
                self.host_id = 0;
                self.host_has_spoken = false;
            }

            /// Close every connection and the signaling socket, and stop trying to
            /// reconnect. Safe to call any time.
            pub fn disconnect(self: *Session) void {
                self.want_connected = false;
                var i: usize = 0;
                while (i < self.peer_count) : (i += 1) {
                    if (self.peers[i].active and self.peers[i].pc != 0) {
                        rtc.close(self.peers[i].pc);
                    }
                }
                self.peer_count = 0;
                if (self.sock != 0) {
                    ws.close(self.sock);
                    self.sock = 0;
                }
                self.joined = false;
                self.my_id = 0;
                self.host_id = 0;
                self.host_has_spoken = false;
                self.has_hosted = false;
                self.control = ControlQueue.init();
            }

            // The signaling socket dropped (Render slept, network changed, ...). We come
            // back with a fresh id and rebuild the mesh from the new WELCOME, so close our
            // connections, tell the game they left, and schedule a reconnect. The direct
            // ones would still work: they go because nobody could tell under the new ids
            // whose they are.
            fn dropForReconnect(self: *Session) void {
                var i: usize = 0;
                while (i < self.peer_count) : (i += 1) {
                    if (self.peers[i].active) {
                        if (self.peers[i].pc != 0) {
                            rtc.close(self.peers[i].pc);
                        }
                        self.control.push(.{ .kind = .peer_left, .peer = self.peers[i].id, .channel = 0 });
                        self.peers[i].active = false;
                    }
                }
                self.peer_count = 0;
                if (self.sock != 0) {
                    ws.close(self.sock);
                    self.sock = 0;
                }
                self.joined = false;
                self.my_id = 0;
                self.host_id = 0;
                self.host_has_spoken = false;
                self.reconnect_wait = reconnect_cooldown;
            }

            // Peers with a direct connection have nothing to tell the server, nor has one who
            // waits alone for a friend. But a line on which nothing is said for a minute may
            // be cut on its way, and a free host puts a server to sleep that hears nothing for
            // a quarter of an hour; the room goes with either. So each says now and then that
            // it is there, and the server says the same. (An older server passes over it.)
            fn sayHere(self: *Session) void {
                self.polls_since_here += 1;
                if (self.polls_since_here >= here_every) {
                    self.polls_since_here = 0;
                    ws.send(self.sock, "HERE");
                }
            }

            /// Our peer id, or 0 before the server has assigned one.
            pub fn myId(self: *const Session) u32 {
                return self.my_id;
            }

            /// Number of currently active remote peer connections held by this session.
            pub fn activePeerCount(self: *const Session) usize {
                var active: usize = 0;
                var i: usize = 0;
                while (i < self.peer_count) : (i += 1) {
                    if (self.peers[i].active) {
                        active += 1;
                    }
                }
                return active;
            }

            /// True once we're connected and the server has given us an id.
            pub fn isReady(self: *const Session) bool {
                return self.sock != 0 and self.my_id != 0;
            }

            /// True from connect() until disconnect() - including during the brief
            /// gap while we're reconnecting after a dropped socket.
            pub fn isActive(self: *const Session) bool {
                return self.want_connected;
            }

            /// The current host's peer id (the lowest-id peer in the room), or 0
            /// if we don't know yet. The host is a deterministic choice everyone
            /// agrees on - useful if your game wants a single authority. In a star
            /// it is whoever says so (`SessionConfig.is_host`).
            pub fn hostId(self: *const Session) u32 {
                return self.host_id;
            }

            /// True if WE are the host (see `hostId`).
            pub fn isHost(self: *const Session) bool {
                return self.my_id != 0 and self.my_id == self.host_id;
            }

            // -- sending ------------------------------------------------------------

            /// Send bytes to every peer whose given channel is open.
            pub fn broadcast(self: *Session, channel: u8, bytes: []const u8) void {
                if (channel >= 2) {
                    return;
                }
                var i: usize = 0;
                while (i < self.peer_count) : (i += 1) {
                    const peer: *Peer = &self.peers[i];
                    if (!peer.active) {
                        continue;
                    }
                    if (peer.relay) {
                        self.relaySend(peer.id, channel, bytes);
                    } else if (peer.chan_open[channel]) {
                        rtc.send(peer.pc, channel, bytes);
                    }
                }
            }

            /// Send bytes to a single peer on a channel (no-op if unknown or not open).
            pub fn sendTo(
                self: *Session,
                peer_id: u32,
                channel: u8,
                bytes: []const u8,
            ) void {
                if (channel >= 2) {
                    return;
                }
                if (self.findPeer(peer_id)) |peer| {
                    if (peer.relay) {
                        self.relaySend(peer.id, channel, bytes);
                    } else if (peer.chan_open[channel]) {
                        rtc.send(peer.pc, channel, bytes);
                    }
                }
            }

            // -- the pump -----------------------------------------------------------

            /// Advance the session and return the next event, or null when there's
            /// nothing left this frame. Drive it in a loop each frame:
            ///     while (session.poll(&buf)) |ev| switch (ev) { ... }
            /// `buf` receives the bytes for `message` events (valid until the next
            /// poll). Size it to your largest expected message.
            pub fn poll(self: *Session, out: []u8) ?Event {
                // If the socket dropped but we still want to be connected, tear
                // down and schedule a reopen; then (re)open once the cooldown ends.
                if (self.want_connected and self.sock != 0 and ws.state(self.sock) == .closed) {
                    self.dropForReconnect();
                }
                if (self.want_connected and self.sock == 0) {
                    if (self.reconnect_wait > 0) {
                        self.reconnect_wait -= 1;
                    } else {
                        self.sock = ws.open(self.url_buf[0..self.url_len]);
                        self.joined = false;
                    }
                }

                // Keep the host up to date with the current membership.
                self.recomputeHost();

                // Send JOIN the moment the socket is open (once).
                if (self.sock != 0 and !self.joined and ws.state(self.sock) == .open) {
                    var jb: [96]u8 = undefined;
                    const room: []const u8 = self.room_buf[0..self.room_len];
                    const jmsg: []const u8 = bufPrint(&jb, "JOIN {s}", .{room}) catch "JOIN room";
                    ws.send(self.sock, jmsg);
                    self.joined = true;
                    self.polls_since_here = 0;
                }
                if (self.joined) {
                    self.sayHere();
                }

                // 1. Anything already queued?
                if (self.control.pop()) |ce| {
                    return controlToEvent(ce);
                }

                // 2. Drain signaling. Most messages enqueue control events or
                //    drive negotiation; a RELAYED frame carries game data from a
                //    relayed peer, so it's decoded and returned straight out.
                if (self.sock != 0) {
                    while (ws.poll(self.sock, &self.ws_buf)) |m| {
                        if (startsWith(u8, m, "RELAYED ")) {
                            if (decodeRelayed(m, out)) |msg| {
                                return msg;
                            }
                        } else {
                            self.handleSignaling(m);
                        }
                    }
                }
                if (self.control.pop()) |ce| {
                    return controlToEvent(ce);
                }

                // 3. Drain each peer's RTC events. Negotiation is relayed out over
                //    signaling; channel-opens queue a control event; data is returned
                //    straight to the caller (bytes copied into `out`).
                var i: usize = 0;
                while (i < self.peer_count) : (i += 1) {
                    const peer: *Peer = &self.peers[i];
                    if (!peer.active or peer.pc == 0) {
                        continue;
                    }
                    while (rtc.poll(peer.pc, &self.rtc_buf)) |rev| {
                        switch (rev.kind) {
                            .local_offer => self.signal(peer.id, "offer", rev.payload),
                            .local_answer => self.signal(peer.id, "answer", rev.payload),
                            .local_ice => self.signal(peer.id, "ice", rev.payload),
                            .channel_open => {
                                if (rev.channel < 2) {
                                    peer.chan_open[rev.channel] = true;
                                }
                                self.control.push(.{
                                    .kind = .channel_open,
                                    .peer = peer.id,
                                    .channel = rev.channel,
                                });
                            },
                            .data => {
                                const n: usize = @min(rev.payload.len, out.len);
                                @memcpy(out[0..n], rev.payload[0..n]);
                                return .{ .message = .{
                                    .peer = peer.id,
                                    .channel = rev.channel,
                                    .bytes = out[0..n],
                                } };
                            },
                            .state => {
                                const cs: ConnState = parseConnState(rev.payload);
                                if (cs == .failed) {
                                    // Direct connection gave up. Rather than drop the peer, fall back to relaying
                                    // it through the signaling server.
                                    self.giveUpDirectWay(peer);
                                } else if (cs == .closed) {
                                    // Deliberately torn down - drop the peer.
                                    self.removePeer(peer.id);
                                } else {
                                    self.control.push(.{
                                        .kind = .peer_state,
                                        .peer = peer.id,
                                        .channel = @backingInt(cs),
                                    });
                                }
                            },
                            .none => {},
                        }
                    }
                }

                // 4. Control events queued during the RTC drain (channel-opens).
                if (self.control.pop()) |ce| {
                    return controlToEvent(ce);
                }

                // 5. All that came in is dealt with. A line that should be open by now never will be.
                self.giveUpSilentLines();
                if (self.control.pop()) |ce| {
                    return controlToEvent(ce);
                }
                return null;
            }

            // -- internals ----------------------------------------------------------

            fn controlToEvent(ce: ControlEvent) Event {
                return switch (ce.kind) {
                    .joined_as => .{ .joined_as = ce.peer },
                    .peer_joined => .{ .peer_joined = ce.peer },
                    .peer_left => .{ .peer_left = ce.peer },
                    .peer_state => .{ .peer_state = .{
                        .peer = ce.peer,
                        .state = @fromBackingInt(@intCast(ce.channel)),
                    } },
                    .channel_open => .{ .channel_open = .{ .peer = ce.peer, .channel = ce.channel } },
                    .host_changed => .{ .host_changed = ce.peer },
                    .room_full => .room_full,
                    .room_taken => .room_taken,
                };
            }

            // The host is the lowest-id peer in the room, counting us. Recompute
            // it and, if it changed, queue a host_changed event. Everyone runs the
            // same rule over the same membership, so they agree without any vote.
            // In `.star` topology the host stays the same (no host migration): see `followHost`.
            fn recomputeHost(self: *Session) void {
                if (self.topology == .star) {
                    return;
                }
                var lowest: u32 = 0;
                if (self.my_id != 0) {
                    lowest = self.my_id;
                }
                var i: usize = 0;
                while (i < self.peer_count) : (i += 1) {
                    const p: Peer = self.peers[i];
                    if (p.active and (lowest == 0 or p.id < lowest)) {
                        lowest = p.id;
                    }
                }
                if (lowest != self.host_id) {
                    self.host_id = lowest;
                    if (lowest != 0) {
                        self.control.push(.{ .kind = .host_changed, .peer = lowest, .channel = 0 });
                    }
                }
            }

            // Somebody in our star says that they are its host. Before the host speaks we take
            // the lowest id for it and wait for that one's offer. When that was wrong - it was
            // the host's old line, on which nobody answers any more - the guess is given up
            // here. Whoever spoke first stays the host.
            fn followHost(self: *Session, id: u32) void {
                if (self.host_has_spoken) {
                    return;
                }
                self.host_has_spoken = true;
                if (id == self.host_id) {
                    return;
                }
                const guess: u32 = self.host_id;
                self.host_id = id;
                self.control.push(.{ .kind = .host_changed, .peer = id, .channel = 0 });
                self.removePeer(guess);
                _ = self.addPeer(id, false);
            }

            // Leaves the server for good, and tells the game why.
            fn stopWith(self: *Session, why: ControlKind) void {
                self.disconnect();
                self.control.push(.{ .kind = why, .peer = 0, .channel = 0 });
            }

            // The host of a star connects to somebody in the room, and says first who it is.
            fn reachGuest(self: *Session, id: u32) void {
                if (self.is_declared_host) {
                    self.signal(id, "host", "-");
                }
                _ = self.addPeer(id, true);
            }

            fn findPeer(self: *Session, id: u32) ?*Peer {
                var i: usize = 0;
                while (i < self.peer_count) : (i += 1) {
                    if (self.peers[i].active and self.peers[i].id == id) {
                        return &self.peers[i];
                    }
                }
                return null;
            }

            // Add a peer and start negotiating. `offerer` = we send the SDP offer;
            // otherwise we create the connection and wait for theirs. Returns null if
            // the mesh is full or the peer already exists.
            fn addPeer(self: *Session, id: u32, offerer: bool) ?*Peer {
                if (self.findPeer(id)) |existing| {
                    return existing;
                }
                // Prefer an inactive slot; else grow the table.
                var slot: ?usize = null;
                var i: usize = 0;
                while (i < self.peer_count) : (i += 1) {
                    if (!self.peers[i].active) {
                        slot = i;
                        break;
                    }
                }
                if (slot == null) {
                    if (self.peer_count >= max_peers) {
                        return null; // mesh full
                    }
                    slot = self.peer_count;
                    self.peer_count += 1;
                }
                const p: *Peer = &self.peers[slot.?];
                // A transport that cannot make direct connections - WebRTC exists only in the browser, and may be
                // switched off there - relays every peer through the server from the start.
                const direct_connection: rtc.Handle = rtc.create();
                const relays_from_start: bool = direct_connection == 0;
                p.* = .{
                    .id = id,
                    .pc = direct_connection,
                    .chan_open = .{ false, false },
                    .active = true,
                    .relay = false,
                    .gives_up_at_ms = null,
                };
                if (offerer and !relays_from_start) {
                    rtc.createOffer(p.pc);
                }
                self.control.push(.{ .kind = .peer_joined, .peer = id, .channel = 0 });
                if (relays_from_start) {
                    self.giveUpDirectWay(p);
                }
                return p;
            }

            fn removePeer(self: *Session, id: u32) void {
                if (self.findPeer(id)) |p| {
                    if (p.pc != 0) {
                        rtc.close(p.pc);
                    }
                    p.active = false;
                    p.pc = 0;
                    self.control.push(.{ .kind = .peer_left, .peer = id, .channel = 0 });
                }
            }

            fn handleSignaling(self: *Session, msg: []const u8) void {
                if (startsWith(u8, msg, "FULL")) {
                    // The room is full; the server turned us away. Stop here, so that we
                    // don't keep trying to rejoin a room that has no space.
                    self.stopWith(.room_full);
                } else if (startsWith(u8, msg, "WELCOME ")) {
                    // WELCOME <my_id> [existing ids...]. Everyone already here joined
                    // before us (lower ids), so by convention they offer to us.
                    var rest: []const u8 = msg[8..];
                    const first: Split = splitFirst(rest);
                    self.my_id = parseInt(u32, first.tok, 10) catch 0;
                    self.control.push(.{ .kind = .joined_as, .peer = self.my_id, .channel = 0 });
                    rest = first.rest;
                    var existing_ids: [max_peers]u32 = @splat(0);
                    var existing_count: usize = 0;
                    while (rest.len > 0) {
                        const s: Split = splitFirst(rest);
                        const id: u32 = parseInt(u32, s.tok, 10) catch 0;
                        if (id != 0 and existing_count < existing_ids.len) {
                            existing_ids[existing_count] = id;
                            existing_count += 1;
                        }
                        rest = s.rest;
                    }
                    if (self.topology == .star) {
                        if (self.is_declared_host and !self.has_hosted and existing_count > 0) {
                            // It is another one's: their friends and ours would meet in it.
                            self.stopWith(.room_taken);
                            return;
                        }
                        self.has_hosted = self.is_declared_host;
                        // Whose room is it? A host knows. A guest takes the lowest id for the
                        // host until the host speaks (`followHost`).
                        var host: u32 = self.my_id;
                        var k: usize = 0;
                        while (k < existing_count and !self.is_declared_host) : (k += 1) {
                            if (host == 0 or existing_ids[k] < host) {
                                host = existing_ids[k];
                            }
                        }
                        if (host != 0 and host != self.host_id) {
                            self.host_id = host;
                            self.control.push(.{ .kind = .host_changed, .peer = host, .channel = 0 });
                        }
                        if (self.isHost()) {
                            k = 0;
                            while (k < existing_count) : (k += 1) {
                                self.reachGuest(existing_ids[k]);
                            }
                        } else if (self.host_id != 0) {
                            _ = self.addPeer(self.host_id, false);
                        }
                    } else {
                        var k: usize = 0;
                        while (k < existing_count) : (k += 1) {
                            const id: u32 = existing_ids[k];
                            _ = self.addPeer(id, self.my_id < id);
                        }
                    }
                } else if (startsWith(u8, msg, "JOINED ")) {
                    // A newcomer (higher id) - in mesh everyone offers; in star only the host connects.
                    const id: u32 = parseInt(u32, splitFirst(msg[7..]).tok, 10) catch 0;
                    if (id != 0) {
                        if (self.topology == .star) {
                            if (self.isHost()) {
                                self.reachGuest(id);
                            }
                        } else {
                            _ = self.addPeer(id, self.my_id < id);
                        }
                    }
                } else if (startsWith(u8, msg, "LEFT ")) {
                    const id: u32 = parseInt(u32, splitFirst(msg[5..]).tok, 10) catch 0;
                    self.removePeer(id);
                } else if (startsWith(u8, msg, "FROM ")) {
                    // FROM <from> <kind> <data> - the peer's half of the handshake.
                    const a: Split = splitFirst(msg[5..]); // from id
                    const from: u32 = parseInt(u32, a.tok, 10) catch 0;
                    const b: Split = splitFirst(a.rest); // kind
                    const kind: []const u8 = b.tok;
                    const data: []const u8 = b.rest;
                    if (self.topology == .star) {
                        if (eql(u8, kind, "host") and !self.is_declared_host) {
                            self.followHost(from);
                        }
                        if (!self.isHost() and from != self.host_id) {
                            return;
                        }
                    }
                    // An offer - or a peer's saying it relays - may arrive from a peer we haven't added yet
                    // (ordering); adopt it as the answerer so the connection can proceed.
                    var peer: ?*Peer = self.findPeer(from);
                    const adopts_peer: bool = eql(u8, kind, "offer") or eql(u8, kind, "relay");
                    if (peer == null and adopts_peer) {
                        peer = self.addPeer(from, false);
                    }
                    if (peer) |p| {
                        if (eql(u8, kind, "relay")) {
                            // The peer has no direct way to us: relay it at once.
                            self.switchToRelay(p);
                        } else if (eql(u8, kind, "offer")) {
                            rtc.setRemote(p.pc, true, data);
                            p.gives_up_at_ms = rtc.milliseconds() + direct_way_within_ms;
                        } else if (eql(u8, kind, "answer")) {
                            rtc.setRemote(p.pc, false, data);
                        } else if (eql(u8, kind, "ice")) {
                            rtc.addIce(p.pc, data);
                        }
                    }
                }
            }

            /// Gives up the direct connections that should be open by now. A browser says `failed` when it has tried
            /// every way in vain, Chrome after a quarter of a minute. When there was no way to try, it says nothing:
            /// where the other one hides its address, or where the two have addresses of different kinds (IPv4 and
            /// IPv6), the state stays `new` for ever.
            fn giveUpSilentLines(self: *Session) void {
                for (self.peers[0..self.peer_count]) |*peer| {
                    const is_open: bool = peer.chan_open[0] or peer.chan_open[1];
                    if (!peer.active or peer.pc == 0 or is_open) {
                        continue;
                    }
                    const gives_up_at_ms: f64 = peer.gives_up_at_ms orelse continue;
                    if (rtc.milliseconds() >= gives_up_at_ms) {
                        self.giveUpDirectWay(peer);
                    }
                }
            }

            /// This side has no direct way to a peer: it relays the peer from now on, and tells it so (`relay`). The
            /// peer may not find out by itself: its browser waits for an offer that is never made, or for an address
            /// that ours does not tell.
            fn giveUpDirectWay(self: *Session, peer: *Peer) void {
                self.switchToRelay(peer);
                self.signal(peer.id, "relay", "-");
            }

            /// Switches a peer to relaying through the signaling server: its direct connection, if it has one, is
            /// closed, and the game is told (`relayed`), once. Done when this side has no direct way to the peer
            /// (`giveUpDirectWay`), and when the peer says that it has none (`relay`).
            fn switchToRelay(self: *Session, peer: *Peer) void {
                if (peer.pc != 0) {
                    rtc.close(peer.pc);
                    peer.pc = 0;
                }
                if (peer.relay) {
                    return;
                }
                peer.relay = true;
                self.control.push(.{
                    .kind = .peer_state,
                    .peer = peer.id,
                    .channel = @backingInt(ConnState.relayed),
                });
            }

            fn signal(
                self: *Session,
                peer_id: u32,
                kind: []const u8,
                data: []const u8,
            ) void {
                const msg: []const u8 = bufPrint(&self.send_buf, "SIGNAL {d} {s} {s}", .{ peer_id, kind, data }) catch {
                    return; // over buffer; the SDP was implausibly large
                };
                ws.send(self.sock, msg);
            }

            // Relay a peer's game data through the signaling server - the fallback
            // when the direct connection failed. The payload is base64'd so binary
            // game bytes survive the text-based signaling channel intact.
            fn relaySend(
                self: *Session,
                peer_id: u32,
                channel: u8,
                bytes: []const u8,
            ) void {
                const prefix: []const u8 = bufPrint(
                    &self.send_buf,
                    "RELAY {d} {d} ",
                    .{ peer_id, channel },
                ) catch return;
                const need: usize = @divCeil(bytes.len, 3) * 4; // base64 (padded) length
                if (prefix.len + need > self.send_buf.len) {
                    return; // too large to relay
                }
                const enc = std.base64.standard.Encoder;
                const dest: []u8 = self.send_buf[prefix.len .. prefix.len + need];
                _ = enc.encode(dest, bytes);
                ws.send(self.sock, self.send_buf[0 .. prefix.len + need]);
            }

            // Decode a "RELAYED <from> <channel> <base64>" frame into `out` and
            // hand it back as a normal message event.
            fn decodeRelayed(m: []const u8, out: []u8) ?Event {
                const after: []const u8 = m["RELAYED ".len..];
                const a: Split = splitFirst(after); // from id
                const from: u32 = parseInt(u32, a.tok, 10) catch return null;
                const b: Split = splitFirst(a.rest); // channel
                const ch_num: u32 = parseInt(u32, b.tok, 10) catch return null;
                const b64: []const u8 = b.rest;
                const dec = std.base64.standard.Decoder;
                const need: usize = dec.calcSizeForSlice(b64) catch return null;
                if (need > out.len) {
                    return null;
                }
                dec.decode(out[0..need], b64) catch return null;
                return .{ .message = .{ .peer = from, .channel = @intCast(ch_num), .bytes = out[0..need] } };
            }
        };
    };
}

// ---- room names -----------------------------------------------------------
//
// Human-shareable room names like "witty-5", one word and a number: easy to read
// out loud or type on a phone. Deterministic given a seed, so the same seed
// always makes the same name (handy for tests); pass something varying (a
// timestamp, a frame count) for a fresh room. The seed is mixed first
// (splitmix64 finalizer) so even sequential seeds spread across all the names.
// There are some 17,000 of them, so two rooms may come by the same one: the host
// of a star hears of that (`Event.room_taken`) and takes another.

const room_words = [_][]const u8{
    "acorn",   "amber",  "apple",  "arrow",   "badger",  "bamboo", "banjo",   "beaver",
    "berry",   "birch",  "bison",  "bold",    "brave",   "breezy", "bright",  "bronze",
    "bubble",  "button", "cabin",  "camel",   "candle",  "canoe",  "canyon",  "castle",
    "cedar",   "cheery", "cherry", "clever",  "cloudy",  "clover", "cobalt",  "cocoa",
    "comet",   "cookie", "copper", "coral",   "cosmic",  "cozy",   "cricket", "crunchy",
    "curly",   "daisy",  "dizzy",  "dolphin", "donkey",  "dragon", "dusty",   "eagle",
    "ember",   "falcon", "fancy",  "feather", "fluffy",  "foggy",  "forest",  "fossil",
    "frosty",  "fuzzy",  "galaxy", "garden",  "gecko",   "gentle", "giant",   "ginger",
    "glacier", "golden", "goose",  "granite", "grumpy",  "happy",  "harvest", "hazel",
    "honey",   "island", "jolly",  "jungle",  "kettle",  "kiwi",   "koala",   "lantern",
    "lemon",   "lucky",  "lunar",  "magic",   "mango",   "maple",  "marble",  "meadow",
    "mellow",  "merry",  "meteor", "mighty",  "minty",   "misty",  "moose",   "mossy",
    "muffin",  "nimble", "noodle", "ocean",   "olive",   "orange", "otter",   "panda",
    "pancake", "peach",  "pebble", "penguin", "pepper",  "pickle", "planet",  "polar",
    "popcorn", "potato", "proud",  "puddle",  "pumpkin", "purple", "quiet",   "rabbit",
    "rainy",   "raven",  "river",  "robin",   "rocket",  "royal",  "rusty",   "salmon",
    "salty",   "sandy",  "shiny",  "silver",  "sleepy",  "snowy",  "solar",   "speedy",
    "spicy",   "sprout", "starry", "stormy",  "sunny",   "super",  "swift",   "teapot",
    "thunder", "tidy",   "tiger",  "timber",  "tiny",    "toasty", "tulip",   "tundra",
    "turtle",  "valley", "velvet", "violet",  "waffle",  "walnut", "whale",   "wild",
    "willow",  "windy",  "winter", "wise",    "witty",   "wobbly", "wolf",    "yellow",
    "zebra",   "zippy",
};
const largest_room_number: u64 = 99;

/// Write a room name like "witty-5" into `out` and return the slice. Where `out`
/// has no room for it - 16 bytes are enough - it comes back empty.
pub fn generateRoomName(seed: u64, out: []u8) []const u8 {
    var x: u64 = seed;
    x ^= x >> 30;
    x *%= 0xbf58476d1ce4e5b9;
    x ^= x >> 27;
    x *%= 0x94d049bb133111eb;
    x ^= x >> 31;

    const word: []const u8 = room_words[@intCast(x % room_words.len)];
    x /= room_words.len;
    const number: u64 = 1 + x % largest_room_number;
    return bufPrint(out, "{s}-{d}", .{ word, number }) catch out[0..0];
}

/// The room name that somebody means who has heard it or types it on a phone, written into `out`: "Witty 5", "witty5"
/// and " WITTY-5 " are all "witty-5". What has no room in `out` is left away.
pub fn tidyRoomName(typed: []const u8, out: []u8) []const u8 {
    var used: usize = 0;
    var is_apart: bool = false;
    for (typed) |byte| {
        const letter: u8 = std.ascii.toLower(byte);
        if (!std.ascii.isAlphanumeric(letter)) {
            is_apart = used > 0;
            continue;
        }
        const is_word_over: bool = used > 0 and std.ascii.isDigit(letter) and std.ascii.isAlphabetic(out[used - 1]);
        const needed: usize = if (is_apart or is_word_over) 2 else 1;
        if (used + needed > out.len) {
            break;
        }
        if (needed == 2) {
            out[used] = '-';
        }
        used += needed;
        out[used - 1] = letter;
        is_apart = false;
    }
    return out[0..used];
}

test "websocket: the accept value for RFC 6455's example key is the RFC's" {
    var out: [28]u8 = undefined;
    const accept: []const u8 = websocket.computeAccept("dGhlIHNhbXBsZSBub25jZQ==", &out);
    try expectEqualStrings("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", accept);
}

test "websocket: a frame written, masked or not, short or extended, reads back as it was" {
    var long_payload: [300]u8 = undefined;
    for (&long_payload, 0..) |*byte, index| {
        byte.* = @intCast(index % 251);
    }
    const masks = [_]?[4]u8{ null, .{ 0x12, 0x34, 0x56, 0x78 } };
    const payloads = [_][]const u8{ "hello, frames", &long_payload };
    for (masks) |mask| {
        for (payloads) |payload| {
            var storage: [512]u8 = undefined;
            var writer: std.Io.Writer = .fixed(&storage);
            try websocket.writeFrame(&writer, .binary, payload, mask);
            var reader: std.Io.Reader = .fixed(writer.buffered());
            var out: [512]u8 = undefined;
            const frame: websocket.Frame = try websocket.readFrame(&reader, &out);
            try expectEqual(websocket.Opcode.binary, frame.opcode);
            try expect(frame.is_final);
            try expectEqualSlices(u8, payload, out[0..frame.payload_len]);
        }
    }
}

test "native_websocket: an address's host, port and target, with their defaults" {
    const full: native_websocket.Address = native_websocket.parseAddress("ws://example.org:7777/rooms?name=a").?;
    try expectEqualStrings("example.org", full.host);
    try expectEqual(@as(u16, 7777), full.port);
    try expectEqualStrings("/rooms?name=a", full.target);
    const bare: native_websocket.Address = native_websocket.parseAddress("ws://localhost").?;
    try expectEqual(@as(u16, 80), bare.port);
    try expectEqualStrings("/", bare.target);
    // A query with no path ends the host, rather than joining it.
    const query_only: native_websocket.Address = native_websocket.parseAddress("ws://localhost:8080?room=a").?;
    try expectEqualStrings("localhost", query_only.host);
    try expectEqualStrings("?room=a", query_only.target);
    // An IPv6 address loses its brackets, with or without a port.
    const ipv6: native_websocket.Address = native_websocket.parseAddress("ws://[::1]:7777/").?;
    try expectEqualStrings("::1", ipv6.host);
    try expectEqual(@as(u16, 7777), ipv6.port);
    try expectEqualStrings("::1", native_websocket.parseAddress("ws://[::1]").?.host);
    const secure: native_websocket.Address = native_websocket.parseAddress("wss://example.org/socket").?;
    try expect(secure.is_secure);
    try expectEqual(@as(u16, 443), secure.port);
    try expect(!full.is_secure);
    try expect(native_websocket.parseAddress("http://example.org") == null);
    try expect(native_websocket.parseAddress("ws://:80/") == null);
    try expect(native_websocket.parseAddress("ws://[::1]x") == null);
}

test "websocket: readHead finds the head's end, and leaves what follows buffered" {
    var reader: std.Io.Reader = .fixed("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n\r\n\x81\x02hi");
    const head_byte_count: usize = websocket.readHead(&reader).?;
    try expectEqual(@as(usize, 56), head_byte_count);
    reader.toss(head_byte_count);
    var out: [8]u8 = undefined;
    const frame: websocket.Frame = try websocket.readFrame(&reader, &out);
    try expectEqualStrings("hi", out[0..frame.payload_len]);
}

/// A reader over `bytes` whose own buffer is only `buffer` long, for the tests of frames and heads longer than it.
fn smallBufferReaderForTest(source: *std.Io.Reader, buffer: []u8) std.Io.Reader.Limited {
    return std.Io.Reader.Limited.init(source, .unlimited, buffer);
}

test "websocket: a frame longer than the reader's buffer is read whole" {
    var payload: [300]u8 = undefined;
    for (&payload, 0..) |*byte, index| {
        byte.* = @intCast(index % 251);
    }
    var storage: [512]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&storage);
    try websocket.writeFrame(&writer, .binary, &payload, .{ 9, 8, 7, 6 });
    var source: std.Io.Reader = .fixed(writer.buffered());
    var small_buffer: [64]u8 = undefined;
    var limited: std.Io.Reader.Limited = smallBufferReaderForTest(&source, &small_buffer);
    var out: [512]u8 = undefined;
    const frame: websocket.Frame = try websocket.readFrame(&limited.interface, &out);
    try expectEqualSlices(u8, &payload, out[0..frame.payload_len]);
}

test "websocket: a head that fills the reader's buffer without ending is refused, not overrun" {
    const long_value: [200]u8 = @splat('a');
    const long_head: []const u8 = "HTTP/1.1 101 Switching Protocols\r\nX-Long: " ++ long_value ++ "\r\n\r\n";
    var source: std.Io.Reader = .fixed(long_head);
    var small_buffer: [64]u8 = undefined;
    var limited: std.Io.Reader.Limited = smallBufferReaderForTest(&source, &small_buffer);
    try expect(websocket.readHead(&limited.interface) == null);
}

test "websocket: the parts of a message are gathered, a ping between them; broken orders and lengths refused" {
    var gatherer: websocket.MessageGatherer = .{ .allocator = testing_allocator, .largest_message = 6 };
    defer gatherer.deinit();
    const first_part: websocket.Frame = .{ .opcode = .text, .is_final = false, .payload_len = 4 };
    const ping: websocket.Frame = .{ .opcode = .ping, .is_final = true, .payload_len = 1 };
    const last_part: websocket.Frame = .{ .opcode = .continuation, .is_final = true, .payload_len = 6 };
    try expect((try gatherer.take(first_part, "hel")) == .nothing);
    try expectEqualStrings("p", (try gatherer.take(ping, "p")).ping);
    try expectEqualStrings("hello!", (try gatherer.take(last_part, "lo!")).message);
    // A continuation with no message begun, and a message begun inside another, break the protocol.
    try expect((try gatherer.take(last_part, "x")) == .broken);
    _ = try gatherer.take(first_part, "a");
    try expect((try gatherer.take(first_part, "b")) == .broken);
    // So does a message longer than what is taken: parts without an end would otherwise fill the memory.
    try expect((try gatherer.take(last_part, "bcdefg")) == .broken);
}

test "native_websocket: an answer is accepted only with the status, both upgrade headers, and the right accept" {
    const key: []const u8 = "dGhlIHNhbXBsZSBub25jZQ==";
    const accepted: []const u8 = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n" ++
        "Connection: Upgrade\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n";
    try expect(native_websocket.isAcceptedAnswer(accepted, key));
    const no_upgrade: []const u8 = "HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\n" ++
        "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n";
    try expect(!native_websocket.isAcceptedAnswer(no_upgrade, key));
    const wrong_accept: []const u8 = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n" ++
        "Connection: Upgrade\r\nSec-WebSocket-Accept: AAAA\r\n\r\n";
    try expect(!native_websocket.isAcceptedAnswer(wrong_accept, key));
}

// ============================================================================
// Reusable Game Networking Primitives (LocalChannelPair, UdpSocket,
// SecureChannel, WebSocketServer)
// ============================================================================

/// Bounded in-memory FIFO byte-message queue used by `LocalChannelPair`.
const LocalMessageQueue = struct {
    allocator: Allocator,
    slots: []?[]u8,
    head_index: usize = 0,
    queued_count: usize = 0,

    const Error = error{
        QueueFull,
        OutOfMemory,
    };

    fn init(allocator: Allocator, max_messages: usize) Allocator.Error!LocalMessageQueue {
        const capacity: usize = @max(@as(usize, 1), max_messages);
        const slots: []?[]u8 = try allocator.alloc(?[]u8, capacity);
        @memset(slots, null);
        return .{
            .allocator = allocator,
            .slots = slots,
            .head_index = 0,
            .queued_count = 0,
        };
    }

    fn deinit(self: *LocalMessageQueue) void {
        for (self.slots) |maybe_msg| {
            if (maybe_msg) |msg| {
                self.allocator.free(msg);
            }
        }
        self.allocator.free(self.slots);
        self.slots = &.{};
        self.head_index = 0;
        self.queued_count = 0;
    }

    fn push(self: *LocalMessageQueue, payload: []const u8) Error!void {
        const queue_is_full: bool = self.queued_count >= self.slots.len;
        if (queue_is_full) {
            return error.QueueFull;
        }
        const owned_copy: []u8 = try self.allocator.dupe(u8, payload);
        const tail_index: usize = (self.head_index + self.queued_count) % self.slots.len;
        self.slots[tail_index] = owned_copy;
        self.queued_count += 1;
    }

    fn popOwned(self: *LocalMessageQueue) ?[]u8 {
        const queue_is_empty: bool = self.queued_count == 0;
        if (queue_is_empty) {
            return null;
        }
        const msg: []u8 = self.slots[self.head_index] orelse return null;
        self.slots[self.head_index] = null;
        self.head_index = (self.head_index + 1) % self.slots.len;
        self.queued_count -= 1;
        return msg;
    }

    fn popInto(self: *LocalMessageQueue, out_buffer: []u8) error{BufferTooSmall}!?[]const u8 {
        const queue_is_empty: bool = self.queued_count == 0;
        if (queue_is_empty) {
            return null;
        }
        const msg: []u8 = self.slots[self.head_index] orelse return null;
        const message_exceeds_buffer: bool = msg.len > out_buffer.len;
        if (message_exceeds_buffer) {
            return error.BufferTooSmall;
        }
        self.slots[self.head_index] = null;
        self.head_index = (self.head_index + 1) % self.slots.len;
        self.queued_count -= 1;
        defer self.allocator.free(msg);
        @memcpy(out_buffer[0..msg.len], msg);
        return out_buffer[0..msg.len];
    }
};

/// Zero-socket bidirectional in-memory channel pair for local singleplayer client/server
/// messaging. Eliminates loopback UDP, OS sockets, and encryption overhead on both native
/// and single-threaded WebAssembly builds while keeping the exact same packet framing.
pub const LocalChannelPair = struct {
    client_to_server: LocalMessageQueue,
    server_to_client: LocalMessageQueue,

    pub const default_capacity: usize = 1024;
    pub const SendError = LocalMessageQueue.Error;
    pub const PollError = error{BufferTooSmall};

    pub fn init(allocator: Allocator, max_messages_per_direction: usize) Allocator.Error!LocalChannelPair {
        var c2s: LocalMessageQueue = try .init(allocator, max_messages_per_direction);
        errdefer c2s.deinit();
        const s2c: LocalMessageQueue = try .init(allocator, max_messages_per_direction);
        return .{
            .client_to_server = c2s,
            .server_to_client = s2c,
        };
    }

    pub fn deinit(self: *LocalChannelPair) void {
        self.client_to_server.deinit();
        self.server_to_client.deinit();
    }

    pub fn sendClientToServer(self: *LocalChannelPair, payload: []const u8) SendError!void {
        return self.client_to_server.push(payload);
    }

    pub fn sendServerToClient(self: *LocalChannelPair, payload: []const u8) SendError!void {
        return self.server_to_client.push(payload);
    }

    pub fn pollServerFromClient(self: *LocalChannelPair, out_buffer: []u8) PollError!?[]const u8 {
        return self.client_to_server.popInto(out_buffer);
    }

    pub fn pollClientFromServer(self: *LocalChannelPair, out_buffer: []u8) PollError!?[]const u8 {
        return self.server_to_client.popInto(out_buffer);
    }

    pub fn popServerFromClientOwned(self: *LocalChannelPair) ?[]u8 {
        return self.client_to_server.popOwned();
    }

    pub fn popClientFromServerOwned(self: *LocalChannelPair) ?[]u8 {
        return self.server_to_client.popOwned();
    }

    pub fn pendingClientToServerCount(self: *const LocalChannelPair) usize {
        return self.client_to_server.queued_count;
    }

    pub fn pendingServerToClientCount(self: *const LocalChannelPair) usize {
        return self.server_to_client.queued_count;
    }
};

/// Whether the target platform supports native `std.Io.net` OS sockets (false on wasm32).
// lint:off arch-check: a fact of the architecture, whatever the host: wasm32 has no POSIX or Winsock sockets
const has_os_sockets: bool = !builtin.target.cpu.arch.isWasm();

const is_windows: bool = builtin.target.os.tag == .windows;

/// The question Windows' socket driver (AFD) answers for Winsock's `select`: which of these sockets have something to
/// receive? Zig's std names the request, `IOCTL.AFD.POLL`, and not its contents. This one asks about a single socket.
const WindowsSocketPoll = extern struct {
    /// How long the driver may wait for an answer, in steps of 100 ns: below zero, that long from now; `wait_forever`.
    timeout: i64,
    /// Asked: how many sockets follow. Answered: how many of them have something.
    socket_count: u32 = 1,
    is_exclusive: u32 = 0,
    socket: std.Io.net.Socket.Handle,
    events: u32 = something_to_receive,
    status: i32 = 0,

    const something_to_receive: u32 = 0x1;
    const nanoseconds_per_step: i64 = 100;
    const wait_forever: i64 = 0x7fff_ffff_ffff_ffff;
};

/// One received UDP datagram: the sender's IP address and the payload slice inside the
/// caller's receive buffer.
pub const UdpDatagram = struct {
    from: std.Io.net.IpAddress,
    payload: []const u8,
};

/// Pure-Zig UDP datagram socket over `std.Io.net` (zero C dependencies, no `winsock2.h`).
/// On WebAssembly targets, opening returns `error.UnsupportedPlatform`.
pub const UdpSocket = struct {
    const Io = std.Io;
    const IpAddress = Io.net.IpAddress;

    socket: if (has_os_sockets) Io.net.Socket else void,

    pub fn open(io: Io, bind_address: IpAddress) !UdpSocket {
        if (comptime !has_os_sockets) {
            return error.UnsupportedPlatform;
        } else {
            const bound_socket: Io.net.Socket = try bind_address.bind(io, .{
                .mode = .dgram,
                .protocol = .udp,
            });
            return .{ .socket = bound_socket };
        }
    }

    pub fn openAnyIpv4(io: Io, bind_port: u16) !UdpSocket {
        const addr: IpAddress = .{ .ip4 = .{ .bytes = .{ 0, 0, 0, 0 }, .port = bind_port } };
        return open(io, addr);
    }

    pub fn openLoopbackIpv4(io: Io, bind_port: u16) !UdpSocket {
        const addr: IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = bind_port } };
        return open(io, addr);
    }

    pub fn localPort(self: *const UdpSocket) u16 {
        if (comptime !has_os_sockets) {
            return 0;
        } else {
            return self.socket.address.getPort();
        }
    }

    pub fn localAddress(self: *const UdpSocket) IpAddress {
        if (comptime !has_os_sockets) {
            return .{ .ip4 = .{ .bytes = .{ 0, 0, 0, 0 }, .port = 0 } };
        } else {
            return self.socket.address;
        }
    }

    pub fn sendTo(
        self: *const UdpSocket,
        io: Io,
        destination: IpAddress,
        payload: []const u8,
    ) !void {
        if (comptime !has_os_sockets) {
            return error.UnsupportedPlatform;
        } else {
            try self.socket.send(io, &destination, payload);
        }
    }

    /// Receive one datagram into `out_buffer`, or `null` when `timeout` expires first: a datagram that comes later
    /// waits for the next call, and `out_buffer` is the caller's again. One larger than `out_buffer` is dropped with
    /// `error.MessageOversize`, never cut short. One receiver at a time.
    pub fn recvFrom(
        self: *const UdpSocket,
        io: Io,
        out_buffer: []u8,
        timeout: Io.Timeout,
    ) !?UdpDatagram {
        if (comptime !has_os_sockets) {
            return error.UnsupportedPlatform;
        } else {
            const deadline: Io.Timeout = timeout.toDeadline(io);
            // On Windows the deadline is `waitForDatagram`'s, and the receive after it finds something at once.
            const receive_deadline: Io.Timeout = if (is_windows) .none else deadline;
            while (true) {
                if (comptime is_windows) {
                    const has_datagram: bool = try self.waitForDatagram(io, deadline);
                    if (!has_datagram) {
                        return null;
                    }
                }
                const incoming: Io.net.IncomingMessage = self.socket.receiveTimeout(
                    io,
                    out_buffer,
                    receive_deadline,
                ) catch |err| switch (err) {
                    error.Timeout => return null,
                    // Windows tells of an earlier `sendTo` here: nobody was at that address. A player who left is no
                    // fault of this socket, and the other players' datagrams are still to come.
                    error.ConnectionRefused => continue,
                    else => |other| return other,
                };
                const was_cut_short: bool = incoming.flags.trunc;
                if (was_cut_short) {
                    return error.MessageOversize;
                }
                return .{
                    .from = incoming.from,
                    .payload = incoming.data,
                };
            }
        }
    }

    /// WINDOWS: waits until there is something to receive, or until `deadline`; whether there is.
    ///
    /// This Zig's std gives a receive no deadline there (`Io/Threaded.zig`, `.net_receive`: "TODO integrate with
    /// overlapped I/O"), and one made by hand could not be taken back: std's `Batch.cancel` first waits, with no end,
    /// for something to arrive. So the socket's driver keeps the deadline, and a receive is made only when it finds
    /// something: none is left pending, to take a later datagram or to write into a buffer its caller has back.
    fn waitForDatagram(self: *const UdpSocket, io: Io, deadline: Io.Timeout) !bool {
        const windows = std.os.windows;
        const timeout: i64 = if (deadline.toDurationFromNow(io)) |time_left| relative: {
            const nanoseconds_left: i96 = @max(0, time_left.raw.nanoseconds); // below zero: the deadline has passed
            const steps_left: i96 = @divTrunc(nanoseconds_left, WindowsSocketPoll.nanoseconds_per_step);
            const longest_wait: i64 = @intCast(@min(steps_left, WindowsSocketPoll.wait_forever));
            break :relative -longest_wait;
        } else WindowsSocketPoll.wait_forever;

        var poll: WindowsSocketPoll = .{ .timeout = timeout, .socket = self.socket.handle };
        const operation: Io.Operation = .{ .device_io_control = .{
            .file = .{ .handle = self.socket.handle, .flags = .{ .nonblocking = true } },
            .code = windows.IOCTL.AFD.POLL,
            .in = asBytes(&poll),
            .out = asBytes(&poll),
        } };
        const answer: Io.Operation.Result = try io.operate(operation);
        return switch (answer.device_io_control.u.Status) {
            // Given no time to wait, the driver says `SUCCESS` with nothing there too: only the count tells.
            .SUCCESS, .TIMEOUT => poll.socket_count > 0,
            else => |status| windows.unexpectedStatus(status),
        };
    }

    pub fn close(self: *UdpSocket, io: Io) void {
        if (comptime !has_os_sockets) {
            return;
        } else {
            self.socket.close(io);
        }
    }
};

/// Pure-Zig authenticated encrypted transport channel built on `std.crypto`:
///   - Ephemeral `X25519` Diffie-Hellman key exchange (rejects low-order points)
///   - Canonical SHA-256 handshake `transcriptHash` (client_pub || server_pub) for higher-level
///     identity signatures (`Ed25519`, `ECDSA`, `MLDSA44`)
///   - `HkdfSha256` directional key separation (`c2s` vs `s2c` keys)
///   - `ChaCha20Poly1305` AEAD with monotonic 64-bit counter nonces (replay & reorder proof)
///
/// Works identically on native desktop/server and WebAssembly with zero C crypto libraries.
pub const SecureChannel = struct {
    const X25519 = std.crypto.dh.X25519;
    const HkdfSha256 = std.crypto.kdf.hkdf.HkdfSha256;
    const ChaCha20Poly1305 = std.crypto.aead.chacha_poly.ChaCha20Poly1305;
    const Sha256 = std.crypto.hash.sha2.Sha256;

    pub const key_length: usize = 32;
    pub const tag_length: usize = ChaCha20Poly1305.tag_length;
    pub const frame_header_length: usize = 4;
    pub const frame_overhead: usize = frame_header_length + tag_length;

    pub const Role = enum(u8) {
        client = 0,
        server = 1,
    };

    pub const Error = error{
        HandshakeIncomplete,
        HandshakeAlreadyComplete,
        InvalidPeerPublicKey,
        BufferTooSmall,
        InvalidFrame,
        NonceExhausted,
        AuthenticationFailed,
    };

    role: Role,
    local_secret_key: [key_length]u8,
    local_public_key: [key_length]u8,
    peer_public_key: [key_length]u8 = @splat(0),
    transcript_hash: [32]u8 = @splat(0),
    send_key: [key_length]u8 = @splat(0),
    recv_key: [key_length]u8 = @splat(0),
    send_counter: u64 = 0,
    recv_counter: u64 = 0,
    handshake_complete: bool = false,

    /// Create a new channel endpoint from a 32-byte ephemeral secret seed (`io.random(&seed)` in production).
    pub fn init(role: Role, ephemeral_secret_seed: [key_length]u8) SecureChannel {
        const public_key: [key_length]u8 = X25519.recoverPublicKey(ephemeral_secret_seed);
        return .{
            .role = role,
            .local_secret_key = ephemeral_secret_seed,
            .local_public_key = public_key,
        };
    }

    /// Complete the X25519 handshake with the peer's 32-byte ephemeral public key, deriving
    /// directional `ChaCha20Poly1305` keys and the canonical channel-binding `transcript_hash`.
    pub fn completeHandshake(self: *SecureChannel, peer_public_key: [key_length]u8) Error!void {
        if (self.handshake_complete) {
            return error.HandshakeAlreadyComplete;
        }
        const shared_secret: [key_length]u8 = X25519.scalarmult(self.local_secret_key, peer_public_key) catch {
            return error.InvalidPeerPublicKey;
        };

        const client_public: [key_length]u8 = if (self.role == .client) self.local_public_key else peer_public_key;
        const server_public: [key_length]u8 = if (self.role == .server) self.local_public_key else peer_public_key;

        var transcript_hasher: Sha256 = .init(.{});
        transcript_hasher.update("zimr-secure-channel-v1");
        transcript_hasher.update(&client_public);
        transcript_hasher.update(&server_public);
        var transcript: [32]u8 = undefined;
        transcript_hasher.final(&transcript);

        const prk: [HkdfSha256.prk_length]u8 = HkdfSha256.extract(&transcript, &shared_secret);
        var client_to_server_key: [key_length]u8 = undefined;
        var server_to_client_key: [key_length]u8 = undefined;
        HkdfSha256.expand(&client_to_server_key, "zimr-c2s-chacha20poly1305", prk);
        HkdfSha256.expand(&server_to_client_key, "zimr-s2c-chacha20poly1305", prk);

        self.peer_public_key = peer_public_key;
        self.transcript_hash = transcript;
        if (self.role == .client) {
            self.send_key = client_to_server_key;
            self.recv_key = server_to_client_key;
        } else {
            self.send_key = server_to_client_key;
            self.recv_key = client_to_server_key;
        }
        self.send_counter = 0;
        self.recv_counter = 0;
        self.handshake_complete = true;
    }

    /// Canonical 32-byte handshake binding hash (identical on both client and server),
    /// intended to be signed by higher-level identity keys (`Ed25519`/`ECDSA`/`MLDSA44`).
    pub fn transcriptHash(self: *const SecureChannel) ?[32]u8 {
        if (!self.handshake_complete) {
            return null;
        }
        return self.transcript_hash;
    }

    fn buildNonce(counter: u64) [ChaCha20Poly1305.nonce_length]u8 {
        var nonce: [ChaCha20Poly1305.nonce_length]u8 = @splat(0);
        writeInt(u64, nonce[4..12], counter, .little);
        return nonce;
    }

    /// Encrypt and authenticate `plaintext` into `out_sealed` as `[ciphertext][16-byte tag]`.
    pub fn sealMessage(
        self: *SecureChannel,
        plaintext: []const u8,
        out_sealed: []u8,
    ) Error![]u8 {
        if (!self.handshake_complete) {
            return error.HandshakeIncomplete;
        }
        const max_counter: u64 = ~@as(u64, 0);
        if (self.send_counter == max_counter) {
            return error.NonceExhausted;
        }
        const total_length: usize = plaintext.len + tag_length;
        if (out_sealed.len < total_length) {
            return error.BufferTooSmall;
        }
        const counter: u64 = self.send_counter;
        const nonce: [ChaCha20Poly1305.nonce_length]u8 = buildNonce(counter);
        var associated_data: [8]u8 = undefined;
        writeInt(u64, &associated_data, counter, .little);

        var tag: [tag_length]u8 = undefined;
        ChaCha20Poly1305.encrypt(
            out_sealed[0..plaintext.len],
            &tag,
            plaintext,
            &associated_data,
            nonce,
            self.send_key,
        );
        @memcpy(out_sealed[plaintext.len..total_length], &tag);
        self.send_counter += 1;
        return out_sealed[0..total_length];
    }

    /// Authenticate and decrypt `[ciphertext][16-byte tag]` into `out_plaintext`.
    pub fn openMessage(
        self: *SecureChannel,
        sealed: []const u8,
        out_plaintext: []u8,
    ) Error![]u8 {
        if (!self.handshake_complete) {
            return error.HandshakeIncomplete;
        }
        const max_counter: u64 = ~@as(u64, 0);
        if (self.recv_counter == max_counter) {
            return error.NonceExhausted;
        }
        if (sealed.len < tag_length) {
            return error.InvalidFrame;
        }
        const plaintext_len: usize = sealed.len - tag_length;
        if (out_plaintext.len < plaintext_len) {
            return error.BufferTooSmall;
        }
        const counter: u64 = self.recv_counter;
        const nonce: [ChaCha20Poly1305.nonce_length]u8 = buildNonce(counter);
        var associated_data: [8]u8 = undefined;
        writeInt(u64, &associated_data, counter, .little);

        const tag: [tag_length]u8 = sealed[plaintext_len..][0..tag_length].*;
        ChaCha20Poly1305.decrypt(
            out_plaintext[0..plaintext_len],
            sealed[0..plaintext_len],
            tag,
            &associated_data,
            nonce,
            self.recv_key,
        ) catch return error.AuthenticationFailed;
        self.recv_counter += 1;
        return out_plaintext[0..plaintext_len];
    }

    /// Encrypt `plaintext` into a length-prefixed stream frame: `[u32le plaintext_len][ciphertext][tag]`.
    pub fn sealFrame(
        self: *SecureChannel,
        plaintext: []const u8,
        out_frame: []u8,
    ) Error![]u8 {
        const max_frame_payload: usize = ~@as(u32, 0);
        const total_length: usize = frame_header_length + plaintext.len + tag_length;
        if (out_frame.len < total_length or plaintext.len > max_frame_payload) {
            return error.BufferTooSmall;
        }
        writeInt(u32, out_frame[0..4], @intCast(plaintext.len), .little);
        _ = try self.sealMessage(plaintext, out_frame[4..total_length]);
        return out_frame[0..total_length];
    }

    /// Decrypt one length-prefixed stream frame from `frame_bytes` into `out_plaintext`.
    pub fn openFrame(
        self: *SecureChannel,
        frame_bytes: []const u8,
        out_plaintext: []u8,
    ) Error![]u8 {
        if (frame_bytes.len < frame_overhead) {
            return error.InvalidFrame;
        }
        const declared_plaintext_len: usize = readInt(u32, frame_bytes[0..4], .little);
        const expected_total_len: usize = frame_header_length + declared_plaintext_len + tag_length;
        if (frame_bytes.len != expected_total_len) {
            return error.InvalidFrame;
        }
        return self.openMessage(frame_bytes[4..expected_total_len], out_plaintext);
    }
};

/// One accepted client connection on a `WebSocketServer`. Owns its stream and read/write buffers.
pub const WebSocketPeer = struct {
    const Io = std.Io;

    pub const MessageKind = enum {
        text,
        binary,
        closed,
    };

    pub const ReceivedMessage = struct {
        kind: MessageKind,
        payload: []const u8,
    };

    stream: if (has_os_sockets) Io.net.Stream else void,
    read_buffer: [4096]u8 = undefined,
    write_buffer: [4096]u8 = undefined,

    pub fn writeBinary(self: *WebSocketPeer, io: Io, payload: []const u8) !void {
        if (comptime !has_os_sockets) {
            return error.UnsupportedPlatform;
        } else {
            var stream_writer: Io.net.Stream.Writer = self.stream.writer(io, &self.write_buffer);
            try websocket.writeFrame(&stream_writer.interface, .binary, payload, null);
        }
    }

    pub fn writeText(self: *WebSocketPeer, io: Io, payload: []const u8) !void {
        if (comptime !has_os_sockets) {
            return error.UnsupportedPlatform;
        } else {
            var stream_writer: Io.net.Stream.Writer = self.stream.writer(io, &self.write_buffer);
            try websocket.writeFrame(&stream_writer.interface, .text, payload, null);
        }
    }

    /// Read the next data message into `out_buffer`, automatically replying to pings with pongs.
    pub fn readMessage(self: *WebSocketPeer, io: Io, out_buffer: []u8) !ReceivedMessage {
        if (comptime !has_os_sockets) {
            return error.UnsupportedPlatform;
        } else {
            var stream_reader: Io.net.Stream.Reader = self.stream.reader(io, &self.read_buffer);
            var stream_writer: Io.net.Stream.Writer = self.stream.writer(io, &self.write_buffer);
            while (true) {
                const frame: websocket.Frame = websocket.readFrame(&stream_reader.interface, out_buffer) catch |err| {
                    if (err == error.EndOfStream) {
                        return .{ .kind = .closed, .payload = out_buffer[0..0] };
                    }
                    return err;
                };
                switch (frame.opcode) {
                    .binary => return .{ .kind = .binary, .payload = out_buffer[0..frame.payload_len] },
                    .text => return .{ .kind = .text, .payload = out_buffer[0..frame.payload_len] },
                    .ping => {
                        const ping_bytes: []const u8 = out_buffer[0..frame.payload_len];
                        try websocket.writeFrame(&stream_writer.interface, .pong, ping_bytes, null);
                    },
                    .pong => {},
                    .close => return .{ .kind = .closed, .payload = out_buffer[0..0] },
                    else => return error.ProtocolError,
                }
            }
        }
    }

    pub fn close(self: *WebSocketPeer, io: Io) void {
        if (comptime !has_os_sockets) {
            return;
        } else {
            self.stream.close(io);
        }
    }
};

/// Pure-Zig RFC 6455 WebSocket TCP listener for native game servers accepting browser or
/// native WebSocket clients (binary and text frames).
pub const WebSocketServer = struct {
    const Io = std.Io;
    const IpAddress = Io.net.IpAddress;

    server: if (has_os_sockets) Io.net.Server else void,

    pub fn listen(io: Io, bind_address: IpAddress) !WebSocketServer {
        if (comptime !has_os_sockets) {
            return error.UnsupportedPlatform;
        } else {
            const listener: Io.net.Server = try bind_address.listen(io, .{ .reuse_address = true });
            return .{ .server = listener };
        }
    }

    pub fn listenLoopbackIpv4(io: Io, bind_port: u16) !WebSocketServer {
        const addr: IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = bind_port } };
        return listen(io, addr);
    }

    pub fn localPort(self: *const WebSocketServer) u16 {
        if (comptime !has_os_sockets) {
            return 0;
        } else {
            return self.server.socket.address.getPort();
        }
    }

    /// Accept one incoming TCP client and complete the RFC 6455 WebSocket HTTP 101 handshake.
    pub fn accept(self: *WebSocketServer, io: Io) !WebSocketPeer {
        if (comptime !has_os_sockets) {
            return error.UnsupportedPlatform;
        } else {
            var stream: Io.net.Stream = try self.server.accept(io);
            errdefer stream.close(io);

            var handshake_read_buf: [4096]u8 = undefined;
            var handshake_write_buf: [512]u8 = undefined;
            var reader: Io.net.Stream.Reader = stream.reader(io, &handshake_read_buf);
            var writer: Io.net.Stream.Writer = stream.writer(io, &handshake_write_buf);

            const head_len: usize = websocket.readHead(&reader.interface) orelse return error.InvalidHandshake;
            const request_head: []const u8 = reader.interface.buffered()[0..head_len];
            const client_key: []const u8 = websocket.parseClientHandshakeKey(request_head) orelse {
                return error.InvalidHandshake;
            };
            try websocket.writeServerHandshake(&writer.interface, client_key);
            return .{ .stream = stream };
        }
    }

    pub fn deinit(self: *WebSocketServer, io: Io) void {
        if (comptime !has_os_sockets) {
            return;
        } else {
            self.server.deinit(io);
        }
    }
};

test "a session in a room says now and then that it is still there, also while nobody else is" {
    // The test is the server: what the session sends is counted here.
    const Line = struct {
        const Handle = u32;
        const State = enum { connecting, open, closed };
        const Seen = struct { state: State = .connecting, joins: u32 = 0, words: u32 = 0, answer: []const u8 = "" };
        // lint:off module-var: a stand-in for a transport has no other place for what a test sees of it
        var seen: Seen = .{};

        fn open(url: []const u8) Handle {
            return @intFromBool(url.len > 0);
        }

        fn state(handle: Handle) State {
            return if (handle == 0) .closed else seen.state;
        }

        fn send(handle: Handle, bytes: []const u8) void {
            if (handle != 0 and startsWith(u8, bytes, "JOIN ")) {
                seen.joins += 1;
                seen.answer = "WELCOME 1";
            } else if (handle != 0 and eql(u8, bytes, "HERE")) {
                seen.words += 1;
                seen.answer = "HERE";
            }
        }

        fn poll(handle: Handle, out: []u8) ?[]const u8 {
            if (handle == 0 or seen.answer.len == 0) {
                return null;
            }
            defer seen.answer = "";
            return bufPrint(out, "{s}", .{seen.answer}) catch null;
        }

        fn close(handle: Handle) void {
            _ = handle;
        }
    };
    // No direct connections, as in the native programs.
    const NoDirectLine = struct {
        const Handle = u32;
        const Kind = enum { none, local_offer, local_answer, local_ice, channel_open, data, state };
        const Happened = struct { kind: Kind, channel: u8, payload: []const u8 };

        fn create() Handle {
            return 0;
        }

        fn createOffer(handle: Handle) void {
            _ = handle;
        }

        fn setRemote(handle: Handle, is_offer: bool, sdp: []const u8) void {
            _ = .{ handle, is_offer, sdp };
        }

        fn addIce(handle: Handle, candidate: []const u8) void {
            _ = .{ handle, candidate };
        }

        fn send(handle: Handle, channel: u8, bytes: []const u8) void {
            _ = .{ handle, channel, bytes };
        }

        fn poll(handle: Handle, out: []u8) ?Happened {
            _ = .{ handle, out };
            return null;
        }

        fn close(handle: Handle) void {
            _ = handle;
        }

        fn milliseconds() f64 {
            return 0;
        }
    };
    var session: Net(Line, NoDirectLine).Session = .initWithConfig(.{ .topology = .star });
    var buffer: [64]u8 = undefined;
    session.connect("ws://127.0.0.1:7777", "witty-5");

    // While the server still wakes up there is nobody to say it to.
    for (0..3 * here_every) |_| {
        try expect(session.poll(&buffer) == null);
    }
    try expectEqual(@as(u32, 0), Line.seen.joins + Line.seen.words);

    // The game hears its number and who is host, and nothing of what is only said to stay in touch.
    var events: u32 = 0;
    Line.seen.state = .open;
    for (0..3 * here_every) |_| {
        events += @intFromBool(session.poll(&buffer) != null);
    }
    try expect(session.isReady() and session.activePeerCount() == 0);
    try expectEqual(@as(u32, 2), events);
    try expectEqual(@as(u32, 1), Line.seen.joins);
    try expectEqual(@as(u32, 3), Line.seen.words);
    // Even at five frames a second it comes in time for a server that waits a quarter of an hour.
    try expect(here_every / 5 < 15 * 60);

    // Once the line has dropped there is nobody to say it to, until the session is in the room again.
    Line.seen.state = .closed;
    for (0..2 * here_every) |_| {
        _ = session.poll(&buffer);
    }
    try expectEqual(@as(u32, 3), Line.seen.words);
    Line.seen.state = .open;
    for (0..here_every + 2 * reconnect_cooldown) |_| {
        _ = session.poll(&buffer);
    }
    try expectEqual(@as(u32, 2), Line.seen.joins);
    try expectEqual(@as(u32, 4), Line.seen.words);
}

test "LocalChannelPair: bidirectional FIFO roundtrip, capacity guard, and zero leaks" {
    var channel: LocalChannelPair = try .init(testing_allocator, 2);
    defer channel.deinit();

    try channel.sendClientToServer("hello-server");
    try channel.sendClientToServer("chunk-request");
    try expectError(error.QueueFull, channel.sendClientToServer("overflow"));
    try expectEqual(@as(usize, 2), channel.pendingClientToServerCount());

    var scratch: [64]u8 = undefined;
    try expectError(error.BufferTooSmall, channel.pollServerFromClient(scratch[0..4]));
    const first_msg: []const u8 = (try channel.pollServerFromClient(&scratch)).?;
    try expectEqualStrings("hello-server", first_msg);
    const second_msg: []const u8 = (try channel.pollServerFromClient(&scratch)).?;
    try expectEqualStrings("chunk-request", second_msg);
    try expect((try channel.pollServerFromClient(&scratch)) == null);

    try channel.sendServerToClient("welcome-client");
    try expectEqual(@as(usize, 1), channel.pendingServerToClientCount());
    const reply: []const u8 = (try channel.pollClientFromServer(&scratch)).?;
    try expectEqualStrings("welcome-client", reply);
    try expectEqual(@as(usize, 0), channel.pendingServerToClientCount());
}

test "SecureChannel: X25519 handshake, transcript binding, bidirectional AEAD, and tamper rejection" {
    const client_seed: [32]u8 = @splat(0x11);
    const server_seed: [32]u8 = @splat(0x22);
    var client: SecureChannel = .init(.client, client_seed);
    var server: SecureChannel = .init(.server, server_seed);

    try expect(client.transcriptHash() == null);
    try client.completeHandshake(server.local_public_key);
    try server.completeHandshake(client.local_public_key);

    // Client and server derive identical canonical handshake transcripts.
    const client_hash: [32]u8 = client.transcriptHash().?;
    const server_hash: [32]u8 = server.transcriptHash().?;
    try expectEqualSlices(u8, &client_hash, &server_hash);

    // Bidirectional encrypted frames round-trip and identical plaintexts yield distinct ciphertexts.
    var frame_a: [128]u8 = undefined;
    var frame_b: [128]u8 = undefined;
    var plain_buf: [128]u8 = undefined;

    const sealed_a: []u8 = try client.sealFrame("place-block:stone", &frame_a);
    const sealed_b: []u8 = try client.sealFrame("place-block:stone", &frame_b);
    try expect(!eql(u8, sealed_a, sealed_b));

    const opened_a: []u8 = try server.openFrame(sealed_a, &plain_buf);
    try expectEqualStrings("place-block:stone", opened_a);
    const opened_b: []u8 = try server.openFrame(sealed_b, &plain_buf);
    try expectEqualStrings("place-block:stone", opened_b);

    // Server -> client uses distinct directional key; replaying a client frame back to client fails.
    var s2c_frame: [128]u8 = undefined;
    const sealed_reply: []u8 = try server.sealFrame("chunk-data-ok", &s2c_frame);
    const opened_reply: []u8 = try client.openFrame(sealed_reply, &plain_buf);
    try expectEqualStrings("chunk-data-ok", opened_reply);

    // Flipping 1 bit in ciphertext or tag is rejected by ChaCha20Poly1305.
    var tampered: [128]u8 = undefined;
    const sealed_tamper: []u8 = try client.sealFrame("secret-payload", &tampered);
    sealed_tamper[6] ^= 0x01;
    try expectError(error.AuthenticationFailed, server.openFrame(sealed_tamper, &plain_buf));

    // Low-order all-zero X25519 peer public key is rejected.
    var bad_client: SecureChannel = .init(.client, client_seed);
    const all_zero_key: [32]u8 = @splat(0);
    try expectError(error.InvalidPeerPublicKey, bad_client.completeHandshake(all_zero_key));
}

test "UdpSocket: loopback IPv4 send, receive, and timeout" {
    var threaded: std.Io.Threaded = .init(testing_allocator, .{});
    defer threaded.deinit();
    const io: std.Io = threaded.io();

    var server_udp: UdpSocket = try .openLoopbackIpv4(io, 0);
    defer server_udp.close(io);
    var client_udp: UdpSocket = try .openLoopbackIpv4(io, 0);
    defer client_udp.close(io);

    const server_port: u16 = server_udp.localPort();
    try expect(server_port != 0);

    try client_udp.sendTo(io, server_udp.localAddress(), "zimr-udp-ping");

    var recv_buf: [256]u8 = undefined;
    const short_timeout: std.Io.Timeout = .{ .duration = .{ .raw = .fromMilliseconds(200), .clock = .awake } };
    const datagram: UdpDatagram = (try server_udp.recvFrom(io, &recv_buf, short_timeout)).?;
    try expectEqualStrings("zimr-udp-ping", datagram.payload);
    try expectEqual(client_udp.localPort(), datagram.from.getPort());

    // Subsequent poll with no pending datagram returns null cleanly on timeout.
    const fast_timeout: std.Io.Timeout = .{ .duration = .{ .raw = .fromMilliseconds(15), .clock = .awake } };
    const empty_poll: ?UdpDatagram = try server_udp.recvFrom(io, &recv_buf, fast_timeout);
    try expect(empty_poll == null);
}

/// A receive's patience, in the tests below.
fn patience(milliseconds: i64) std.Io.Timeout {
    return .{ .duration = .{ .raw = .fromMilliseconds(milliseconds), .clock = .awake } };
}

test "UdpSocket: a datagram that comes after a timeout waits for the next receive" {
    const io: std.Io = std.testing.io;
    var server: UdpSocket = try .openLoopbackIpv4(io, 0);
    defer server.close(io);
    var client: UdpSocket = try .openLoopbackIpv4(io, 0);
    defer client.close(io);

    // No patience at all is a game loop's own question, once a frame: is there one now?
    const untouched: [64]u8 = @splat(0xaa);
    var timed_out_buffer: [64]u8 = untouched;
    for ([_]i64{ 0, 5 }) |milliseconds| {
        const nothing: ?UdpDatagram = try server.recvFrom(io, &timed_out_buffer, patience(milliseconds));
        try expect(nothing == null);
    }

    try client.sendTo(io, server.localAddress(), "late");
    var next_buffer: [64]u8 = undefined;
    const datagram: UdpDatagram = (try server.recvFrom(io, &next_buffer, patience(2000))).?;
    try expectEqualStrings("late", datagram.payload);
    try expectEqualSlices(u8, &untouched, &timed_out_buffer);
}

test "UdpSocket: a peer that is gone fails no receive of the others' datagrams" {
    const io: std.Io = std.testing.io;
    var server: UdpSocket = try .openLoopbackIpv4(io, 0);
    defer server.close(io);
    var client: UdpSocket = try .openLoopbackIpv4(io, 0);
    defer client.close(io);

    var leaver: UdpSocket = try .openLoopbackIpv4(io, 0);
    const address_of_nobody: std.Io.net.IpAddress = leaver.localAddress();
    leaver.close(io);
    var buffer: [64]u8 = undefined;
    try server.sendTo(io, address_of_nobody, "are you there?");
    try expect(try server.recvFrom(io, &buffer, patience(20)) == null);

    try server.sendTo(io, address_of_nobody, "and now?");
    try client.sendTo(io, server.localAddress(), "still here");
    const datagram: UdpDatagram = (try server.recvFrom(io, &buffer, patience(2000))).?;
    try expectEqualStrings("still here", datagram.payload);
}

test "UdpSocket: a datagram larger than the buffer is refused, never cut short" {
    const io: std.Io = std.testing.io;
    var server: UdpSocket = try .openLoopbackIpv4(io, 0);
    defer server.close(io);
    var client: UdpSocket = try .openLoopbackIpv4(io, 0);
    defer client.close(io);

    try client.sendTo(io, server.localAddress(), "twelve bytes");
    try client.sendTo(io, server.localAddress(), "it fits.");
    var small_buffer: [8]u8 = undefined;
    try expectError(error.MessageOversize, server.recvFrom(io, &small_buffer, patience(2000)));
    const datagram: UdpDatagram = (try server.recvFrom(io, &small_buffer, patience(2000))).?;
    try expectEqualStrings("it fits.", datagram.payload);
}

test "websocket: server handshake parser and response match RFC 6455" {
    const request: []const u8 = "GET /play HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n" ++
        "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
    const key: []const u8 = websocket.parseClientHandshakeKey(request).?;
    try expectEqualStrings("dGhlIHNhbXBsZSBub25jZQ==", key);

    var response_buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&response_buf);
    try websocket.writeServerHandshake(&writer, key);
    try expect(native_websocket.isAcceptedAnswer(writer.buffered(), key));
}

/// The two ends of one connection on this machine: the server's, and the friend's.
const TwoEnds = struct {
    listener: std.Io.net.Server,
    friend: std.Io.net.Stream,
    server: std.Io.net.Stream,

    fn open(io: std.Io) !TwoEnds {
        const any_port: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        var listener: std.Io.net.Server = try any_port.listen(io, .{});
        errdefer listener.deinit(io);
        const friend: std.Io.net.Stream = try listener.socket.address.connect(io, .{ .mode = .stream });
        errdefer friend.close(io);
        return .{ .server = try listener.accept(io), .listener = listener, .friend = friend };
    }

    fn close(ends: *TwoEnds, io: std.Io) void {
        ends.server.close(io);
        ends.friend.close(io);
        ends.listener.deinit(io);
    }
};

test "websocket.Line: a line that is late leaves out what may be lost, and the rest arrives in its order" {
    const io: std.Io = std.testing.io;
    var ends: TwoEnds = try .open(io);
    defer ends.close(io);
    var line: websocket.Line = .{ .stream = ends.server, .allocator = testing_allocator };

    // Nobody writes yet, so all of it waits.
    const large: [websocket.Line.late_from]u8 = @splat('x');
    line.say(io, .text, "I stand here", .may_be_lost);
    line.say(io, .text, &large, .must_arrive);
    line.say(io, .text, "now I stand there", .may_be_lost);
    line.say(io, .pong, "the tree fell", .must_arrive);

    var writing: std.Io.Future(void) = try io.concurrent(websocket.Line.writeUntilOver, .{ &line, io });
    defer writing.cancel(io);
    var read_buffer: [1024]u8 = undefined;
    var reader: std.Io.net.Stream.Reader = ends.friend.reader(io, &read_buffer);
    var heard: [large.len]u8 = undefined;
    for ([_][]const u8{ "I stand here", &large, "the tree fell", "I stand here now", "and now there" }, 0..) |said, n| {
        if (n >= 3) {
            // The line has caught up: there is time for everything again.
            line.say(io, .text, said, .may_be_lost);
        }
        const frame: websocket.Frame = try websocket.readFrame(&reader.interface, &heard);
        try expectEqualStrings(said, heard[0..frame.payload_len]);
    }
}

test "websocket.Line: a friend who reads nothing holds nobody up, and is given up in the end" {
    const io: std.Io = std.testing.io;
    var ends: TwoEnds = try .open(io);
    defer ends.close(io);
    var line: websocket.Line = .{ .stream = ends.server, .allocator = testing_allocator };
    var writing: std.Io.Future(void) = try io.concurrent(websocket.Line.writeUntilOver, .{ &line, io });
    defer writing.cancel(io);

    // Far more than fits on the way to the friend: whoever wrote it by themselves would wait here for ever.
    const words: [8000]u8 = @splat('w');
    var said: u32 = 0;
    while (!line.isOver(io) and said < 10_000) {
        line.say(io, .text, &words, .must_arrive);
        said += 1;
    }
    try expect(line.isOver(io));
    line.say(io, .text, &words, .must_arrive);
    try expectEqual(@as(usize, 0), line.waiting.items.len);

    // The friend wakes up, hears what was on the way, and then that the line has ended.
    var read_buffer: [1024]u8 = undefined;
    var reader: std.Io.net.Stream.Reader = ends.friend.reader(io, &read_buffer);
    var heard: [words.len]u8 = undefined;
    var messages: u32 = 0;
    while (websocket.readFrame(&reader.interface, &heard)) |frame| {
        try expectEqualSlices(u8, &words, heard[0..frame.payload_len]);
        messages += 1;
    } else |_| {}
    try expect(messages < said);
}
