//! Headless test of the P2P session layer's mesh brain (src/net_core.zig),
//! with NO browser. We bind net_core's transport-agnostic Session to an
//! in-process fake of the WebSocket signaling + WebRTC data channels, spin up
//! several Sessions, pump their poll() loops, and assert the whole negotiation
//! actually works: peers discover each other, channels open, messages flow both
//! ways across a real mesh, and leaving is noticed.
//!
//! The fake reproduces the signaling server's relay exactly (assign an id on
//! JOIN, send WELCOME/JOINED, relay SIGNAL->FROM, LEFT on close) and simulates
//! linked peer connections: an offer carries the source pc's id, so when the
//! far side feeds it to setRemote the two mock pcs get wired together, both
//! fire channel-open, and from then on send() on one drops a data event into
//! the other's queue.
//!
//! Run: zig build test -Dtest-filter=<a test's name> - the build gives this file the session layer (`net_core`)
//! and the typed messages (`net_typed`) as modules; it is a test of its own, outside `src/tests.zig`.

const std = @import("std");
const eql = std.mem.eql;
const indexOf = std.mem.indexOf;
const indexOfScalar = std.mem.indexOfScalar;
const parseInt = std.fmt.parseInt;
const bufPrint = std.fmt.bufPrint;
const startsWith = std.mem.startsWith;
const core = @import("net_core");
const typed = @import("net_typed");

// ------------------------------------------------------------------ transports

const msg_cap = 512; // mock SDP/ICE/control messages are tiny
const max_sock = 32;
const max_pc = 320;
const q_cap = 128;

const WsState = enum(u8) { connecting, open, closed };
const RtcEventKind = enum(u8) { none, local_offer, local_answer, local_ice, channel_open, data, state };
const RtcEvent = struct { kind: RtcEventKind, channel: u8, payload: []const u8 };

const Msg = struct {
    buf: [msg_cap]u8,
    len: usize,
};

// A queued RTC event (payload copied in).
const Ev = struct {
    kind: RtcEventKind,
    channel: u8,
    buf: [msg_cap]u8,
    len: usize,
};

const MockSocket = struct {
    used: bool,
    /// The line broke, and the server has not missed it yet (`mockLoseSocket`).
    is_lost: bool = false,
    id: u32, // 0 until JOIN assigns one
    room: [64]u8,
    room_len: usize,
    inbox: [q_cap]Msg,
    head: usize,
    count: usize,
};

const MockPc = struct {
    used: bool,
    linked: u32, // peer pc handle (0 = not yet linked)
    events: [q_cap]Ev,
    head: usize,
    count: usize,
};

var g_sockets: [max_sock]MockSocket = undefined;
var g_pcs: [max_pc]MockPc = undefined;
var g_next_id: u32 = 1;
/// What the browsers' clock says. It stands still until a test moves it.
var g_now_ms: f64 = 0;
/// The browsers hear of each other and find no way between them, and none of them says so.
var g_finds_no_way: bool = false;

fn resetMocks() void {
    var i: usize = 0;
    while (i < max_sock) : (i += 1) {
        g_sockets[i] = .{ .used = false, .id = 0, .room = undefined, .room_len = 0, .inbox = undefined, .head = 0, .count = 0 };
    }
    i = 0;
    while (i < max_pc) : (i += 1) {
        g_pcs[i] = .{ .used = false, .linked = 0, .events = undefined, .head = 0, .count = 0 };
    }
    g_next_id = 1;
    g_now_ms = 0;
    g_finds_no_way = false;
}

fn sockEnqueue(sock: *MockSocket, text: []const u8) void {
    if (sock.count >= q_cap) {
        return;
    }
    const slot: usize = (sock.head + sock.count) % q_cap;
    const n: usize = @min(text.len, msg_cap);
    @memcpy(sock.inbox[slot].buf[0..n], text[0..n]);
    sock.inbox[slot].len = n;
    sock.count += 1;
}

fn pcEnqueue(pc: *MockPc, kind: RtcEventKind, channel: u8, payload: []const u8) void {
    if (pc.count >= q_cap) {
        return;
    }
    const slot: usize = (pc.head + pc.count) % q_cap;
    const n: usize = @min(payload.len, msg_cap);
    @memcpy(pc.events[slot].buf[0..n], payload[0..n]);
    pc.events[slot].len = n;
    pc.events[slot].kind = kind;
    pc.events[slot].channel = channel;
    pc.count += 1;
}

fn firstToken(s: []const u8) []const u8 {
    const sp: usize = indexOfScalar(u8, s, ' ') orelse return s;
    return s[0..sp];
}

// Pull N out of a "...pc=N" string.
fn parsePc(s: []const u8) u32 {
    const at: usize = indexOf(u8, s, "pc=") orelse return 0;
    const tail: []const u8 = s[at + 3 ..];
    const tok: []const u8 = firstToken(tail);
    return parseInt(u32, tok, 10) catch 0;
}

const mock_ws = struct {
    pub const Handle = u32;
    pub const State = WsState;

    pub fn open(url: []const u8) Handle {
        _ = url;
        var i: usize = 0;
        while (i < max_sock) : (i += 1) {
            if (!g_sockets[i].used) {
                g_sockets[i] = .{ .used = true, .id = 0, .room = undefined, .room_len = 0, .inbox = undefined, .head = 0, .count = 0 };
                return @intCast(i + 1);
            }
        }
        return 0;
    }

    pub fn state(h: Handle) State {
        if (h == 0 or !g_sockets[h - 1].used or g_sockets[h - 1].is_lost) {
            return .closed;
        }
        return .open; // mock sockets are open immediately
    }

    pub fn send(h: Handle, bytes: []const u8) void {
        if (h == 0 or !g_sockets[h - 1].used) {
            return;
        }
        const me: *MockSocket = &g_sockets[h - 1];
        if (startsWith(u8, bytes, "JOIN ")) {
            const room: []const u8 = bytes[5..];
            const rn: usize = @min(room.len, me.room.len);
            @memcpy(me.room[0..rn], room[0..rn]);
            me.room_len = rn;
            // Room cap: count others already in this room (our id is still 0, so
            // the `id != 0` filter skips us). Full -> turn us away with FULL.
            var occ: usize = 0;
            var oc: usize = 0;
            while (oc < max_sock) : (oc += 1) {
                const other: *MockSocket = &g_sockets[oc];
                if (other.used and other.id != 0 and sameRoom(me, other)) {
                    occ += 1;
                }
            }
            if (occ >= core.max_peers) {
                sockEnqueue(me, "FULL");
                return;
            }
            me.id = g_next_id;
            g_next_id += 1;
            // WELCOME <my id> <existing peer ids in this room>
            var wbuf: [msg_cap]u8 = undefined;
            var wlen: usize = 0;
            const whead: []const u8 = bufPrint(wbuf[wlen..], "WELCOME {d}", .{me.id}) catch return;
            wlen += whead.len;
            var j: usize = 0;
            while (j < max_sock) : (j += 1) {
                const other: *MockSocket = &g_sockets[j];
                if (other.used and other.id != 0 and other.id != me.id and sameRoom(me, other)) {
                    const part: []const u8 = bufPrint(wbuf[wlen..], " {d}", .{other.id}) catch break;
                    wlen += part.len;
                }
            }
            sockEnqueue(me, wbuf[0..wlen]);
            // JOINED <my id> to everyone already here
            var jbuf: [msg_cap]u8 = undefined;
            const joined: []const u8 = bufPrint(&jbuf, "JOINED {d}", .{me.id}) catch return;
            j = 0;
            while (j < max_sock) : (j += 1) {
                const other: *MockSocket = &g_sockets[j];
                if (other.used and other.id != 0 and other.id != me.id and sameRoom(me, other)) {
                    sockEnqueue(other, joined);
                }
            }
        } else if (startsWith(u8, bytes, "SIGNAL ")) {
            const rest: []const u8 = bytes[7..];
            const to_tok: []const u8 = firstToken(rest);
            const to: u32 = parseInt(u32, to_tok, 10) catch return;
            const raw: []const u8 = rest[to_tok.len + 1 ..];
            var fbuf: [msg_cap]u8 = undefined;
            const from_msg: []const u8 = bufPrint(&fbuf, "FROM {d} {s}", .{ me.id, raw }) catch return;
            var j: usize = 0;
            while (j < max_sock) : (j += 1) {
                if (g_sockets[j].used and g_sockets[j].id == to) {
                    sockEnqueue(&g_sockets[j], from_msg);
                }
            }
        } else if (startsWith(u8, bytes, "RELAY ")) {
            const rrest: []const u8 = bytes[6..];
            const rto_tok: []const u8 = firstToken(rrest);
            const rto: u32 = parseInt(u32, rto_tok, 10) catch return;
            const rraw: []const u8 = rrest[rto_tok.len + 1 ..];
            var rbuf: [msg_cap]u8 = undefined;
            const relayed: []const u8 = bufPrint(&rbuf, "RELAYED {d} {s}", .{ me.id, rraw }) catch return;
            var k: usize = 0;
            while (k < max_sock) : (k += 1) {
                if (g_sockets[k].used and g_sockets[k].id == rto) {
                    sockEnqueue(&g_sockets[k], relayed);
                }
            }
        }
    }

    pub fn poll(h: Handle, out: []u8) ?[]const u8 {
        if (h == 0 or !g_sockets[h - 1].used) {
            return null;
        }
        const me: *MockSocket = &g_sockets[h - 1];
        if (me.count == 0) {
            return null;
        }
        const m: Msg = me.inbox[me.head];
        me.head = (me.head + 1) % q_cap;
        me.count -= 1;
        const n: usize = @min(m.len, out.len);
        @memcpy(out[0..n], m.buf[0..n]);
        return out[0..n];
    }

    pub fn close(h: Handle) void {
        if (h == 0 or !g_sockets[h - 1].used or g_sockets[h - 1].is_lost) {
            return;
        }
        const me: *MockSocket = &g_sockets[h - 1];
        var lbuf: [msg_cap]u8 = undefined;
        const left: []const u8 = bufPrint(&lbuf, "LEFT {d}", .{me.id}) catch "";
        var j: usize = 0;
        while (j < max_sock) : (j += 1) {
            const other: *MockSocket = &g_sockets[j];
            if (other.used and other.id != 0 and other.id != me.id and sameRoom(me, other)) {
                sockEnqueue(other, left);
            }
        }
        me.used = false;
    }
};

fn sameRoom(a: *const MockSocket, b: *const MockSocket) bool {
    if (a.room_len != b.room_len) {
        return false;
    }
    return eql(u8, a.room[0..a.room_len], b.room[0..b.room_len]);
}

const mock_rtc = struct {
    pub const Handle = u32;
    pub const Event = RtcEvent;
    pub const EventKind = RtcEventKind;

    pub fn create() Handle {
        var i: usize = 0;
        while (i < max_pc) : (i += 1) {
            if (!g_pcs[i].used) {
                g_pcs[i] = .{ .used = true, .linked = 0, .events = undefined, .head = 0, .count = 0 };
                return @intCast(i + 1);
            }
        }
        return 0;
    }

    pub fn createOffer(h: Handle) void {
        if (h == 0 or !g_pcs[h - 1].used) {
            return;
        }
        var ob: [msg_cap]u8 = undefined;
        const offer: []const u8 = bufPrint(&ob, "SDP:offer:pc={d}", .{h}) catch return;
        pcEnqueue(&g_pcs[h - 1], .local_offer, 0, offer);
        var ib: [msg_cap]u8 = undefined;
        const ice: []const u8 = bufPrint(&ib, "ICE:pc={d}", .{h}) catch return;
        pcEnqueue(&g_pcs[h - 1], .local_ice, 0, ice);
    }

    pub fn setRemote(h: Handle, is_offer: bool, sdp: []const u8) void {
        if (h == 0 or !g_pcs[h - 1].used) {
            return;
        }
        const me: *MockPc = &g_pcs[h - 1];
        if (me.linked != 0) {
            return;
        } // already wired (e.g. offerer getting the answer)
        const src: u32 = parsePc(sdp);
        if (src == 0 or src > max_pc or !g_pcs[src - 1].used) {
            return;
        }
        // Wire the two pcs together, both ways, and open both channels on each.
        if (!g_finds_no_way) {
            me.linked = src;
            g_pcs[src - 1].linked = h;
            pcEnqueue(me, .channel_open, 0, "");
            pcEnqueue(me, .channel_open, 1, "");
            pcEnqueue(&g_pcs[src - 1], .channel_open, 0, "");
            pcEnqueue(&g_pcs[src - 1], .channel_open, 1, "");
        }
        if (is_offer) {
            var ab: [msg_cap]u8 = undefined;
            const ans: []const u8 = bufPrint(&ab, "SDP:answer:pc={d}", .{h}) catch return;
            pcEnqueue(me, .local_answer, 0, ans);
            var ib: [msg_cap]u8 = undefined;
            const ice: []const u8 = bufPrint(&ib, "ICE:pc={d}", .{h}) catch return;
            pcEnqueue(me, .local_ice, 0, ice);
        }
    }

    pub fn addIce(h: Handle, cand: []const u8) void {
        _ = h;
        _ = cand; // linkage is via the SDP in this mock; ICE is just accepted
    }

    pub fn send(h: Handle, channel: u8, bytes: []const u8) void {
        if (h == 0 or !g_pcs[h - 1].used) {
            return;
        }
        const me: *MockPc = &g_pcs[h - 1];
        if (me.linked == 0 or me.linked > max_pc) {
            return;
        }
        pcEnqueue(&g_pcs[me.linked - 1], .data, channel, bytes);
    }

    pub fn poll(h: Handle, out: []u8) ?Event {
        if (h == 0 or !g_pcs[h - 1].used) {
            return null;
        }
        const me: *MockPc = &g_pcs[h - 1];
        if (me.count == 0) {
            return null;
        }
        const e: Ev = me.events[me.head];
        me.head = (me.head + 1) % q_cap;
        me.count -= 1;
        const n: usize = @min(e.len, out.len);
        @memcpy(out[0..n], e.buf[0..n]);
        return .{ .kind = e.kind, .channel = e.channel, .payload = out[0..n] };
    }

    pub fn close(h: Handle) void {
        if (h == 0 or h > max_pc) {
            return;
        }
        g_pcs[h - 1].used = false;
    }

    pub fn milliseconds() f64 {
        return g_now_ms;
    }
};

// Simulate every live peer connection failing (as if ICE gave up). Each linked
// pc gets a "failed" connectionState event, which net_core surfaces + acts on.
fn mockFailAll() void {
    var i: usize = 0;
    while (i < max_pc) : (i += 1) {
        if (g_pcs[i].used and g_pcs[i].linked != 0) {
            pcEnqueue(&g_pcs[i], .state, 0, "failed");
        }
    }
}

// Simulate the signaling socket dropping: the server notices and tells the room
// (LEFT), and the socket is gone so the owner's client sees state == closed.
fn mockDropSocket(h: u32) void {
    if (h == 0 or h > max_sock or !g_sockets[h - 1].used) {
        return;
    }
    const me: *MockSocket = &g_sockets[h - 1];
    var lbuf: [msg_cap]u8 = undefined;
    const left: []const u8 = bufPrint(&lbuf, "LEFT {d}", .{me.id}) catch "";
    var j: usize = 0;
    while (j < max_sock) : (j += 1) {
        const other: *MockSocket = &g_sockets[j];
        if (other.used and other.id != 0 and other.id != me.id and sameRoom(me, other)) {
            sockEnqueue(other, left);
        }
    }
    me.used = false;
}

// A signaling socket breaks, and only its owner knows. The server hears nothing of it at first - Render's front tells
// it 10 to 20 seconds later - and counts it as in the room until `mockDropSocket`.
fn mockLoseSocket(h: u32) void {
    g_sockets[h - 1].is_lost = true;
}

const TestSession = core.Net(mock_ws, mock_rtc).Session;

/// A transport with no direct connections at all, as on a native platform, where WebRTC does not exist: `create`
/// answers 0, and the rest do nothing.
const no_rtc = struct {
    pub const Handle = u32;
    pub const Event = RtcEvent;
    pub const EventKind = RtcEventKind;

    pub fn create() Handle {
        return 0;
    }
    pub fn createOffer(h: Handle) void {
        _ = h;
    }
    pub fn setRemote(h: Handle, is_offer: bool, sdp: []const u8) void {
        _ = h;
        _ = is_offer;
        _ = sdp;
    }
    pub fn addIce(h: Handle, cand: []const u8) void {
        _ = h;
        _ = cand;
    }
    pub fn send(h: Handle, channel: u8, bytes: []const u8) void {
        _ = h;
        _ = channel;
        _ = bytes;
    }
    pub fn poll(h: Handle, out: []u8) ?Event {
        _ = h;
        _ = out;
        return null;
    }
    pub fn close(h: Handle) void {
        _ = h;
    }
    pub fn milliseconds() f64 {
        return g_now_ms;
    }
};

/// Sessions over the fake signaling server with no direct connections: every peer relayed through it.
const RelayOnlySession = core.Net(mock_ws, no_rtc).Session;

// ------------------------------------------------------------------ event log

const RecKind = enum {
    joined_as,
    peer_joined,
    peer_state,
    channel_open,
    message,
    peer_left,
    host_changed,
    room_full,
    room_taken,
};
const Rec = struct {
    kind: RecKind,
    peer: u32,
    channel: u8,
    data: [64]u8,
    data_len: usize,
};

const Log = struct {
    recs: [256]Rec,
    count: usize,

    fn init() Log {
        return .{ .recs = undefined, .count = 0 };
    }

    fn add(self: *Log, ev: core.Event) void {
        if (self.count >= self.recs.len) {
            return;
        }
        var r: Rec = .{ .kind = .joined_as, .peer = 0, .channel = 0, .data = undefined, .data_len = 0 };
        switch (ev) {
            .joined_as => |id| {
                r.kind = .joined_as;
                r.peer = id;
            },
            .peer_joined => |id| {
                r.kind = .peer_joined;
                r.peer = id;
            },
            .peer_state => |ps| {
                r.kind = .peer_state;
                r.peer = ps.peer;
                r.channel = @backingInt(ps.state);
            },
            .channel_open => |c| {
                r.kind = .channel_open;
                r.peer = c.peer;
                r.channel = c.channel;
            },
            .peer_left => |id| {
                r.kind = .peer_left;
                r.peer = id;
            },
            .host_changed => |id| {
                r.kind = .host_changed;
                r.peer = id;
            },
            .room_full => {
                r.kind = .room_full;
            },
            .room_taken => {
                r.kind = .room_taken;
            },
            .message => |m| {
                r.kind = .message;
                r.peer = m.peer;
                r.channel = m.channel;
                const n: usize = @min(m.bytes.len, r.data.len);
                @memcpy(r.data[0..n], m.bytes[0..n]);
                r.data_len = n;
            },
        }
        self.recs[self.count] = r;
        self.count += 1;
    }

    fn has(self: *const Log, kind: RecKind, peer: u32) bool {
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            if (self.recs[i].kind == kind and self.recs[i].peer == peer) {
                return true;
            }
        }
        return false;
    }

    fn hasState(self: *const Log, peer: u32, state: core.ConnState) bool {
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            const r: Rec = self.recs[i];
            if (r.kind == .peer_state and r.peer == peer and r.channel == @backingInt(state)) {
                return true;
            }
        }
        return false;
    }

    fn hasChannel(self: *const Log, peer: u32, channel: u8) bool {
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            const r: Rec = self.recs[i];
            if (r.kind == .channel_open and r.peer == peer and r.channel == channel) {
                return true;
            }
        }
        return false;
    }

    fn message(self: *const Log, peer: u32, channel: u8) ?[]const u8 {
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            const r: *const Rec = &self.recs[i];
            if (r.kind == .message and r.peer == peer and r.channel == channel) {
                return r.data[0..r.data_len];
            }
        }
        return null;
    }
};

fn pump(sessions: []const *TestSession, logs: []Log, rounds: usize) void {
    pumpSessions(TestSession, sessions, logs, rounds);
}

/// Pumps every session's poll loop `rounds` times, logging what each reports - for sessions of any transports.
fn pumpSessions(
    comptime Session: type,
    sessions: []const *Session,
    logs: []Log,
    rounds: usize,
) void {
    var r: usize = 0;
    while (r < rounds) : (r += 1) {
        var i: usize = 0;
        while (i < sessions.len) : (i += 1) {
            var buf: [1024]u8 = undefined;
            while (sessions[i].poll(&buf)) |ev| {
                logs[i].add(ev);
            }
        }
    }
}

fn expect(ok: bool) !void {
    if (!ok) {
        return error.MeshAssertFailed;
    }
}

// ------------------------------------------------------------------ the tests

test "two peers connect, channels open, messages flow both ways" {
    resetMocks();
    var a: TestSession = .init();
    var b: TestSession = .init();
    a.connect("mock://server", "room-x");
    b.connect("mock://server", "room-x");

    var sessions = [_]*TestSession{ &a, &b };
    var logs = [_]Log{ Log.init(), Log.init() };
    pump(&sessions, &logs, 24);

    // A is peer 1, B is peer 2 (ids handed out in join order).
    try expect(logs[0].has(.joined_as, 1));
    try expect(logs[1].has(.joined_as, 2));
    // Each sees the other as a peer.
    try expect(logs[0].has(.peer_joined, 2));
    try expect(logs[1].has(.peer_joined, 1));
    // Both channels open on both sides.
    try expect(logs[0].hasChannel(2, 0) and logs[0].hasChannel(2, 1));
    try expect(logs[1].hasChannel(1, 0) and logs[1].hasChannel(1, 1));

    // A broadcasts on the reliable channel; B receives it.
    a.broadcast(1, "hi-from-a");
    // B broadcasts on the unreliable channel; A receives it.
    b.broadcast(0, "hi-from-b");
    pump(&sessions, &logs, 8);

    const at_b: ?[]const u8 = logs[1].message(1, 1);
    try expect(at_b != null);
    try expect(eql(u8, at_b.?, "hi-from-a"));
    const at_a: ?[]const u8 = logs[0].message(2, 0);
    try expect(at_a != null);
    try expect(eql(u8, at_a.?, "hi-from-b"));
}

test "three-peer full mesh: a broadcast reaches both others" {
    resetMocks();
    var a: TestSession = .init();
    var b: TestSession = .init();
    var c: TestSession = .init();
    a.connect("mock://s", "tri");
    b.connect("mock://s", "tri");
    c.connect("mock://s", "tri");

    var sessions = [_]*TestSession{ &a, &b, &c };
    var logs = [_]Log{ Log.init(), Log.init(), Log.init() };
    pump(&sessions, &logs, 40);

    // A(1) sees 2 and 3; B(2) sees 1 and 3; C(3) sees 1 and 2.
    try expect(logs[0].has(.peer_joined, 2) and logs[0].has(.peer_joined, 3));
    try expect(logs[1].has(.peer_joined, 1) and logs[1].has(.peer_joined, 3));
    try expect(logs[2].has(.peer_joined, 1) and logs[2].has(.peer_joined, 2));
    // Every pair has an open reliable channel.
    try expect(logs[0].hasChannel(2, 1) and logs[0].hasChannel(3, 1));
    try expect(logs[1].hasChannel(1, 1) and logs[1].hasChannel(3, 1));
    try expect(logs[2].hasChannel(1, 1) and logs[2].hasChannel(2, 1));

    // A broadcasts once; both B and C get it directly (mesh, not relayed).
    a.broadcast(1, "mesh-hello");
    pump(&sessions, &logs, 10);
    const at_b: ?[]const u8 = logs[1].message(1, 1);
    const at_c: ?[]const u8 = logs[2].message(1, 1);
    try expect(at_b != null and eql(u8, at_b.?, "mesh-hello"));
    try expect(at_c != null and eql(u8, at_c.?, "mesh-hello"));
}

test "a peer leaving is reported to the others" {
    resetMocks();
    var a: TestSession = .init();
    var b: TestSession = .init();
    a.connect("mock://s", "bye");
    b.connect("mock://s", "bye");
    var sessions = [_]*TestSession{ &a, &b };
    var logs = [_]Log{ Log.init(), Log.init() };
    pump(&sessions, &logs, 24);
    try expect(logs[0].has(.peer_joined, 2));

    // B leaves; A should be told.
    b.disconnect();
    pump(&sessions, &logs, 8);
    try expect(logs[0].has(.peer_left, 2));
}

test "a failed connection falls back to relaying through the server" {
    resetMocks();
    var a: TestSession = .init();
    var b: TestSession = .init();

    a.connect("mock://s", "fail");
    b.connect("mock://s", "fail");
    var sessions = [_]*TestSession{ &a, &b };
    var logs = [_]Log{ Log.init(), Log.init() };
    pump(&sessions, &logs, 24);
    try expect(logs[0].hasChannel(2, 1)); // direct connection first

    // Both direct connections fail (ICE gives up).
    mockFailAll();
    pump(&sessions, &logs, 8);

    // Peers are NOT dropped - each side switches that peer to relay mode.
    try expect(logs[0].hasState(2, .relayed));
    try expect(logs[1].hasState(1, .relayed));
    try expect(!logs[0].has(.peer_left, 2));
    try expect(!logs[1].has(.peer_left, 1));

    // And messages still flow - now bounced through the (mock) server relay.
    a.broadcast(1, "relayed-msg");
    pump(&sessions, &logs, 8);
    const at_b: ?[]const u8 = logs[1].message(1, 1);
    try expect(at_b != null and eql(u8, at_b.?, "relayed-msg"));
}

/// A star of two whose browsers find no way to each other and stay silent: the host is peer 1, the guest peer 2.
const SilentPair = struct {
    host: TestSession = .initWithConfig(.{ .topology = .star, .is_host = true }),
    guest: TestSession = .initWithConfig(.{ .topology = .star }),
    logs: [2]Log = @splat(Log.init()),

    fn meet(self: *SilentPair) void {
        resetMocks();
        g_finds_no_way = true;
        self.host.connect("mock://s", "silent-9");
        self.guest.connect("mock://s", "silent-9");
        self.pumpBoth(24);
    }

    fn pumpBoth(self: *SilentPair, rounds: usize) void {
        const sessions = [_]*TestSession{ &self.host, &self.guest };
        pump(&sessions, &self.logs, rounds);
    }

    fn areRelayed(self: *const SilentPair) [2]bool {
        return .{ self.logs[0].hasState(2, .relayed), self.logs[1].hasState(1, .relayed) };
    }

    /// Neither has lost the other, and what each says arrives.
    fn expectBothHeard(self: *SilentPair) !void {
        try expect(!self.logs[0].has(.peer_left, 2) and !self.logs[1].has(.peer_left, 1));
        self.host.broadcast(1, "welcome-camp");
        self.guest.sendTo(1, 1, "here-i-am");
        self.pumpBoth(8);
        const from_host: ?[]const u8 = self.logs[1].message(1, 1);
        const from_guest: ?[]const u8 = self.logs[0].message(2, 1);
        try expect(from_host != null and eql(u8, from_host.?, "welcome-camp"));
        try expect(from_guest != null and eql(u8, from_guest.?, "here-i-am"));
    }
};

test "a direct connection that neither opens nor fails is given up after ten seconds" {
    var pair: SilentPair = .{};
    pair.meet();
    g_now_ms += 9_999;
    pair.pumpBoth(4);
    try expect(eql(bool, &pair.areRelayed(), &.{ false, false }));
    g_now_ms += 1;
    pair.pumpBoth(4);
    try expect(eql(bool, &pair.areRelayed(), &.{ true, true }));
    try pair.expectBothHeard();
}

test "whoever finds no way tells the other, whose own browser says nothing" {
    // The clock stands still: what the other one does, it does because it was told.
    for ([_]bool{ true, false }) |is_host_hidden| {
        var pair: SilentPair = .{};
        pair.meet();
        const hidden: *TestSession = if (is_host_hidden) &pair.host else &pair.guest;
        pcEnqueue(&g_pcs[hidden.peers[0].pc - 1], .state, 0, "failed");
        pair.pumpBoth(4);
        try expect(eql(bool, &pair.areRelayed(), &.{ true, true }));
        try pair.expectBothHeard();
    }
}

test "a friend whose game sleeps for an hour still gets a direct connection, and keeps it" {
    resetMocks();
    var host: TestSession = .initWithConfig(.{ .topology = .star, .is_host = true });
    var guest: TestSession = .initWithConfig(.{ .topology = .star });
    const sessions = [_]*TestSession{ &host, &guest };
    var logs: [2]Log = @splat(Log.init());
    host.connect("mock://s", "sleepy-31");
    pump(sessions[0..1], logs[0..1], 6);
    guest.connect("mock://s", "sleepy-31");
    // The host has sent the code and looks at the messenger: only the guest's game runs.
    for (0..60) |_| {
        pump(sessions[1..2], logs[1..2], 1);
        g_now_ms += 60_000;
    }
    try expect(logs[1].has(.peer_joined, 1));
    pump(&sessions, &logs, 24);
    g_now_ms += 60_000;
    pump(&sessions, &logs, 4);
    try expect(logs[0].hasChannel(2, 1) and logs[1].hasChannel(1, 1));
    try expect(!logs[0].hasState(2, .relayed) and !logs[1].hasState(1, .relayed));
}

test "with no direct connections at all, peers relay through the server from the start" {
    resetMocks();
    var a: RelayOnlySession = .init();
    var b: RelayOnlySession = .init();
    a.connect("mock://s", "native");
    b.connect("mock://s", "native");
    var sessions = [_]*RelayOnlySession{ &a, &b };
    var logs = [_]Log{ Log.init(), Log.init() };
    pumpSessions(RelayOnlySession, &sessions, &logs, 24);

    // Each sees the other join already relayed: no direct connection is tried, and none is waited for.
    try expect(logs[0].has(.peer_joined, 2));
    try expect(logs[0].hasState(2, .relayed));
    try expect(logs[1].hasState(1, .relayed));

    // Messages flow through the (mock) server's relay both ways.
    a.broadcast(1, "from-a");
    b.broadcast(1, "from-b");
    pumpSessions(RelayOnlySession, &sessions, &logs, 8);
    const at_b: ?[]const u8 = logs[1].message(1, 1);
    const at_a: ?[]const u8 = logs[0].message(2, 1);
    try expect(at_b != null and eql(u8, at_b.?, "from-a"));
    try expect(at_a != null and eql(u8, at_a.?, "from-b"));
}

test "a mixed room - one side with direct connections, one without - relays both ways" {
    resetMocks();
    // `a` can make direct connections (a browser); `b` cannot (a native app).
    var a: TestSession = .init();
    var b: RelayOnlySession = .init();
    a.connect("mock://s", "mixed");
    b.connect("mock://s", "mixed");
    var logs = [_]Log{ Log.init(), Log.init() };
    var sessions_a = [_]*TestSession{&a};
    var sessions_b = [_]*RelayOnlySession{&b};
    for (0..24) |_| {
        pumpSessions(TestSession, &sessions_a, logs[0..1], 1);
        pumpSessions(RelayOnlySession, &sessions_b, logs[1..2], 1);
    }
    // `a` must not wait for a direct connection that `b` cannot make: both relay.
    try expect(logs[0].hasState(2, .relayed));
    try expect(logs[1].hasState(1, .relayed));
    a.broadcast(1, "from-a");
    b.broadcast(1, "from-b");
    for (0..8) |_| {
        pumpSessions(TestSession, &sessions_a, logs[0..1], 1);
        pumpSessions(RelayOnlySession, &sessions_b, logs[1..2], 1);
    }
    const at_b: ?[]const u8 = logs[1].message(1, 1);
    const at_a: ?[]const u8 = logs[0].message(2, 1);
    try expect(at_b != null and eql(u8, at_b.?, "from-a"));
    try expect(at_a != null and eql(u8, at_a.?, "from-b"));
}

test "reconnects and re-establishes peers after the signaling socket drops" {
    resetMocks();
    var a: TestSession = .init();
    var b: TestSession = .init();

    a.connect("mock://s", "recon");
    b.connect("mock://s", "recon");
    var sessions = [_]*TestSession{ &a, &b };
    var logs = [_]Log{ Log.init(), Log.init() };
    pump(&sessions, &logs, 24);
    try expect(logs[0].hasChannel(2, 1)); // connected directly first

    // A's signaling socket drops (server slept / network changed).
    mockDropSocket(a.sock);
    // Reconnecting needs the cooldown to elapse, then a fresh handshake.
    pump(&sessions, &logs, 120);

    // A is connected again with a FRESH id, and B saw A's old id leave.
    try expect(a.isReady());
    try expect(logs[1].has(.peer_left, 1)); // B dropped A's old id (1)
    const new_a: u32 = a.myId();
    try expect(new_a != 1);

    // Messages flow again over the re-established connection (from A's new id).
    a.broadcast(1, "back-online");
    pump(&sessions, &logs, 12);
    const at_b: ?[]const u8 = logs[1].message(new_a, 1);
    try expect(at_b != null and eql(u8, at_b.?, "back-online"));
}

const Emote = struct { kind: u32 = 0, x: f32 = 0, y: f32 = 0 };

test "typed messages round-trip a serialized struct over the mesh" {
    resetMocks();
    var a: TestSession = .init();
    var b: TestSession = .init();

    a.connect("mock://s", "typed");
    b.connect("mock://s", "typed");
    var sessions = [_]*TestSession{ &a, &b };
    var logs = [_]Log{ Log.init(), Log.init() };
    pump(&sessions, &logs, 24);
    try expect(logs[0].hasChannel(2, 1));

    // Send a structured, multi-field message (tag 7) - not hand-packed bytes.
    typed.broadcast(&a, 1, 7, Emote{ .kind = 3, .x = 1.5, .y = -2.25 });
    pump(&sessions, &logs, 8);

    const raw: ?[]const u8 = logs[1].message(1, 1); // from A (id 1), reliable channel
    try expect(raw != null);
    try expect(typed.tag(raw.?).? == 7);
    const decoded: Emote = try typed.decode(Emote, raw.?, std.heap.page_allocator);
    try expect(decoded.kind == 3);
    try expect(decoded.x == 1.5 and decoded.y == -2.25);
}

test "a full room turns away the extra peer" {
    resetMocks();
    const n = core.max_peers + 1;
    var sess: [n]TestSession = undefined;
    var logs: [n]Log = undefined;
    var ptrs: [n]*TestSession = undefined;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        sess[i] = TestSession.init();
        logs[i] = Log.init();
        ptrs[i] = &sess[i];
        sess[i].connect("mock://s", "packed");
    }
    pump(&ptrs, &logs, 60);

    // Exactly max_peers got in (each with a joined_as); the extra got room_full.
    var joined: usize = 0;
    i = 0;
    while (i < n) : (i += 1) {
        if (logs[i].has(.joined_as, @intCast(i + 1))) {
            joined += 1;
        }
    }
    try expect(joined == core.max_peers);
    try expect(logs[core.max_peers].has(.room_full, 0));
    try expect(!sess[core.max_peers].isActive()); // rejected -> stops trying
}

test "host is the lowest-id peer and migrates when it leaves" {
    resetMocks();
    var a: TestSession = .init();
    var b: TestSession = .init();
    var c: TestSession = .init();

    a.connect("mock://s", "host");
    b.connect("mock://s", "host");
    c.connect("mock://s", "host");
    var ptrs = [_]*TestSession{ &a, &b, &c };
    var logs = [_]Log{ Log.init(), Log.init(), Log.init() };
    pump(&ptrs, &logs, 40);

    // A (id 1) is the host, and everyone agrees on it.
    try expect(a.isHost());
    try expect(!b.isHost() and !c.isHost());
    try expect(a.hostId() == 1 and b.hostId() == 1 and c.hostId() == 1);
    try expect(logs[1].has(.host_changed, 1));

    // A leaves - the host migrates to the next lowest id (B = 2).
    a.disconnect();
    pump(&ptrs, &logs, 40);
    try expect(b.isHost());
    try expect(b.hostId() == 2 and c.hostId() == 2);
    try expect(logs[1].has(.host_changed, 2));
}

test "a room name is one word and a number, the same for the same seed, and there are many" {
    var first_room: [16]u8 = undefined;
    var second_room: [16]u8 = undefined;
    try expect(eql(u8, core.generateRoomName(12345, &first_room), core.generateRoomName(12345, &second_room)));

    var changes: usize = 0;
    var last_buf: [16]u8 = @splat(0);
    for (0..2000) |seed| {
        const name: []const u8 = core.generateRoomName(seed, &first_room);
        const dash: usize = indexOfScalar(u8, name, '-') orelse return error.MeshAssertFailed;
        try expect(dash >= 3 and dash <= 8);
        for (name[0..dash]) |letter| {
            try expect(letter >= 'a' and letter <= 'z');
        }
        const number: u32 = try parseInt(u32, name[dash + 1 ..], 10);
        try expect(number >= 1 and number <= 99 and name[dash + 1] != '0');
        // A name that comes out of the generator is tidy already.
        try expect(eql(u8, core.tidyRoomName(name, &second_room), name));
        changes += @intFromBool(!startsWith(u8, &last_buf, name));
        last_buf = @splat(0);
        @memcpy(last_buf[0..name.len], name);
    }
    try expect(changes == 2000);

    // Where a name has no room, there is none.
    try expect(core.generateRoomName(12345, first_room[0..4]).len == 0);
}

test "a room name is understood however it is typed" {
    var room: [16]u8 = undefined;
    for ([_][]const u8{ "witty-5", "Witty 5", "WITTY5", " witty - 5\r\n", "'witty_5'", "witty--5" }) |written| {
        try expect(eql(u8, core.tidyRoomName(written, &room), "witty-5"));
    }
    try expect(eql(u8, core.tidyRoomName("Brave otter 42", &room), "brave-otter-42"));
    try expect(core.tidyRoomName(" - ", &room).len == 0);
    // No dash is left over at the end of a buffer that is too short.
    try expect(eql(u8, core.tidyRoomName("witty-5", room[0..6]), "witty"));
}

test "star topology supports 16 peers (1 host + 15 guests), O(N) links, and no host migration" {
    resetMocks();
    const total: usize = core.max_peers;
    try expect(total == 16);

    var sess: [total + 1]TestSession = undefined;
    var logs: [total + 1]Log = undefined;
    var ptrs: [total + 1]*TestSession = undefined;
    var i: usize = 0;
    while (i < total + 1) : (i += 1) {
        sess[i] = TestSession.initWithConfig(.{ .topology = .star });
        logs[i] = Log.init();
        ptrs[i] = &sess[i];
    }

    // Host joins first (id 1), followed by 15 guests (ids 2..16), plus 17th rejected with room_full.
    sess[0].connect("mock://s", "alpine-star");
    pump(ptrs[0..1], logs[0..1], 6);
    i = 1;
    while (i < total + 1) : (i += 1) {
        sess[i].connect("mock://s", "alpine-star");
    }
    pump(&ptrs, &logs, 90);

    // 17th peer is rejected; host has 15 active links; each of 15 guests has ONLY 1 link (to host 1).
    try expect(logs[total].has(.room_full, 0));
    try expect(sess[0].isHost() and sess[0].hostId() == 1);
    try expect(sess[0].activePeerCount() == total - 1);
    i = 1;
    while (i < total) : (i += 1) {
        try expect(!sess[i].isHost());
        try expect(sess[i].hostId() == 1);
        try expect(sess[i].activePeerCount() == 1);
        try expect(logs[i].hasChannel(1, 0));
        try expect(logs[i].hasChannel(1, 1));
    }

    // Coalesced host broadcast reaches all 15 guests, and every guest reaches host on Ch 0 & Ch 1.
    sess[0].broadcast(1, "welcome-camp");
    i = 1;
    while (i < total) : (i += 1) {
        sess[i].sendTo(1, 0, "hiker-pose");
    }
    pump(ptrs[0..total], logs[0..total], 24);
    i = 1;
    while (i < total) : (i += 1) {
        const from_host: ?[]const u8 = logs[i].message(1, 1);
        try expect(from_host != null and eql(u8, from_host.?, "welcome-camp"));
        const from_guest: ?[]const u8 = logs[0].message(@intCast(i + 1), 0);
        try expect(from_guest != null and eql(u8, from_guest.?, "hiker-pose"));
    }

    // Host disconnects -> all 15 guests receive peer_left(1) with ZERO host migration!
    sess[0].disconnect();
    pump(ptrs[0..total], logs[0..total], 30);
    i = 1;
    while (i < total) : (i += 1) {
        try expect(logs[i].has(.peer_left, 1));
        try expect(!sess[i].isHost());
        try expect(sess[i].hostId() == 1);
        try expect(sess[i].activePeerCount() == 0);
    }
}

/// A host whose line to the server breaks, with the players on both sides from browsers (`TestSession`) or native
/// programs (`RelayOnlySession`).
fn loseTheHostsLine(comptime HostSession: type, comptime GuestSession: type) !void {
    resetMocks();
    const room: []const u8 = "lost-line-17";
    var host: HostSession = .initWithConfig(.{ .topology = .star, .is_host = true });
    var guests: [2]GuestSession = @splat(.initWithConfig(.{ .topology = .star }));
    const hosts = [_]*HostSession{&host};
    const pointers = [_]*GuestSession{ &guests[0], &guests[1] };
    var host_logs = [_]Log{Log.init()};
    var logs: [2]Log = @splat(Log.init());

    // Its line breaks while the host waits for its friends. The server has not missed it yet.
    host.connect("mock://s", room);
    pumpSessions(HostSession, &hosts, &host_logs, 6);
    try expect(host.isHost() and host.myId() == 1);
    const lost_socket: u32 = host.sock;
    mockLoseSocket(lost_socket);

    // Somebody comes in before the host is back, and can only guess that the old line is the host.
    guests[0].connect("mock://s", room);
    pumpSessions(GuestSession, pointers[0..1], logs[0..1], 6);
    try expect(guests[0].hostId() == 1);

    // The host comes back under a new number. Then one more comes in, whom the server tells of both.
    pumpSessions(HostSession, &hosts, &host_logs, 60);
    const host_id: u32 = host.myId();
    try expect(host_id == 3 and host.isHost());
    guests[1].connect("mock://s", room);
    for (0..60) |_| {
        pumpSessions(HostSession, &hosts, &host_logs, 1);
        pumpSessions(GuestSession, &pointers, &logs, 1);
    }

    // Both have given up the old line for the host. At last the server misses it too, and that is nothing to anybody.
    try expect(guests[0].activePeerCount() == 1 and guests[1].activePeerCount() == 1);
    mockDropSocket(lost_socket);
    for (0..12) |_| {
        pumpSessions(HostSession, &hosts, &host_logs, 1);
        pumpSessions(GuestSession, &pointers, &logs, 1);
    }
    try expect(host.activePeerCount() == 2);
    host.broadcast(1, "welcome-camp");
    for (&guests) |*guest| {
        guest.sendTo(guest.hostId(), 1, "here-i-am");
    }
    for (0..12) |_| {
        pumpSessions(HostSession, &hosts, &host_logs, 1);
        pumpSessions(GuestSession, &pointers, &logs, 1);
    }
    for (&guests, &logs) |*guest, *log| {
        try expect(guest.hostId() == host_id and guest.activePeerCount() == 1);
        try expect(!log.has(.peer_left, host_id));
        const from_host: ?[]const u8 = log.message(host_id, 1);
        try expect(from_host != null and eql(u8, from_host.?, "welcome-camp"));
        const from_guest: ?[]const u8 = host_logs[0].message(guest.myId(), 1);
        try expect(from_guest != null and eql(u8, from_guest.?, "here-i-am"));
    }
}

test "in a star the host stays the host when its line breaks, also while the server still counts the old one" {
    try loseTheHostsLine(TestSession, TestSession);
    try loseTheHostsLine(TestSession, RelayOnlySession);
    try loseTheHostsLine(RelayOnlySession, TestSession);
    try loseTheHostsLine(RelayOnlySession, RelayOnlySession);
}

test "in a star a guest stays with the host who spoke first" {
    resetMocks();
    var sessions: [3]TestSession = .{
        .initWithConfig(.{ .topology = .star, .is_host = true }),
        .initWithConfig(.{ .topology = .star }),
        .initWithConfig(.{ .topology = .star, .is_host = true }),
    };
    const pointers = [_]*TestSession{ &sessions[0], &sessions[1], &sessions[2] };
    var logs: [3]Log = @splat(Log.init());
    // The third takes the room for its own, as a host does that has been in it before.
    sessions[2].connect("mock://s", "two-hosts-22");
    pump(pointers[2..3], logs[2..3], 24);
    mockLoseSocket(sessions[2].sock);
    mockDropSocket(sessions[2].sock);
    for (pointers, 1..) |session, count| {
        if (count < 3) {
            session.connect("mock://s", "two-hosts-22");
        }
        pump(pointers[0..count], logs[0..count], if (count < 3) 24 else 60);
    }
    try expect(sessions[2].isHost());
    try expect(sessions[1].hostId() == sessions[0].myId() and sessions[1].activePeerCount() == 1);
    try expect(!logs[1].has(.peer_left, sessions[0].myId()));
}

test "a host is told when its room is another one's, and takes a room of its own" {
    resetMocks();
    var sessions: [3]TestSession = .{
        .initWithConfig(.{ .topology = .star, .is_host = true }),
        .initWithConfig(.{ .topology = .star }),
        .initWithConfig(.{ .topology = .star, .is_host = true }),
    };
    const pointers = [_]*TestSession{ &sessions[0], &sessions[1], &sessions[2] };
    var logs: [3]Log = @splat(Log.init());
    for (pointers, 1..) |session, count| {
        session.connect("mock://s", "witty-5");
        pump(pointers[0..count], logs[0..count], 24);
    }
    try expect(logs[2].has(.room_taken, 0) and !sessions[2].isReady());
    // It never says that it is in, and the two others play on.
    try expect(!logs[2].has(.joined_as, 3));
    try expect(sessions[0].activePeerCount() == 1 and sessions[1].activePeerCount() == 1);

    sessions[2].connect("mock://s", "sunny-31");
    pump(&pointers, &logs, 24);
    try expect(sessions[2].isReady() and sessions[2].isHost());

    // Its own old line is no other host: once the room is its own, it comes back to it.
    mockLoseSocket(sessions[2].sock);
    pump(&pointers, &logs, 60);
    try expect(sessions[2].isReady() and sessions[2].isHost());
}
