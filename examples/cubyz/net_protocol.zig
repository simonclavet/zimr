//! Encrypted multiplayer wire protocol and cryptographic player identity (`examples/cubyz/net_protocol.zig`).
//!
//! Built directly on `zimr`'s pure-Zig `net_core` (`SecureChannel`, `LocalChannelPair`,
//! `WebSocketServer`) and Zig's `std.crypto`, replacing upstream's global packet dispatch tables
//! and C TLS libraries with flat, explicit structs. Both WebGPU browser clients and native desktop
//! clients talk to the exact same binary WebSocket server loop (`serveWebSocketPeer`).
//!
//! How a connection comes up:
//!   1. Cleartext `handshake_hello`: both sides trade ephemeral X25519 public keys and derive
//!      directional ChaCha20-Poly1305 stream keys plus a shared 32-byte SHA-256 `transcriptHash`.
//!   2. Encrypted `handshake_auth` (client -> server): the client sends its username, signature
//!      algorithm (`ed25519`, `ecdsa_p256_sha256`, or post-quantum `mldsa44`), public key, and a
//!      signature over `transcriptHash` -- binding the player's identity to this exact session.
//!   3. Encrypted `handshake_welcome` (server -> client): the server registers the player in
//!      `ServerWorld` and returns their `player_id`, `world_seed`, and spawn coordinates.
//!      From there on, every chunk, block edit, position update, and chat message rides encrypted
//!      inside `SecureChannel`.

const std = @import("std");
const cubyz_opts = @import("cubyz_opts");
const net_core = if (cubyz_opts.enable_client) @import("zimr").net else @import("net_core");
const items = @import("items.zig");
const player_names = @import("player_names.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const Thread = std.Thread;
const Ed25519 = std.crypto.sign.Ed25519;
const EcdsaP256Sha256 = std.crypto.sign.ecdsa.EcdsaP256Sha256;
const MLDSA44 = std.crypto.sign.mldsa.MLDSA44;
const Sha512 = std.crypto.hash.sha2.Sha512;
const bufPrint = std.fmt.bufPrint;
const readInt = std.mem.readInt;
const writeInt = std.mem.writeInt;
const asBytes = std.mem.asBytes;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;
const indexOf = std.mem.indexOf;
const fromInt = std.enums.fromInt;
const testing_allocator = std.testing.allocator;

/// 2: the blocks are a third of a metre, and a `.block_update` carries a whole `world_sim.Edit`. 3: the land, which
/// each side makes by itself, has lakes and thin trunks.
pub const protocol_version: u32 = 3;
pub const max_packet_payload_bytes: usize = 512 * 1024;
pub const max_player_name_bytes: usize = 48;

/// The three signature algorithms supported for player accounts, mirroring Cubyz's multi-key
/// identity model so servers can transition smoothly if one algorithm is ever retired.
pub const AccountKeyType = enum(u8) {
    ed25519 = 0,
    ecdsa_p256_sha256 = 1,
    mldsa44 = 2,

    /// Exact wire length in bytes of an encoded public key for this algorithm.
    pub fn publicKeyEncodedLength(self: AccountKeyType) usize {
        return switch (self) {
            .ed25519 => Ed25519.PublicKey.encoded_length,
            .ecdsa_p256_sha256 => EcdsaP256Sha256.PublicKey.uncompressed_sec1_encoded_length,
            .mldsa44 => MLDSA44.PublicKey.encoded_length,
        };
    }

    /// Exact wire length in bytes of a detached signature for this algorithm.
    pub fn signatureEncodedLength(self: AccountKeyType) usize {
        return switch (self) {
            .ed25519 => Ed25519.Signature.encoded_length,
            .ecdsa_p256_sha256 => EcdsaP256Sha256.Signature.encoded_length,
            .mldsa44 => MLDSA44.Signature.encoded_length,
        };
    }
};

/// Decoded public key for any of the three supported account algorithms.
/// Used on the server during `AuthenticatedSession.processClientAuthAndBuildWelcome` to verify the
/// client's transcript signature before admitting them into `ServerWorld`.
pub const AccountPublicKey = union(AccountKeyType) {
    ed25519: Ed25519.PublicKey,
    ecdsa_p256_sha256: EcdsaP256Sha256.PublicKey,
    mldsa44: MLDSA44.PublicKey,

    pub const DecodeError = error{
        InvalidKeyLength,
        InvalidKeyEncoding,
    };

    pub const VerifyError = error{
        InvalidSignatureLength,
        InvalidSignatureEncoding,
        SignatureMismatch,
    };

    /// Parse raw public key bytes received inside `handshake_auth`, rejecting malformed encodings.
    pub fn decodeBytes(key_type: AccountKeyType, raw_bytes: []const u8) DecodeError!AccountPublicKey {
        if (raw_bytes.len != key_type.publicKeyEncodedLength()) {
            return error.InvalidKeyLength;
        }
        return switch (key_type) {
            .ed25519 => blk: {
                const fixed: [Ed25519.PublicKey.encoded_length]u8 =
                    raw_bytes[0..Ed25519.PublicKey.encoded_length].*;
                const pk: Ed25519.PublicKey = Ed25519.PublicKey.fromBytes(fixed) catch
                    return error.InvalidKeyEncoding;
                break :blk .{ .ed25519 = pk };
            },
            .ecdsa_p256_sha256 => blk: {
                const pk: EcdsaP256Sha256.PublicKey = EcdsaP256Sha256.PublicKey.fromSec1(raw_bytes) catch
                    return error.InvalidKeyEncoding;
                break :blk .{ .ecdsa_p256_sha256 = pk };
            },
            .mldsa44 => blk: {
                const fixed: [MLDSA44.PublicKey.encoded_length]u8 =
                    raw_bytes[0..MLDSA44.PublicKey.encoded_length].*;
                const pk: MLDSA44.PublicKey = MLDSA44.PublicKey.fromBytes(fixed) catch
                    return error.InvalidKeyEncoding;
                break :blk .{ .mldsa44 = pk };
            },
        };
    }

    /// Serialize this public key into `out_buffer` for sending in `buildClientAuthFrame`.
    pub fn encodeBytes(self: AccountPublicKey, out_buffer: []u8) error{BufferTooSmall}![]u8 {
        const key_type: AccountKeyType = std.meta.activeTag(self);
        const needed: usize = key_type.publicKeyEncodedLength();
        if (out_buffer.len < needed) {
            return error.BufferTooSmall;
        }
        switch (self) {
            .ed25519 => |pk| {
                const encoded: [Ed25519.PublicKey.encoded_length]u8 = pk.toBytes();
                @memcpy(out_buffer[0..encoded.len], &encoded);
            },
            .ecdsa_p256_sha256 => |pk| {
                const encoded: [EcdsaP256Sha256.PublicKey.uncompressed_sec1_encoded_length]u8 =
                    pk.toUncompressedSec1();
                @memcpy(out_buffer[0..encoded.len], &encoded);
            },
            .mldsa44 => |pk| {
                const encoded: [MLDSA44.PublicKey.encoded_length]u8 = pk.toBytes();
                @memcpy(out_buffer[0..encoded.len], &encoded);
            },
        }
        return out_buffer[0..needed];
    }

    /// Check that `signature_bytes` is a valid signature over `message` under this public key.
    /// Called by `processClientAuthAndBuildWelcome` with `message = transcriptHash`.
    pub fn verifySignature(
        self: AccountPublicKey,
        message: []const u8,
        signature_bytes: []const u8,
    ) VerifyError!void {
        const key_type: AccountKeyType = std.meta.activeTag(self);
        if (signature_bytes.len != key_type.signatureEncodedLength()) {
            return error.InvalidSignatureLength;
        }
        switch (self) {
            .ed25519 => |pk| {
                const fixed: [Ed25519.Signature.encoded_length]u8 =
                    signature_bytes[0..Ed25519.Signature.encoded_length].*;
                const sig: Ed25519.Signature = .fromBytes(fixed);
                sig.verify(message, pk) catch return error.SignatureMismatch;
            },
            .ecdsa_p256_sha256 => |pk| {
                const fixed: [EcdsaP256Sha256.Signature.encoded_length]u8 =
                    signature_bytes[0..EcdsaP256Sha256.Signature.encoded_length].*;
                const sig: EcdsaP256Sha256.Signature = .fromBytes(fixed);
                sig.verify(message, pk) catch return error.SignatureMismatch;
            },
            .mldsa44 => |pk| {
                const fixed: [MLDSA44.Signature.encoded_length]u8 =
                    signature_bytes[0..MLDSA44.Signature.encoded_length].*;
                const sig: MLDSA44.Signature = MLDSA44.Signature.fromBytes(fixed) catch
                    return error.InvalidSignatureEncoding;
                sig.verify(message, pk) catch return error.SignatureMismatch;
            },
        }
    }
};

/// A player's three deterministic signing key pairs derived from their account passphrase.
/// Created by `ClientApp.beginRemoteServerConnect` (`cubyz.zig`) when connecting to a server,
/// and wiped with `std.crypto.secureZero` on disconnect so private keys do not linger in RAM.
pub const AccountKeyRing = struct {
    ed25519: Ed25519.KeyPair,
    ecdsa_p256_sha256: EcdsaP256Sha256.KeyPair,
    mldsa44: MLDSA44.KeyPair,

    pub const kdf_rounds: usize = 2048;

    // Distinct per-algorithm domain salts matching Cubyz's `authentication.zig` so compromising
    // one algorithm's key reveals nothing about the other two.
    const ed25519_salt: []const u8 = "n59zw0qz53q05b73q9a50vmso";
    const ecdsa_salt: []const u8 = "4t7z3592a09p85z4piotfh7z";
    const mldsa_salt: []const u8 = "u89564epogz1qi9up5zc94309";

    pub const DeriveError = Allocator.Error || error{KeyDerivationFailed};

    /// Stretch `(account_phrase || salt)` through 2,048 streaming SHA-512 rounds without allocating
    /// a temporary heap buffer, wiping intermediate stack digests before returning the 32-byte seed.
    fn deriveSeed32(
        account_phrase: []const u8,
        salt: []const u8,
    ) [32]u8 {
        var digest: [64]u8 = undefined;
        defer std.crypto.secureZero(u8, &digest);
        var hasher: Sha512 = .init(.{});
        hasher.update(account_phrase);
        hasher.update(salt);
        hasher.final(&digest);

        var next_digest: [64]u8 = undefined;
        defer std.crypto.secureZero(u8, &next_digest);
        var round: usize = 1;
        while (round < kdf_rounds) : (round += 1) {
            Sha512.hash(&digest, &next_digest, .{});
            digest = next_digest;
        }
        return digest[0..32].*;
    }

    /// Deterministically derive Ed25519, ECDSA-P256, and post-quantum MLDSA44 key pairs from a
    /// passphrase. Called by `ClientApp.beginRemoteServerConnect` (`cubyz.zig`) and smoke tests.
    pub fn initFromAccountPhrase(allocator: Allocator, account_phrase: []const u8) DeriveError!AccountKeyRing {
        _ = allocator;
        var ed25519_seed: [32]u8 = deriveSeed32(account_phrase, ed25519_salt);
        defer std.crypto.secureZero(u8, &ed25519_seed);
        var ecdsa_seed: [32]u8 = deriveSeed32(account_phrase, ecdsa_salt);
        defer std.crypto.secureZero(u8, &ecdsa_seed);
        var mldsa_seed: [32]u8 = deriveSeed32(account_phrase, mldsa_salt);
        defer std.crypto.secureZero(u8, &mldsa_seed);

        const ed25519_key_pair: Ed25519.KeyPair = Ed25519.KeyPair.generateDeterministic(ed25519_seed) catch
            return error.KeyDerivationFailed;
        const ecdsa_key_pair: EcdsaP256Sha256.KeyPair = EcdsaP256Sha256.KeyPair.generateDeterministic(ecdsa_seed) catch
            return error.KeyDerivationFailed;
        const mldsa_key_pair: MLDSA44.KeyPair = MLDSA44.KeyPair.generateDeterministic(mldsa_seed) catch
            return error.KeyDerivationFailed;

        return .{
            .ed25519 = ed25519_key_pair,
            .ecdsa_p256_sha256 = ecdsa_key_pair,
            .mldsa44 = mldsa_key_pair,
        };
    }

    /// Zero out all secret key material in memory. Called by `RemoteServerLink.disconnect` (`cubyz.zig`).
    pub fn deinit(self: *AccountKeyRing) void {
        std.crypto.secureZero(u8, asBytes(self));
    }

    /// Extract the tagged public key matching `key_type` so `buildClientAuthFrame` can send it.
    pub fn publicKey(self: *const AccountKeyRing, key_type: AccountKeyType) AccountPublicKey {
        return switch (key_type) {
            .ed25519 => .{ .ed25519 = self.ed25519.public_key },
            .ecdsa_p256_sha256 => .{ .ecdsa_p256_sha256 = self.ecdsa_p256_sha256.public_key },
            .mldsa44 => .{ .mldsa44 = self.mldsa44.public_key },
        };
    }

    /// Sign `message` with `key_type` and write the encoded signature bytes into `out_buffer`.
    /// Passing `signing_noise = null` makes signatures deterministic, which is handy in tests.
    pub fn signMessage(
        self: *const AccountKeyRing,
        key_type: AccountKeyType,
        message: []const u8,
        signing_noise: ?[32]u8,
        out_buffer: []u8,
    ) error{ BufferTooSmall, SigningFailed }![]u8 {
        const needed: usize = key_type.signatureEncodedLength();
        if (out_buffer.len < needed) {
            return error.BufferTooSmall;
        }
        switch (key_type) {
            .ed25519 => {
                const signature: Ed25519.Signature = self.ed25519.sign(message, signing_noise) catch
                    return error.SigningFailed;
                const encoded: [Ed25519.Signature.encoded_length]u8 = signature.toBytes();
                @memcpy(out_buffer[0..encoded.len], &encoded);
            },
            .ecdsa_p256_sha256 => {
                const signature: EcdsaP256Sha256.Signature = self.ecdsa_p256_sha256.sign(message, signing_noise) catch
                    return error.SigningFailed;
                const encoded: [EcdsaP256Sha256.Signature.encoded_length]u8 = signature.toBytes();
                @memcpy(out_buffer[0..encoded.len], &encoded);
            },
            .mldsa44 => {
                const signature: MLDSA44.Signature = self.mldsa44.sign(message, signing_noise) catch
                    return error.SigningFailed;
                const encoded: [MLDSA44.Signature.encoded_length]u8 = signature.toBytes();
                @memcpy(out_buffer[0..encoded.len], &encoded);
            },
        }
        return out_buffer[0..needed];
    }
};

/// Flat enum of every wire packet kind (1-byte tag at the front of every plaintext packet).
/// Replaces upstream's runtime-registered 256-slot global dispatch table with an exhaustive switch.
pub const ProtocolId = enum(u8) {
    handshake_hello = 1,
    handshake_auth = 2,
    handshake_welcome = 3,
    chunk_request = 4,
    chunk_data = 5,
    block_update = 6,
    player_state = 7,
    chat_message = 8,
    item_drop_sync = 9,
    keepalive = 10,
    disconnect = 11,
};

/// Minimal little-endian packet builder used for variable-length payloads (`handshake_auth`,
/// `chunk_data`, and `chat_message`). Fixed-size packets write straight to stack arrays instead.
pub const BinaryWriter = struct {
    bytes: ArrayList(u8) = .empty,

    pub fn deinit(self: *BinaryWriter, allocator: Allocator) void {
        self.bytes.deinit(allocator);
    }

    pub fn writeU8(
        self: *BinaryWriter,
        allocator: Allocator,
        value: u8,
    ) Allocator.Error!void {
        try self.bytes.append(allocator, value);
    }

    pub fn writeLeInt(
        self: *BinaryWriter,
        allocator: Allocator,
        comptime IntType: type,
        value: IntType,
    ) Allocator.Error!void {
        var buf: [@sizeOf(IntType)]u8 = undefined;
        writeInt(IntType, &buf, value, .little);
        try self.bytes.appendSlice(allocator, &buf);
    }

    pub fn writeF32(
        self: *BinaryWriter,
        allocator: Allocator,
        value: f32,
    ) Allocator.Error!void {
        try self.writeLeInt(allocator, u32, @bitCast(value));
    }

    pub fn writeF64(
        self: *BinaryWriter,
        allocator: Allocator,
        value: f64,
    ) Allocator.Error!void {
        try self.writeLeInt(allocator, u64, @bitCast(value));
    }

    pub fn writeSlice(
        self: *BinaryWriter,
        allocator: Allocator,
        data: []const u8,
    ) Allocator.Error!void {
        try self.bytes.appendSlice(allocator, data);
    }

    /// Write a `u32le` byte count followed by `data`. Paired with `BinaryReader.readLenPrefixedBytes`.
    pub fn writeLenPrefixedBytes(
        self: *BinaryWriter,
        allocator: Allocator,
        data: []const u8,
    ) Allocator.Error!void {
        const len_u32: u32 = @intCast(data.len);
        try self.writeLeInt(allocator, u32, len_u32);
        try self.bytes.appendSlice(allocator, data);
    }

    /// Encode a 16-byte `ChunkPosition` `(world_x, world_y, world_z, voxel_size)`.
    pub fn writeChunkPos(
        self: *BinaryWriter,
        allocator: Allocator,
        pos: voxel.ChunkPosition,
    ) Allocator.Error!void {
        try self.writeLeInt(allocator, i32, pos.world_x);
        try self.writeLeInt(allocator, i32, pos.world_y);
        try self.writeLeInt(allocator, i32, pos.world_z);
        try self.writeLeInt(allocator, u32, pos.voxel_size);
    }
};

/// Bounds-checked little-endian parser over an incoming packet slice.
/// Every read fails gracefully with a `ReadError` instead of panicking on truncated network bytes.
pub const BinaryReader = struct {
    data: []const u8,
    cursor: usize = 0,

    pub const ReadError = error{
        UnexpectedEof,
        InvalidEnumTag,
        PayloadTooLarge,
    };

    pub fn init(data: []const u8) BinaryReader {
        return .{ .data = data, .cursor = 0 };
    }

    pub fn remaining(self: *const BinaryReader) usize {
        return self.data.len - self.cursor;
    }

    pub fn readU8(self: *BinaryReader) ReadError!u8 {
        if (self.cursor + 1 > self.data.len) {
            return error.UnexpectedEof;
        }
        const value: u8 = self.data[self.cursor];
        self.cursor += 1;
        return value;
    }

    pub fn readLeInt(self: *BinaryReader, comptime IntType: type) ReadError!IntType {
        const size: usize = @sizeOf(IntType);
        if (self.cursor + size > self.data.len) {
            return error.UnexpectedEof;
        }
        const value: IntType = readInt(IntType, self.data[self.cursor..][0..size], .little);
        self.cursor += size;
        return value;
    }

    pub fn readF32(self: *BinaryReader) ReadError!f32 {
        return @bitCast(try self.readLeInt(u32));
    }

    pub fn readF64(self: *BinaryReader) ReadError!f64 {
        return @bitCast(try self.readLeInt(u64));
    }

    pub fn readSlice(self: *BinaryReader, len: usize) ReadError![]const u8 {
        if (len > self.remaining()) {
            return error.UnexpectedEof;
        }
        const slice: []const u8 = self.data[self.cursor .. self.cursor + len];
        self.cursor += len;
        return slice;
    }

    /// Read a `u32le`-prefixed byte slice, rejecting anything larger than `max_bytes`.
    pub fn readLenPrefixedBytes(self: *BinaryReader, max_bytes: usize) ReadError![]const u8 {
        const len_u32: u32 = try self.readLeInt(u32);
        const len: usize = @intCast(len_u32);
        if (len > max_bytes) {
            return error.PayloadTooLarge;
        }
        return self.readSlice(len);
    }

    pub fn readEnum(self: *BinaryReader, comptime EnumType: type) ReadError!EnumType {
        const raw: u8 = try self.readU8();
        return fromInt(EnumType, raw) orelse return error.InvalidEnumTag;
    }

    /// Decode and strictly validate a `ChunkPosition` from untrusted network bytes.
    /// Rejects non-power-of-two LOD scales and unaligned coordinates (e.g. `world_x = 7` at LOD 1)
    /// so a misbehaving peer can never force the server to cache duplicate misaligned chunks.
    pub fn readChunkPos(self: *BinaryReader) ReadError!voxel.ChunkPosition {
        const world_x: i32 = try self.readLeInt(i32);
        const world_y: i32 = try self.readLeInt(i32);
        const world_z: i32 = try self.readLeInt(i32);
        const raw_voxel_size: u32 = try self.readLeInt(u32);
        const valid_voxel_size: bool = raw_voxel_size >= 1 and raw_voxel_size <= 32 and
            (raw_voxel_size & (raw_voxel_size - 1)) == 0;
        if (!valid_voxel_size) {
            return error.InvalidEnumTag;
        }
        // What is worked out beside a chunk has to stay within the numbers there are.
        const farthest: i32 = world_sim.Edit.farthest;
        if (@max(@abs(world_x), @abs(world_y), @abs(world_z)) > farthest) {
            return error.InvalidEnumTag;
        }
        const voxel_size_i32: i32 = @intCast(raw_voxel_size);
        const chunk_span_mask: i32 = voxel.chunk_size * voxel_size_i32 - 1;
        const is_chunk_aligned: bool =
            (world_x & chunk_span_mask) == 0 and
            (world_y & chunk_span_mask) == 0 and
            (world_z & chunk_span_mask) == 0;
        if (!is_chunk_aligned) {
            return error.InvalidEnumTag;
        }
        return .{ .world_x = world_x, .world_y = world_y, .world_z = world_z, .voxel_size = @intCast(raw_voxel_size) };
    }
};

/// Writes `edit` as it goes over the network, to a server and between players alike.
fn writeEdit(
    writer: *BinaryWriter,
    allocator: Allocator,
    edit: world_sim.Edit,
) Allocator.Error!void {
    try writer.writeU8(allocator, @backingInt(edit.kind));
    for (edit.box.low ++ edit.box.high) |place| {
        try writer.writeLeInt(allocator, i32, place);
    }
    try writer.writeLeInt(allocator, u16, edit.block.typ);
    try writer.writeLeInt(allocator, u16, edit.block.data);
}

/// Reads what `writeEdit` wrote. Whether a player can have done it is for `ServerWorld.apply` to say.
fn readEdit(reader: *BinaryReader) BinaryReader.ReadError!world_sim.Edit {
    const kind: world_sim.Edit.Kind = try reader.readEnum(world_sim.Edit.Kind);
    var places: [6]i32 = undefined;
    for (&places) |*place| {
        place.* = try reader.readLeInt(i32);
    }
    const typ: u16 = try reader.readLeInt(u16);
    const data: u16 = try reader.readLeInt(u16);
    return .{
        .kind = kind,
        .box = .{ .low = places[0..3].*, .high = places[3..6].* },
        .block = .{ .typ = typ, .data = data },
    };
}

/// Linear state machine tracking where a peer is in the handshake lifecycle.
pub const HandshakeState = enum(u8) {
    awaiting_hello = 0,
    awaiting_auth = 1,
    awaiting_welcome = 2,
    authenticated = 3,
    disconnected = 4,
};

/// Owned plaintext packet returned by `AuthenticatedSession.openPacket`. Caller must call `deinit`.
pub const DecodedPacket = struct {
    protocol_id: ProtocolId,
    payload: []u8,

    pub fn deinit(self: DecodedPacket, allocator: Allocator) void {
        allocator.free(self.payload);
    }
};

/// Server handshake parameters unpacked by the client in `processWelcomeFrame`.
pub const WelcomeInfo = struct {
    player_id: u32,
    world_seed: u64,
    spawn_pos: [3]f64,
    server_tick: u64,
};

/// Zero-copy view into a decrypted `.chunk_data` packet payload.
pub const ChunkDataPacket = struct {
    pos: voxel.ChunkPosition,
    compressed_voxels: []const u8,
};

/// Zero-copy view into a decrypted `.chat_message` payload (`sender_id == 0` means server reply).
pub const ChatPacket = struct {
    sender_id: u32,
    message: []const u8,
};

/// Sanity guard for incoming `.player_state` coordinates so NaN or +/-infinity can never poison
/// `ServerWorld.players` or trigger float-to-int panics downstream.
fn isFinitePlayerCoord(coordinate: f64) bool {
    const is_not_nan: bool = coordinate == coordinate;
    const is_within_world_bounds: bool = coordinate >= -1.0e9 and coordinate <= 1.0e9;
    return is_not_nan and is_within_world_bounds;
}

/// Per-connection encrypted protocol state machine.
/// Held inside `RemoteServerLink` on the client (`cubyz.zig`) and on the stack of
/// `serveWebSocketPeer` on the dedicated server. Carries zero global state.
pub const AuthenticatedSession = struct {
    role: net_core.SecureChannel.Role,
    state: HandshakeState = .awaiting_hello,
    channel: net_core.SecureChannel,
    peer_player_id: u32 = 0,
    peer_name_buf: [max_player_name_bytes]u8 = @splat(0),
    peer_name_len: u8 = 0,
    peer_key_type: ?AccountKeyType = null,
    bytes_sent: u64 = 0,
    bytes_received: u64 = 0,
    packets_sent: u64 = 0,
    packets_received: u64 = 0,

    pub const ProtocolError = error{
        WrongHandshakeState,
        IncompatibleProtocolVersion,
        InvalidRole,
        InvalidUtf8Name,
        EmptyPlayerName,
        HandshakeNotComplete,
        EmptyPacket,
        UnknownProtocolId,
        CryptoError,
        InvalidPlayerPosition,
        InvalidUtf8Message,
        UnexpectedFrameKind,
    } || BinaryReader.ReadError || AccountPublicKey.DecodeError || AccountPublicKey.VerifyError || Allocator.Error;

    /// Start a new unauthenticated session with a fresh 32-byte ephemeral X25519 seed.
    /// Called by `ClientApp.beginRemoteServerConnect` (using OS/WASI CSPRNG bytes) and by
    /// `serveWebSocketPeer` for each accepted connection.
    pub fn init(role: net_core.SecureChannel.Role, ephemeral_secret_seed: [32]u8) AuthenticatedSession {
        return .{
            .role = role,
            .state = .awaiting_hello,
            .channel = net_core.SecureChannel.init(role, ephemeral_secret_seed),
        };
    }

    /// Return the authenticated peer's username (populated on the server once `handshake_auth` passes).
    pub fn peerName(self: *const AuthenticatedSession) []const u8 {
        return self.peer_name_buf[0..self.peer_name_len];
    }

    /// Step 1 (both sides): pack our cleartext `handshake_hello` containing `protocol_version`,
    /// our role (`.client` or `.server`), and our 32-byte ephemeral X25519 public key.
    /// Called by `ClientApp.pollRemoteServerLink` right after WebSocket open and by `serveWebSocketPeer`.
    pub fn buildHelloFrame(self: *AuthenticatedSession, allocator: Allocator) Allocator.Error![]u8 {
        const frame: []u8 = try allocator.alloc(u8, 1 + 4 + 1 + 32);
        frame[0] = @backingInt(ProtocolId.handshake_hello);
        writeInt(u32, frame[1..5], protocol_version, .little);
        frame[5] = @backingInt(self.role);
        @memcpy(frame[6..38], &self.channel.local_public_key);
        self.bytes_sent += frame.len;
        self.packets_sent += 1;
        return frame;
    }

    /// Step 1 receive (both sides): verify the peer's protocol version and opposite role, then finish
    /// X25519 key agreement so `self.channel` is ready for ChaCha20-Poly1305 encryption.
    pub fn processHelloFrame(self: *AuthenticatedSession, frame: []const u8) ProtocolError!void {
        if (self.state != .awaiting_hello) {
            return error.WrongHandshakeState;
        }
        var reader: BinaryReader = .init(frame);
        const protocol_id: ProtocolId = try reader.readEnum(ProtocolId);
        if (protocol_id != .handshake_hello) {
            return error.WrongHandshakeState;
        }
        const remote_version: u32 = try reader.readLeInt(u32);
        if (remote_version != protocol_version) {
            return error.IncompatibleProtocolVersion;
        }
        const remote_role: net_core.SecureChannel.Role = try reader.readEnum(net_core.SecureChannel.Role);
        const roles_match: bool = remote_role == self.role;
        if (roles_match) {
            return error.InvalidRole;
        }
        const peer_public_key_slice: []const u8 = try reader.readSlice(32);
        const peer_public_key: [32]u8 = peer_public_key_slice[0..32].*;
        self.channel.completeHandshake(peer_public_key) catch return error.CryptoError;

        self.bytes_received += frame.len;
        self.packets_received += 1;
        self.state = switch (self.role) {
            .client => .awaiting_welcome,
            .server => .awaiting_auth,
        };
    }

    /// Encrypt and authenticate `(protocol_id || payload)` using `ChaCha20Poly1305`.
    /// Small packets (`<= 511 B` -- position updates, block edits, chunk requests) stage plaintext on
    /// the stack to avoid a second heap allocation per packet.
    pub fn sealPacket(
        self: *AuthenticatedSession,
        allocator: Allocator,
        protocol_id: ProtocolId,
        payload: []const u8,
    ) ProtocolError![]u8 {
        if (!self.channel.handshake_complete) {
            return error.HandshakeNotComplete;
        }
        const plaintext_len: usize = 1 + payload.len;
        const out_frame: []u8 = try allocator.alloc(u8, plaintext_len + net_core.SecureChannel.frame_overhead);
        errdefer allocator.free(out_frame);

        var stack_plaintext_buf: [512]u8 = undefined;
        const sealed: []const u8 = if (plaintext_len <= stack_plaintext_buf.len) blk: {
            stack_plaintext_buf[0] = @backingInt(protocol_id);
            @memcpy(stack_plaintext_buf[1..plaintext_len], payload);
            break :blk self.channel.sealFrame(stack_plaintext_buf[0..plaintext_len], out_frame) catch
                return error.CryptoError;
        } else blk: {
            const heap_plaintext: []u8 = try allocator.alloc(u8, plaintext_len);
            defer allocator.free(heap_plaintext);
            heap_plaintext[0] = @backingInt(protocol_id);
            @memcpy(heap_plaintext[1..], payload);
            break :blk self.channel.sealFrame(heap_plaintext, out_frame) catch return error.CryptoError;
        };
        self.bytes_sent += sealed.len;
        self.packets_sent += 1;
        return out_frame;
    }

    /// Authenticate and decrypt an incoming `ChaCha20Poly1305` frame into an owned `DecodedPacket`.
    /// Enforces both minimum tag overhead and `max_packet_payload_bytes` before allocating.
    /// Called on every post-hello frame by both `ClientApp.pollRemoteServerLink` and
    /// `handleServerGameplayFrame`.
    pub fn openPacket(
        self: *AuthenticatedSession,
        allocator: Allocator,
        frame: []const u8,
    ) ProtocolError!DecodedPacket {
        if (!self.channel.handshake_complete) {
            return error.HandshakeNotComplete;
        }
        const min_frame_bytes: usize = net_core.SecureChannel.frame_overhead + 1;
        if (frame.len < min_frame_bytes) {
            return error.EmptyPacket;
        }
        const max_frame_bytes: usize = max_packet_payload_bytes + net_core.SecureChannel.frame_overhead + 1;
        if (frame.len > max_frame_bytes) {
            return error.PayloadTooLarge;
        }
        const max_plain_len: usize = frame.len - net_core.SecureChannel.frame_overhead;
        const plain_buf: []u8 = try allocator.alloc(u8, max_plain_len);
        defer allocator.free(plain_buf);

        const opened_bytes: []const u8 = self.channel.openFrame(frame, plain_buf) catch return error.CryptoError;
        if (opened_bytes.len == 0) {
            return error.EmptyPacket;
        }
        const protocol_id: ProtocolId = fromInt(ProtocolId, opened_bytes[0]) orelse return error.UnknownProtocolId;
        const payload_copy: []u8 = try allocator.dupe(u8, opened_bytes[1..]);

        self.bytes_received += frame.len;
        self.packets_received += 1;
        return .{ .protocol_id = protocol_id, .payload = payload_copy };
    }

    /// Step 2 (client): sign the channel's `transcriptHash()` with the chosen account key (usually
    /// post-quantum `.mldsa44`) and seal the resulting `handshake_auth` frame.
    /// Called by `ClientApp.pollRemoteServerLink` (`cubyz.zig`) right after `processHelloFrame`.
    pub fn buildClientAuthFrame(
        self: *AuthenticatedSession,
        allocator: Allocator,
        player_name: []const u8,
        key_ring: *const AccountKeyRing,
        key_type: AccountKeyType,
        signing_noise: ?[32]u8,
    ) ProtocolError![]u8 {
        if (self.role != .client or self.state != .awaiting_welcome) {
            return error.WrongHandshakeState;
        }
        const transcript_hash: [32]u8 = self.channel.transcriptHash() orelse return error.HandshakeNotComplete;

        var public_key_buf: [MLDSA44.PublicKey.encoded_length]u8 = undefined;
        const public_key_bytes: []u8 = key_ring.publicKey(key_type).encodeBytes(&public_key_buf) catch
            return error.CryptoError;

        var signature_buf: [MLDSA44.Signature.encoded_length]u8 = undefined;
        const signature_bytes: []u8 = key_ring.signMessage(
            key_type,
            &transcript_hash,
            signing_noise,
            &signature_buf,
        ) catch return error.CryptoError;

        var writer: BinaryWriter = .{};
        defer writer.deinit(allocator);
        try writer.writeLenPrefixedBytes(allocator, player_name);
        try writer.writeU8(allocator, @backingInt(key_type));
        try writer.writeLenPrefixedBytes(allocator, public_key_bytes);
        try writer.writeLenPrefixedBytes(allocator, signature_bytes);

        return self.sealPacket(allocator, .handshake_auth, writer.bytes.items);
    }

    /// Step 2 (server): decrypt `handshake_auth`, validate UTF-8 username and signature against
    /// `transcriptHash()`, admit the player into `world`, and return the encrypted `handshake_welcome`.
    /// Called by `serveWebSocketPeer` before entering the live gameplay loop.
    pub fn processClientAuthAndBuildWelcome(
        self: *AuthenticatedSession,
        allocator: Allocator,
        auth_frame: []const u8,
        world: *world_sim.ServerWorld,
    ) ProtocolError![]u8 {
        if (self.role != .server or self.state != .awaiting_auth) {
            return error.WrongHandshakeState;
        }
        const packet: DecodedPacket = try self.openPacket(allocator, auth_frame);
        defer packet.deinit(allocator);
        if (packet.protocol_id != .handshake_auth) {
            return error.WrongHandshakeState;
        }

        var reader: BinaryReader = .init(packet.payload);
        const name_slice: []const u8 = try reader.readLenPrefixedBytes(max_player_name_bytes);
        if (name_slice.len == 0) {
            return error.EmptyPlayerName;
        }
        if (!std.unicode.utf8ValidateSlice(name_slice)) {
            return error.InvalidUtf8Name;
        }
        const key_type: AccountKeyType = try reader.readEnum(AccountKeyType);
        const public_key_bytes: []const u8 = try reader.readLenPrefixedBytes(MLDSA44.PublicKey.encoded_length);
        const signature_bytes: []const u8 = try reader.readLenPrefixedBytes(MLDSA44.Signature.encoded_length);

        const decoded_public_key: AccountPublicKey = try .decodeBytes(key_type, public_key_bytes);
        const transcript_hash: [32]u8 = self.channel.transcriptHash() orelse return error.HandshakeNotComplete;
        try decoded_public_key.verifySignature(&transcript_hash, signature_bytes);

        const player: *world_sim.PlayerRecord = try world.addPlayer(name_slice);
        @memcpy(self.peer_name_buf[0..name_slice.len], name_slice);
        self.peer_name_len = @intCast(name_slice.len);
        self.peer_player_id = player.id;
        self.peer_key_type = key_type;
        self.state = .authenticated;

        var payload_buf: [4 + 8 + 24 + 8]u8 = undefined;
        writeInt(u32, payload_buf[0..4], player.id, .little);
        writeInt(u64, payload_buf[4..12], world.world_seed, .little);
        writeInt(u64, payload_buf[12..20], @bitCast(player.position[0]), .little);
        writeInt(u64, payload_buf[20..28], @bitCast(player.position[1]), .little);
        writeInt(u64, payload_buf[28..36], @bitCast(player.position[2]), .little);
        writeInt(u64, payload_buf[36..44], world.tick_count, .little);
        return self.sealPacket(allocator, .handshake_welcome, &payload_buf);
    }

    /// Step 3 (client): unpack the server's encrypted `handshake_welcome` and flip state to
    /// `.authenticated`. Called by `ClientApp.pollRemoteServerLink` (`cubyz.zig`) to boot the local
    /// mirror world with the server's seed.
    pub fn processWelcomeFrame(
        self: *AuthenticatedSession,
        allocator: Allocator,
        welcome_frame: []const u8,
    ) ProtocolError!WelcomeInfo {
        if (self.role != .client or self.state != .awaiting_welcome) {
            return error.WrongHandshakeState;
        }
        const packet: DecodedPacket = try self.openPacket(allocator, welcome_frame);
        defer packet.deinit(allocator);
        if (packet.protocol_id != .handshake_welcome) {
            return error.WrongHandshakeState;
        }
        var reader: BinaryReader = .init(packet.payload);
        const welcome_info: WelcomeInfo = .{
            .player_id = try reader.readLeInt(u32),
            .world_seed = try reader.readLeInt(u64),
            .spawn_pos = .{
                try reader.readF64(),
                try reader.readF64(),
                try reader.readF64(),
            },
            .server_tick = try reader.readLeInt(u64),
        };
        self.peer_player_id = welcome_info.player_id;
        self.state = .authenticated;
        return welcome_info;
    }

    /// Build an encrypted `.chunk_request` asking the server to stream one 32x32x32 chunk.
    /// Called by `ClientApp.pollRemoteServerLink` (`cubyz.zig`) after receiving welcome.
    pub fn buildChunkRequestFrame(
        self: *AuthenticatedSession,
        allocator: Allocator,
        chunk_pos: voxel.ChunkPosition,
    ) ProtocolError![]u8 {
        var payload_buf: [16]u8 = undefined;
        writeInt(i32, payload_buf[0..4], chunk_pos.world_x, .little);
        writeInt(i32, payload_buf[4..8], chunk_pos.world_y, .little);
        writeInt(i32, payload_buf[8..12], chunk_pos.world_z, .little);
        writeInt(u32, payload_buf[12..16], chunk_pos.voxel_size, .little);
        return self.sealPacket(allocator, .chunk_request, &payload_buf);
    }

    /// Build an encrypted `.block_update` frame for one edit of the blocks.
    /// Sent client -> server by `ClientApp.sendEdit` on break/place, and echoed back server -> client by
    /// `handleServerGameplayFrame` once it is done there.
    pub fn buildBlockUpdateFrame(
        self: *AuthenticatedSession,
        allocator: Allocator,
        edit: world_sim.Edit,
    ) ProtocolError![]u8 {
        var writer: BinaryWriter = .{};
        defer writer.deinit(allocator);
        try writeEdit(&writer, allocator, edit);
        return self.sealPacket(allocator, .block_update, writer.bytes.items);
    }

    /// Build an encrypted `.chat_message` frame (also carries `/` slash commands to the server).
    pub fn buildChatFrame(
        self: *AuthenticatedSession,
        allocator: Allocator,
        sender_id: u32,
        message: []const u8,
    ) ProtocolError![]u8 {
        var writer: BinaryWriter = .{};
        defer writer.deinit(allocator);
        try writer.writeLeInt(allocator, u32, sender_id);
        try writer.writeLenPrefixedBytes(allocator, message);
        return self.sealPacket(allocator, .chat_message, writer.bytes.items);
    }

    /// Build an encrypted `.player_state` packet carrying the player's `f64` world position.
    /// Sent at 10 Hz by `ClientApp.pollRemoteServerLink` (`cubyz.zig`) while connected.
    pub fn buildPlayerStateFrame(
        self: *AuthenticatedSession,
        allocator: Allocator,
        world_pos: [3]f64,
    ) ProtocolError![]u8 {
        var payload_buf: [24]u8 = undefined;
        writeInt(u64, payload_buf[0..8], @bitCast(world_pos[0]), .little);
        writeInt(u64, payload_buf[8..16], @bitCast(world_pos[1]), .little);
        writeInt(u64, payload_buf[16..24], @bitCast(world_pos[2]), .little);
        return self.sealPacket(allocator, .player_state, &payload_buf);
    }

    /// Build a clean encrypted `.disconnect` notice sent by `RemoteServerLink.disconnect` (`cubyz.zig`)
    /// so the server releases the player right away instead of waiting for TCP timeout.
    pub fn buildDisconnectFrame(
        self: *AuthenticatedSession,
        allocator: Allocator,
    ) ProtocolError![]u8 {
        return self.sealPacket(allocator, .disconnect, &.{});
    }

    /// Decode a `.chunk_data` payload received by `ClientApp.pollRemoteServerLink` (`cubyz.zig`).
    pub fn decodeChunkDataPayload(payload: []const u8) BinaryReader.ReadError!ChunkDataPacket {
        var reader: BinaryReader = .init(payload);
        const chunk_pos: voxel.ChunkPosition = try reader.readChunkPos();
        const compressed_voxels: []const u8 = try reader.readLenPrefixedBytes(max_packet_payload_bytes);
        return .{ .pos = chunk_pos, .compressed_voxels = compressed_voxels };
    }

    /// Decode a `.block_update` payload (used on both client and server sides).
    pub fn decodeBlockUpdatePayload(payload: []const u8) BinaryReader.ReadError!world_sim.Edit {
        var reader: BinaryReader = .init(payload);
        return readEdit(&reader);
    }

    /// Decode a `.chat_message` payload (capped at 4 KiB per message).
    pub fn decodeChatPayload(payload: []const u8) BinaryReader.ReadError!ChatPacket {
        var reader: BinaryReader = .init(payload);
        const sender_id: u32 = try reader.readLeInt(u32);
        const message: []const u8 = try reader.readLenPrefixedBytes(4096);
        return .{ .sender_id = sender_id, .message = message };
    }
};

/// Authoritative server-side packet router called by `serveWebSocketPeer` (live server) and
/// `runHeadlessSmoke` (`cubyz.zig`) for every encrypted client frame after authentication.
/// Validates untrusted fields (chunk alignment, edits, finite player coords, valid UTF-8)
/// before touching `world`, then appends zero or more encrypted reply frames into `out_replies`
/// (caller owns and frees every slice).
pub fn handleServerGameplayFrame(
    allocator: Allocator,
    session: *AuthenticatedSession,
    world: *world_sim.ServerWorld,
    vfs: *const world_sim.VirtualFs,
    incoming_frame: []const u8,
    out_replies: *ArrayList([]u8),
) !void {
    if (session.state != .authenticated) {
        return error.WrongHandshakeState;
    }
    const packet: DecodedPacket = try session.openPacket(allocator, incoming_frame);
    defer packet.deinit(allocator);

    switch (packet.protocol_id) {
        .chunk_request => {
            var reader: BinaryReader = .init(packet.payload);
            const chunk_pos: voxel.ChunkPosition = try reader.readChunkPos();
            const chunk_ptr: *voxel.Chunk = try world.getOrGenerateChunk(vfs, chunk_pos);
            const compressed_voxels: []u8 = try chunk_ptr.voxels.serializeCompressed(allocator);
            defer allocator.free(compressed_voxels);

            var writer: BinaryWriter = .{};
            defer writer.deinit(allocator);
            try writer.writeChunkPos(allocator, chunk_pos);
            try writer.writeLenPrefixedBytes(allocator, compressed_voxels);
            const reply_frame: []u8 = try session.sealPacket(allocator, .chunk_data, writer.bytes.items);
            try out_replies.append(allocator, reply_frame);
        },
        .block_update => {
            const edit: world_sim.Edit = try AuthenticatedSession.decodeBlockUpdatePayload(packet.payload);
            _ = try world.apply(vfs, edit);
            // The same edit back says that it is done. Where it was done already, it changes nothing more.
            const reply_frame: []u8 = try session.buildBlockUpdateFrame(allocator, edit);
            try out_replies.append(allocator, reply_frame);
        },
        .player_state => {
            var reader: BinaryReader = .init(packet.payload);
            const player_x: f64 = try reader.readF64();
            const player_y: f64 = try reader.readF64();
            const player_z: f64 = try reader.readF64();
            const coords_valid: bool =
                isFinitePlayerCoord(player_x) and isFinitePlayerCoord(player_y) and isFinitePlayerCoord(player_z);
            if (!coords_valid) {
                return error.InvalidPlayerPosition;
            }
            for (world.players.items) |*player| {
                if (player.id == session.peer_player_id) {
                    player.position = .{ player_x, player_y, player_z };
                    break;
                }
            }
        },
        .chat_message => {
            const chat: ChatPacket = try AuthenticatedSession.decodeChatPayload(packet.payload);
            if (!std.unicode.utf8ValidateSlice(chat.message)) {
                return error.InvalidUtf8Message;
            }
            const is_slash_command: bool = chat.message.len > 0 and chat.message[0] == '/';
            if (is_slash_command) {
                var maybe_player_index: ?usize = null;
                for (world.players.items, 0..) |player, player_index| {
                    if (player.id == session.peer_player_id) {
                        maybe_player_index = player_index;
                        break;
                    }
                }
                const target_player_index: usize = maybe_player_index orelse world.players.items.len;
                var reply_buf: [256]u8 = undefined;
                const reply_text: []const u8 = world.executeCommand(target_player_index, chat.message, &reply_buf);
                const reply_frame: []u8 = try session.buildChatFrame(allocator, 0, reply_text);
                try out_replies.append(allocator, reply_frame);
            } else {
                const echo_frame: []u8 = try session.buildChatFrame(allocator, session.peer_player_id, chat.message);
                try out_replies.append(allocator, echo_frame);
            }
        },
        .keepalive => {
            const reply_frame: []u8 = try session.sealPacket(allocator, .keepalive, packet.payload);
            try out_replies.append(allocator, reply_frame);
        },
        .disconnect => {
            session.state = .disconnected;
        },
        .handshake_hello, .handshake_auth, .handshake_welcome, .chunk_data, .item_drop_sync => {
            return error.WrongHandshakeState;
        },
    }
}

/// Traffic and player summary returned by `serveWebSocketPeer` once a peer disconnects.
pub const PeerSessionSummary = struct {
    player_id: u32 = 0,
    packets_received: u64 = 0,
    packets_sent: u64 = 0,
    bytes_received: u64 = 0,
    bytes_sent: u64 = 0,
};

/// Run the full lifecycle of one accepted binary WebSocket client (browser WebGPU or native):
/// X25519 hello -> encrypted Ed25519/ECDSA/MLDSA44 auth -> welcome -> live gameplay loop.
/// Called by `runWebSocketServer` in `cubyz.zig` (`cubyz-server --listen`) for each incoming peer.
/// Always removes the player from `world` via `defer` when the connection drops or errors out.
pub fn serveWebSocketPeer(
    allocator: Allocator,
    io: Io,
    peer: *net_core.WebSocketPeer,
    world: *world_sim.ServerWorld,
    vfs: *const world_sim.VirtualFs,
    server_ephemeral_seed: [32]u8,
) !PeerSessionSummary {
    var session: AuthenticatedSession = .init(.server, server_ephemeral_seed);
    const recv_buf: []u8 = try allocator.alloc(u8, max_packet_payload_bytes + 4096);
    defer allocator.free(recv_buf);

    // 1. Trade cleartext X25519 hellos to establish the encrypted channel.
    const hello_message: net_core.WebSocketPeer.ReceivedMessage = try peer.readMessage(io, recv_buf);
    if (hello_message.kind == .closed) {
        return .{};
    }
    if (hello_message.kind != .binary) {
        return error.UnexpectedFrameKind;
    }
    try session.processHelloFrame(hello_message.payload);
    const server_hello_frame: []u8 = try session.buildHelloFrame(allocator);
    defer allocator.free(server_hello_frame);
    try peer.writeBinary(io, server_hello_frame);

    // 2. Verify the client's encrypted transcript signature and welcome them into the world.
    const auth_message: net_core.WebSocketPeer.ReceivedMessage = try peer.readMessage(io, recv_buf);
    if (auth_message.kind == .closed) {
        return .{};
    }
    if (auth_message.kind != .binary) {
        return error.UnexpectedFrameKind;
    }
    const welcome_frame: []u8 = try session.processClientAuthAndBuildWelcome(allocator, auth_message.payload, world);
    defer allocator.free(welcome_frame);
    defer world.removePlayer(session.peer_player_id);
    try peer.writeBinary(io, welcome_frame);

    // 3. Pump encrypted gameplay frames until the client disconnects or sends a malformed frame.
    var replies: ArrayList([]u8) = .empty;
    defer replies.deinit(allocator);

    while (session.state == .authenticated) {
        const incoming_message: net_core.WebSocketPeer.ReceivedMessage = peer.readMessage(io, recv_buf) catch break;
        if (incoming_message.kind == .closed) {
            break;
        }
        const should_skip_frame: bool = incoming_message.kind != .binary or incoming_message.payload.len == 0;
        if (should_skip_frame) {
            continue;
        }
        defer {
            for (replies.items) |reply_frame| {
                allocator.free(reply_frame);
            }
            replies.clearRetainingCapacity();
        }
        try handleServerGameplayFrame(allocator, &session, world, vfs, incoming_message.payload, &replies);
        for (replies.items) |reply_frame| {
            try peer.writeBinary(io, reply_frame);
        }
    }

    return .{
        .player_id = session.peer_player_id,
        .packets_received = session.packets_received,
        .packets_sent = session.packets_sent,
        .bytes_received = session.bytes_received,
        .bytes_sent = session.bytes_sent,
    };
}

// ============================================================================
// Tests
// ============================================================================

test "AccountKeyRing derives deterministic keys and verifies Ed25519, ECDSA-P256, and MLDSA44" {
    const allocator: Allocator = testing_allocator;
    const phrase: []const u8 = "apple bridge cedar dragon ember forest glacier harbor";

    var ring_a: AccountKeyRing = try .initFromAccountPhrase(allocator, phrase);
    defer ring_a.deinit();
    var ring_b: AccountKeyRing = try .initFromAccountPhrase(allocator, phrase);
    defer ring_b.deinit();

    const msg: []const u8 = "cubyz-transcript-binding-check";
    const bad_msg: []const u8 = "cubyz-transcript-binding-tampered";

    const key_types = [_]AccountKeyType{ .ed25519, .ecdsa_p256_sha256, .mldsa44 };
    for (key_types) |kt| {
        var pk_a_buf: [MLDSA44.PublicKey.encoded_length]u8 = undefined;
        var pk_b_buf: [MLDSA44.PublicKey.encoded_length]u8 = undefined;
        const pk_a_bytes: []u8 = try ring_a.publicKey(kt).encodeBytes(&pk_a_buf);
        const pk_b_bytes: []u8 = try ring_b.publicKey(kt).encodeBytes(&pk_b_buf);
        try expectEqualSlices(u8, pk_a_bytes, pk_b_bytes);

        const decoded_pk: AccountPublicKey = try .decodeBytes(kt, pk_a_bytes);
        var sig_buf: [MLDSA44.Signature.encoded_length]u8 = undefined;
        const sig_bytes: []u8 = try ring_a.signMessage(kt, msg, null, &sig_buf);

        try decoded_pk.verifySignature(msg, sig_bytes);
        try expectError(error.SignatureMismatch, decoded_pk.verifySignature(bad_msg, sig_bytes));
    }
}

test "encrypted MLDSA44 handshake, chunk streaming, block edit, and slash command over LocalChannelPair" {
    const allocator: Allocator = testing_allocator;

    var blocks: voxel.BlockRegistry = try .initDefault(allocator);
    defer blocks.deinit();
    var item_reg: items.ItemRegistry = try .initDefault(allocator, &blocks);
    defer item_reg.deinit();

    var vfs: world_sim.VirtualFs = .initMemory(allocator);
    defer vfs.deinit();
    var world: world_sim.ServerWorld = .init(allocator, 0xC0B12_5EED, &blocks, &item_reg);
    defer world.deinit();

    var local_pair: net_core.LocalChannelPair = try .init(allocator, 64);
    defer local_pair.deinit();

    var client_keys: AccountKeyRing = try .initFromAccountPhrase(allocator, "test account seed phrase");
    defer client_keys.deinit();

    var client_session: AuthenticatedSession = .init(.client, @splat(0x2A));
    var server_session: AuthenticatedSession = .init(.server, @splat(0x7C));

    // 1. Exchange cleartext X25519 hellos over LocalChannelPair.
    const c_hello: []u8 = try client_session.buildHelloFrame(allocator);
    defer allocator.free(c_hello);
    try local_pair.sendClientToServer(c_hello);

    const s_hello: []u8 = try server_session.buildHelloFrame(allocator);
    defer allocator.free(s_hello);
    try local_pair.sendServerToClient(s_hello);

    const s_got_hello: []u8 = local_pair.popServerFromClientOwned() orelse return error.MissingHello;
    defer allocator.free(s_got_hello);
    try server_session.processHelloFrame(s_got_hello);

    const c_got_hello: []u8 = local_pair.popClientFromServerOwned() orelse return error.MissingHello;
    defer allocator.free(c_got_hello);
    try client_session.processHelloFrame(c_got_hello);

    // 2. Client authenticates with post-quantum MLDSA44 signature bound to SecureChannel transcript.
    const c_auth: []u8 = try client_session.buildClientAuthFrame(allocator, "Simon", &client_keys, .mldsa44, null);
    defer allocator.free(c_auth);
    try local_pair.sendClientToServer(c_auth);

    const s_got_auth: []u8 = local_pair.popServerFromClientOwned() orelse return error.MissingAuth;
    defer allocator.free(s_got_auth);
    const s_welcome: []u8 = try server_session.processClientAuthAndBuildWelcome(allocator, s_got_auth, &world);
    defer allocator.free(s_welcome);
    try local_pair.sendServerToClient(s_welcome);

    const c_got_welcome: []u8 = local_pair.popClientFromServerOwned() orelse return error.MissingWelcome;
    defer allocator.free(c_got_welcome);
    const welcome: WelcomeInfo = try client_session.processWelcomeFrame(allocator, c_got_welcome);
    try expectEqual(@as(u32, 1), welcome.player_id);
    try expectEqual(@as(u64, 0xC0B12_5EED), welcome.world_seed);
    try expectEqualStrings("Simon", server_session.peerName());
    try expectEqual(AccountKeyType.mldsa44, server_session.peer_key_type.?);

    // 3. Client requests chunk (0, 0, 0) at LOD 1, server generates and streams compressed palette voxels.
    const req_pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    const req_frame: []u8 = try client_session.buildChunkRequestFrame(allocator, req_pos);
    defer allocator.free(req_frame);
    try local_pair.sendClientToServer(req_frame);

    const s_req: []u8 = local_pair.popServerFromClientOwned() orelse return error.MissingRequest;
    defer allocator.free(s_req);
    var replies: ArrayList([]u8) = .empty;
    defer {
        for (replies.items) |r| {
            allocator.free(r);
        }
        replies.deinit(allocator);
    }
    try handleServerGameplayFrame(allocator, &server_session, &world, &vfs, s_req, &replies);
    try expectEqual(@as(usize, 1), replies.items.len);
    try local_pair.sendServerToClient(replies.items[0]);

    const c_chunk_frame: []u8 = local_pair.popClientFromServerOwned() orelse return error.MissingChunk;
    defer allocator.free(c_chunk_frame);
    const decoded_chunk_pkt: DecodedPacket = try client_session.openPacket(allocator, c_chunk_frame);
    defer decoded_chunk_pkt.deinit(allocator);
    try expectEqual(ProtocolId.chunk_data, decoded_chunk_pkt.protocol_id);

    const chunk_data: ChunkDataPacket = try AuthenticatedSession.decodeChunkDataPayload(decoded_chunk_pkt.payload);
    try expect(chunk_data.pos.eqlPos(req_pos));
    var client_grid: voxel.PaletteVoxelGrid = try .deserializeCompressed(
        allocator,
        chunk_data.compressed_voxels,
    );
    defer client_grid.deinit(allocator);
    const server_chunk: *voxel.Chunk = try world.getOrGenerateChunk(&vfs, req_pos);
    try expectEqual(server_chunk.getBlock(7, 11, 5), client_grid.getBlock(voxel.LocalBlockPos.init(7, 11, 5)));

    // 4. The client digs a hole, puts planks into it, and runs `/stats` over the same encrypted session. What it asks
    // for comes back as it was sent, and is done on the server.
    const planks: voxel.Block = .fromType(blocks.built_ins.oak_planks);
    const hole: voxel.BlockBox = .{ .low = .{ 4, 5, 18 }, .high = .{ 6, 7, 20 } };
    const at_corner: voxel.Block = world.getLoadedBlock(6, 7, 20).?;
    const edits = [_]world_sim.Edit{
        .{ .kind = .take, .box = hole, .block = at_corner },
        .{ .kind = .put, .box = hole, .block = planks },
    };
    for (edits) |edit| {
        const edit_frame: []u8 = try client_session.buildBlockUpdateFrame(allocator, edit);
        defer allocator.free(edit_frame);
        const edit_reply_idx: usize = replies.items.len;
        try handleServerGameplayFrame(allocator, &server_session, &world, &vfs, edit_frame, &replies);
        const confirmation: DecodedPacket = try client_session.openPacket(allocator, replies.items[edit_reply_idx]);
        defer confirmation.deinit(allocator);
        try expectEqual(ProtocolId.block_update, confirmation.protocol_id);
        try expectEqual(edit, try AuthenticatedSession.decodeBlockUpdatePayload(confirmation.payload));
    }
    try expectEqual(planks, world.getLoadedBlock(6, 7, 20).?);
    // An edit that nobody can have made ends the session, not the server.
    var forged: world_sim.Edit = edits[1];
    forged.block.typ = 60_000;
    const forged_frame: []u8 = try client_session.buildBlockUpdateFrame(allocator, forged);
    defer allocator.free(forged_frame);
    const reply_count: usize = replies.items.len;
    try expectError(
        error.InvalidEdit,
        handleServerGameplayFrame(allocator, &server_session, &world, &vfs, forged_frame, &replies),
    );
    try expectEqual(reply_count, replies.items.len);

    const cmd_frame: []u8 = try client_session.buildChatFrame(allocator, welcome.player_id, "/stats");
    defer allocator.free(cmd_frame);
    const before_cmd_replies: usize = replies.items.len;
    try handleServerGameplayFrame(allocator, &server_session, &world, &vfs, cmd_frame, &replies);
    const cmd_reply_pkt: DecodedPacket = try client_session.openPacket(allocator, replies.items[before_cmd_replies]);
    defer cmd_reply_pkt.deinit(allocator);
    const cmd_chat: ChatPacket = try AuthenticatedSession.decodeChatPayload(cmd_reply_pkt.payload);
    try expect(indexOf(u8, cmd_chat.message, "Chunks loaded: 1") != null);
}

test "tampered auth signature is rejected before player joins world" {
    const allocator: Allocator = testing_allocator;

    var blocks: voxel.BlockRegistry = try .initDefault(allocator);
    defer blocks.deinit();
    var item_reg: items.ItemRegistry = try .initDefault(allocator, &blocks);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = .init(allocator, 99, &blocks, &item_reg);
    defer world.deinit();

    var keys: AccountKeyRing = try .initFromAccountPhrase(allocator, "honest user");
    defer keys.deinit();

    var client_s: AuthenticatedSession = .init(.client, @splat(0x11));
    var server_s: AuthenticatedSession = .init(.server, @splat(0x22));

    const ch: []u8 = try client_s.buildHelloFrame(allocator);
    defer allocator.free(ch);
    const sh: []u8 = try server_s.buildHelloFrame(allocator);
    defer allocator.free(sh);
    try server_s.processHelloFrame(ch);
    try client_s.processHelloFrame(sh);

    // Forge an auth payload where the signature was created over wrong bytes (not transcriptHash).
    var pk_buf: [Ed25519.PublicKey.encoded_length]u8 = undefined;
    const pk_bytes: []u8 = try keys.publicKey(.ed25519).encodeBytes(&pk_buf);
    var sig_buf: [Ed25519.Signature.encoded_length]u8 = undefined;
    const bad_sig: []u8 = try keys.signMessage(.ed25519, "wrong-transcript-bytes", null, &sig_buf);

    var writer: BinaryWriter = .{};
    defer writer.deinit(allocator);
    try writer.writeLenPrefixedBytes(allocator, "Mallory");
    try writer.writeU8(allocator, @backingInt(AccountKeyType.ed25519));
    try writer.writeLenPrefixedBytes(allocator, pk_bytes);
    try writer.writeLenPrefixedBytes(allocator, bad_sig);

    const forged_frame: []u8 = try client_s.sealPacket(allocator, .handshake_auth, writer.bytes.items);
    defer allocator.free(forged_frame);

    try expectError(
        error.SignatureMismatch,
        server_s.processClientAuthAndBuildWelcome(allocator, forged_frame, &world),
    );
    try expectEqual(@as(usize, 0), world.players.items.len);
}

test "WebSocketServer + native_websocket cross-play: X25519 + MLDSA44 handshake, chunk stream, block edit, and /stats" {
    if (comptime cubyz_opts.enable_client) {
        return;
    }
    const allocator: Allocator = testing_allocator;

    var threaded: Io.Threaded = .init(allocator, .{});
    defer threaded.deinit();
    const io: Io = threaded.io();

    var blocks: voxel.BlockRegistry = try .initDefault(allocator);
    defer blocks.deinit();
    var item_reg: items.ItemRegistry = try .initDefault(allocator, &blocks);
    defer item_reg.deinit();
    var vfs: world_sim.VirtualFs = .initMemory(allocator);
    defer vfs.deinit();
    var world: world_sim.ServerWorld = .init(allocator, 887766, &blocks, &item_reg);
    defer world.deinit();

    var ws_server: net_core.WebSocketServer = try .listenLoopbackIpv4(io, 0);
    defer ws_server.deinit(io);
    const port: u16 = ws_server.localPort();

    const ServerThreadCtx = struct {
        alloc: Allocator,
        io_handle: Io,
        server: *net_core.WebSocketServer,
        world_ptr: *world_sim.ServerWorld,
        vfs_ptr: *const world_sim.VirtualFs,
        summary: PeerSessionSummary = .{},
        had_error: bool = false,

        fn run(ctx: *@This()) void {
            var peer: net_core.WebSocketPeer = ctx.server.accept(ctx.io_handle) catch {
                ctx.had_error = true;
                return;
            };
            defer peer.close(ctx.io_handle);
            const server_seed: [32]u8 = @splat(0x4C);
            ctx.summary = serveWebSocketPeer(
                ctx.alloc,
                ctx.io_handle,
                &peer,
                ctx.world_ptr,
                ctx.vfs_ptr,
                server_seed,
            ) catch {
                ctx.had_error = true;
                return;
            };
        }
    };

    var srv_ctx: ServerThreadCtx = .{
        .alloc = allocator,
        .io_handle = io,
        .server = &ws_server,
        .world_ptr = &world,
        .vfs_ptr = &vfs,
    };
    const srv_thread: Thread = try .spawn(.{}, ServerThreadCtx.run, .{&srv_ctx});
    var srv_joined: bool = false;
    defer if (!srv_joined) {
        srv_thread.join();
    };

    var url_buf: [64]u8 = undefined;
    const url: []const u8 = try bufPrint(&url_buf, "ws://127.0.0.1:{d}/", .{port});
    const ws_handle: net_core.native_websocket.Handle = net_core.native_websocket.open(url);
    defer net_core.native_websocket.close(ws_handle);

    // Wait for TCP + RFC 6455 HTTP 101 upgrade to complete.
    var wait_spins: usize = 0;
    while (net_core.native_websocket.state(ws_handle) == .connecting and wait_spins < 400) : (wait_spins += 1) {
        try io.sleep(.fromMilliseconds(5), .awake);
    }
    try expectEqual(net_core.native_websocket.State.open, net_core.native_websocket.state(ws_handle));

    const pollReply = struct {
        fn waitMsg(
            io_h: Io,
            h: net_core.native_websocket.Handle,
            buf: []u8,
        ) ![]const u8 {
            var tries: usize = 0;
            while (tries < 400) : (tries += 1) {
                if (net_core.native_websocket.poll(h, buf)) |msg| {
                    return msg;
                }
                try io_h.sleep(.fromMilliseconds(5), .awake);
            }
            return error.TimedOut;
        }
    }.waitMsg;

    var client_session: AuthenticatedSession = .init(.client, @splat(0x7A));
    var key_ring: AccountKeyRing = try .initFromAccountPhrase(allocator, "crossplay browser player");
    defer key_ring.deinit();

    const recv_buf: []u8 = try allocator.alloc(u8, 65536);
    defer allocator.free(recv_buf);

    // 1. Exchange handshake_hello over real binary WebSocket frames.
    const client_hello: []u8 = try client_session.buildHelloFrame(allocator);
    defer allocator.free(client_hello);
    net_core.native_websocket.sendBinary(ws_handle, client_hello);

    const server_hello_msg: []const u8 = try pollReply(io, ws_handle, recv_buf);
    try client_session.processHelloFrame(server_hello_msg);

    // 2. Send encrypted MLDSA44 transcript-signed auth and receive encrypted welcome.
    const auth_frame: []u8 = try client_session.buildClientAuthFrame(
        allocator,
        "WebPlayer",
        &key_ring,
        .mldsa44,
        null,
    );
    defer allocator.free(auth_frame);
    net_core.native_websocket.sendBinary(ws_handle, auth_frame);

    const welcome_msg: []const u8 = try pollReply(io, ws_handle, recv_buf);
    const welcome: WelcomeInfo = try client_session.processWelcomeFrame(allocator, welcome_msg);
    try expectEqual(@as(u64, 887766), welcome.world_seed);

    // 3. Stream a real DEFLATE chunk, place a block, and run `/stats`.
    const req_pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    const req_frame: []u8 = try client_session.buildChunkRequestFrame(allocator, req_pos);
    defer allocator.free(req_frame);
    net_core.native_websocket.sendBinary(ws_handle, req_frame);

    const chunk_msg: []const u8 = try pollReply(io, ws_handle, recv_buf);
    const chunk_pkt: DecodedPacket = try client_session.openPacket(allocator, chunk_msg);
    defer chunk_pkt.deinit(allocator);
    try expectEqual(ProtocolId.chunk_data, chunk_pkt.protocol_id);
    const cdata: ChunkDataPacket = try AuthenticatedSession.decodeChunkDataPayload(chunk_pkt.payload);
    try expect(cdata.pos.eqlPos(req_pos));

    const edit_frame: []u8 = try client_session.buildBlockUpdateFrame(allocator, .{
        .kind = .put,
        .box = .{ .low = .{ 2, 3, 24 }, .high = .{ 2, 3, 24 } },
        .block = .fromType(blocks.built_ins.torch),
    });
    defer allocator.free(edit_frame);
    net_core.native_websocket.sendBinary(ws_handle, edit_frame);

    const edit_msg: []const u8 = try pollReply(io, ws_handle, recv_buf);
    const edit_pkt: DecodedPacket = try client_session.openPacket(allocator, edit_msg);
    defer edit_pkt.deinit(allocator);
    try expectEqual(ProtocolId.block_update, edit_pkt.protocol_id);

    const stats_frame: []u8 = try client_session.buildChatFrame(allocator, welcome.player_id, "/stats");
    defer allocator.free(stats_frame);
    net_core.native_websocket.sendBinary(ws_handle, stats_frame);

    const stats_msg: []const u8 = try pollReply(io, ws_handle, recv_buf);
    const stats_pkt: DecodedPacket = try client_session.openPacket(allocator, stats_msg);
    defer stats_pkt.deinit(allocator);
    const chat_reply: ChatPacket = try AuthenticatedSession.decodeChatPayload(stats_pkt.payload);
    try expect(indexOf(u8, chat_reply.message, "Chunks loaded: 1") != null);

    // 4. Clean disconnect so server thread exits promptly.
    const bye_frame: []u8 = try client_session.buildDisconnectFrame(allocator);
    defer allocator.free(bye_frame);
    net_core.native_websocket.sendBinary(ws_handle, bye_frame);

    srv_thread.join();
    srv_joined = true;
    try expect(!srv_ctx.had_error);
    try expectEqual(welcome.player_id, srv_ctx.summary.player_id);
    try expect(srv_ctx.summary.bytes_sent > 0);
}

// ============================================================================
// Outfirst Trails 16-Player Star P2P Protocol (Native + WebGPU via z.net.Session)
// ============================================================================

/// Magic prefix byte distinguishing fragmented Channel 1 envelopes from single-frame payloads.
pub const p2p_frag_magic: u8 = 0xF7;
pub const p2p_frag_header_bytes: usize = 8;
/// Strict <= 8 KiB safe floor across both WebRTC SCTP DataChannels (16 KiB floor) and
/// base64-encoded WebSocket relay frames (16,384 B wire cap => ~12,270 B raw).
pub const p2p_max_single_frame_bytes: usize = 8000;
pub const p2p_max_frag_payload_bytes: usize = p2p_max_single_frame_bytes - p2p_frag_header_bytes;
pub const p2p_max_fragments: usize = 32;
pub const p2p_max_reassembled_bytes: usize = p2p_max_frag_payload_bytes * p2p_max_fragments;
pub const p2p_max_hikers: usize = 16;
pub const p2p_max_snapshot_bodies: usize = 48;
pub const p2p_max_snapshot_rabbits: usize = 16;
pub const p2p_max_thing_poses: usize = 48;
pub const p2p_max_things_per_delta: usize = 64;
pub const p2p_max_removed_per_delta: usize = 128;
pub const p2p_thing_wire_bytes: usize = 96;

/// Wrapping 32-bit sequence check (`seq` strictly newer than `last_seq` modulo 2^32).
pub fn isNewerSeq(seq: u32, last_seq: u32) bool {
    const diff: u32 = seq -% last_seq;
    return diff > 0 and diff < 0x8000_0000;
}

fn isUnitQuat(q: [4]f32) bool {
    var len_sq: f32 = 0.0;
    for (q) |part| {
        if (!isFinitePlayerCoord(part)) {
            return false;
        }
        len_sq += part * part;
    }
    return len_sq > 0.99 and len_sq < 1.01;
}

fn isValidBlockCoord(pos: [3]i32) bool {
    const limit: i32 = world_sim.Edit.farthest;
    return pos[0] >= -limit and pos[0] <= limit and
        pos[1] >= -limit and pos[1] <= limit and
        pos[2] >= -limit and pos[2] <= limit;
}

/// The discovery server, through which players find each other wherever they have the game from: what hands out a plain
/// web page knows nothing of games. Another one can be written into the box in the Co-op screen, for example
/// `ws://127.0.0.1:7777` for that of `zig build signal-server`.
pub const public_signal_server: []const u8 = "wss://outfirst-trails.onrender.com";

/// How long a player has waited for the server, and then for the friend's game. Both may be asleep: the public server
/// while nobody plays, and it takes about a minute to wake up; the friend's game on a phone, which may give a page that
/// nobody sees no time at all - and whoever has just sent the code with a messenger is looking at the messenger. (On a
/// computer that game goes on behind the messenger: `zimr.runWhileHidden`.)
pub const JoinWait = struct {
    for_server_s: f32 = 0.0,
    for_host_s: f32 = 0.0,

    /// From then on the player reads that the server is waking up.
    const soon_s: f32 = 3.0;
    const most_for_server_s: f32 = 120.0;
    /// Where the two browsers find no direct way, it takes about this long until the server passes on what the games
    /// have to tell each other. From then on the player reads what the friend has to do. There is no end to it: the
    /// server knows of a host, who answers as soon as somebody looks at the game again.
    const host_answers_within_s: f32 = 20.0;

    pub const Stage = enum {
        asks_server,
        wakes_server,
        asks_host,
        host_looks_away,
        no_server,
        /// Not after some time: the server says it at once.
        no_host,

        pub fn text(self: Stage) []const u8 {
            return switch (self) {
                .asks_server => "Asking the server",
                .wakes_server => "Waking the server, up to a minute",
                .asks_host => "Asking your friend's game",
                .host_looks_away => "Waiting for your friend to look at the game",
                .no_server => "The server does not answer",
                .no_host => "Nobody hosts with this code",
            };
        }
    };

    /// `delta_seconds` have gone by. `is_in_room`: the server has answered.
    pub fn step(self: *JoinWait, delta_seconds: f32, is_in_room: bool) Stage {
        if (is_in_room) {
            self.for_host_s += delta_seconds;
            return if (self.for_host_s < host_answers_within_s) .asks_host else .host_looks_away;
        }
        self.for_server_s += delta_seconds;
        if (self.for_server_s < soon_s) {
            return .asks_server;
        }
        return if (self.for_server_s < most_for_server_s) .wakes_server else .no_server;
    }
};

/// Packet tags carried over `z.net.Session` Channel 0 (unreliable 15 Hz) and Channel 1 (reliable). Older games had them
/// from 0x10 and from 0x30 on: they know none of these, so they find no host here rather than a world that they would
/// read wrongly.
pub const P2pPacketKind = enum(u8) {
    guest_pose = 0x50,
    host_world_snapshot = 0x51,
    thing_poses = 0x52,
    welcome_state = 0x60,
    block_edit = 0x61,
    chunk_sync = 0x62,
    backcountry_sync = 0x63,
    backcountry_action = 0x64,
    chat = 0x65,
    block_override = 0x66,
    things_delta = 0x67,
    rabbits_sync = 0x68,
    rabbit_action = 0x69,
    sign_update = 0x6A,
    drop_body = 0x6B,
    take_drop = 0x6C,
    quest_sync = 0x6D,
};

/// Compact player pose flags packed into one byte inside `P2pGuestPose` and `P2pHikerPose`.
pub const P2pHikerFlags = struct {
    pub const crouching: u8 = 1 << 0;
    pub const sprinting: u8 = 1 << 1;
    pub const match_lit: u8 = 1 << 2;
    pub const compass_held: u8 = 1 << 3;
    pub const grounded: u8 = 1 << 4;
};

/// Compact unreliable Channel 0 pose sent by each guest to the star host at 15 Hz.
pub const P2pGuestPose = struct {
    seq: u32 = 0,
    world_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    yaw_rad: f32 = 0.0,
    pitch_rad: f32 = 0.0,
    speed_mps: f32 = 0.0,
    flags: u8 = 0,
    held_item_id: u16 = 0,
    active_flag_color: u8 = 0,
    name_len: u8 = 0,
    name_buf: [player_names.longest_name]u8 = @splat(0),

    pub fn nameSlice(self: *const P2pGuestPose) []const u8 {
        return self.name_buf[0..@min(self.name_len, self.name_buf.len)];
    }

    pub fn setName(self: *P2pGuestPose, raw: []const u8) void {
        const n: usize = @min(raw.len, self.name_buf.len);
        @memcpy(self.name_buf[0..n], raw[0..n]);
        self.name_len = @intCast(n);
    }

    pub fn encode(self: *const P2pGuestPose, out_buf: []u8) error{BufferTooSmall}![]u8 {
        const name: []const u8 = self.nameSlice();
        const needed: usize = 1 + 4 + 24 + 12 + 5 + name.len;
        if (out_buf.len < needed) {
            return error.BufferTooSmall;
        }
        var c: usize = 0;
        out_buf[c] = @backingInt(P2pPacketKind.guest_pose);
        c += 1;
        writeInt(u32, out_buf[c..][0..4], self.seq, .little);
        c += 4;
        inline for (0..3) |axis| {
            writeInt(u64, out_buf[c..][0..8], @bitCast(self.world_pos[axis]), .little);
            c += 8;
        }
        writeInt(u32, out_buf[c..][0..4], @bitCast(self.yaw_rad), .little);
        c += 4;
        writeInt(u32, out_buf[c..][0..4], @bitCast(self.pitch_rad), .little);
        c += 4;
        writeInt(u32, out_buf[c..][0..4], @bitCast(self.speed_mps), .little);
        c += 4;
        out_buf[c] = self.flags;
        c += 1;
        writeInt(u16, out_buf[c..][0..2], self.held_item_id, .little);
        c += 2;
        out_buf[c] = self.active_flag_color;
        c += 1;
        out_buf[c] = @intCast(name.len);
        c += 1;
        @memcpy(out_buf[c .. c + name.len], name);
        c += name.len;
        return out_buf[0..c];
    }

    pub fn decode(bytes: []const u8) BinaryReader.ReadError!P2pGuestPose {
        var r: BinaryReader = .init(bytes);
        const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
        if (tag != .guest_pose) {
            return error.InvalidEnumTag;
        }
        var out: P2pGuestPose = .{};
        out.seq = try r.readLeInt(u32);
        out.world_pos[0] = try r.readF64();
        out.world_pos[1] = try r.readF64();
        out.world_pos[2] = try r.readF64();
        out.yaw_rad = try r.readF32();
        out.pitch_rad = try r.readF32();
        out.speed_mps = try r.readF32();
        out.flags = try r.readU8();
        out.held_item_id = try r.readLeInt(u16);
        out.active_flag_color = try r.readU8();
        const nlen: usize = @min(try r.readU8(), out.name_buf.len);
        const nslice: []const u8 = try r.readSlice(nlen);
        @memcpy(out.name_buf[0..nlen], nslice);
        out.name_len = @intCast(nlen);
        if (!isFinitePlayerCoord(out.world_pos[0]) or
            !isFinitePlayerCoord(out.world_pos[1]) or
            !isFinitePlayerCoord(out.world_pos[2]))
        {
            return error.InvalidEnumTag;
        }
        return out;
    }
};

/// One hiker entry packed inside the host's coalesced Channel 0 snapshot.
pub const P2pHikerSnapshot = struct {
    peer_id: u32 = 0,
    pose: P2pGuestPose = .{},
};

/// Dynamic rigid-body pose (45 bytes, full `f64` world precision) coalesced into the host's Channel 0 snapshot.
pub const P2pBodySnapshot = struct {
    /// Stable replicated ID (firewood/food `thing_id` or dropped body `net_id`).
    body_id: u32 = 0,
    /// `0` = firewood, `1` = cooking food, `2` = dropped stone/item body.
    kind: u8 = 0,
    world_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    rot: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 },
};

/// Compact live roaming rabbit pose (33 bytes) coalesced into the host's Channel 0 snapshot.
pub const P2pRabbitSnapshot = struct {
    rabbit_id: u32 = 0,
    pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    yaw_rad: f32 = 0.0,
    mode: u8 = 0,
};

/// Single coalesced Channel 0 snapshot broadcast by the host to each guest at 15 Hz (`<= 4 KiB`).
pub const P2pHostSnapshot = struct {
    seq: u32 = 0,
    world_time_ticks: u64 = 0,
    weather_kind: u8 = 0,
    weather_target_kind: u8 = 0,
    weather_transition_t: f32 = 0.0,
    rain_intensity: f32 = 0.0,
    wind_speed: f32 = 0.0,
    wind_angle_rad: f32 = 0.0,
    hikers: [p2p_max_hikers]P2pHikerSnapshot = @splat(.{}),
    hiker_count: usize = 0,
    bodies: [p2p_max_snapshot_bodies]P2pBodySnapshot = @splat(.{}),
    body_count: usize = 0,
    rabbits: [p2p_max_snapshot_rabbits]P2pRabbitSnapshot = @splat(.{}),
    rabbit_count: usize = 0,

    pub fn encode(self: *const P2pHostSnapshot, allocator: Allocator) Allocator.Error![]u8 {
        var w: BinaryWriter = .{};
        errdefer w.deinit(allocator);
        try w.writeU8(allocator, @backingInt(P2pPacketKind.host_world_snapshot));
        try w.writeLeInt(allocator, u32, self.seq);
        try w.writeLeInt(allocator, u64, self.world_time_ticks);
        try w.writeU8(allocator, self.weather_kind);
        try w.writeU8(allocator, self.weather_target_kind);
        try w.writeF32(allocator, self.weather_transition_t);
        try w.writeF32(allocator, self.rain_intensity);
        try w.writeF32(allocator, self.wind_speed);
        try w.writeF32(allocator, self.wind_angle_rad);

        const h_count: usize = @min(self.hiker_count, p2p_max_hikers);
        try w.writeU8(allocator, @intCast(h_count));
        var hi: usize = 0;
        while (hi < h_count) : (hi += 1) {
            const h: P2pHikerSnapshot = self.hikers[hi];
            try w.writeLeInt(allocator, u32, h.peer_id);
            try w.writeF64(allocator, h.pose.world_pos[0]);
            try w.writeF64(allocator, h.pose.world_pos[1]);
            try w.writeF64(allocator, h.pose.world_pos[2]);
            try w.writeF32(allocator, h.pose.yaw_rad);
            try w.writeF32(allocator, h.pose.pitch_rad);
            try w.writeF32(allocator, h.pose.speed_mps);
            try w.writeU8(allocator, h.pose.flags);
            try w.writeLeInt(allocator, u16, h.pose.held_item_id);
            const name: []const u8 = h.pose.nameSlice();
            try w.writeU8(allocator, @intCast(name.len));
            try w.writeSlice(allocator, name);
        }

        const b_count: usize = @min(self.body_count, p2p_max_snapshot_bodies);
        try w.writeU8(allocator, @intCast(b_count));
        var bi: usize = 0;
        while (bi < b_count) : (bi += 1) {
            const b: P2pBodySnapshot = self.bodies[bi];
            try w.writeLeInt(allocator, u32, b.body_id);
            try w.writeU8(allocator, b.kind);
            try w.writeF64(allocator, b.world_pos[0]);
            try w.writeF64(allocator, b.world_pos[1]);
            try w.writeF64(allocator, b.world_pos[2]);
            try w.writeF32(allocator, b.rot[0]);
            try w.writeF32(allocator, b.rot[1]);
            try w.writeF32(allocator, b.rot[2]);
            try w.writeF32(allocator, b.rot[3]);
        }

        const r_count: usize = @min(self.rabbit_count, p2p_max_snapshot_rabbits);
        try w.writeU8(allocator, @intCast(r_count));
        var ri: usize = 0;
        while (ri < r_count) : (ri += 1) {
            const rb: P2pRabbitSnapshot = self.rabbits[ri];
            try w.writeLeInt(allocator, u32, rb.rabbit_id);
            try w.writeF64(allocator, rb.pos[0]);
            try w.writeF64(allocator, rb.pos[1]);
            try w.writeF64(allocator, rb.pos[2]);
            try w.writeF32(allocator, rb.yaw_rad);
            try w.writeU8(allocator, rb.mode);
        }
        return w.bytes.toOwnedSlice(allocator);
    }

    pub fn decode(bytes: []const u8) BinaryReader.ReadError!P2pHostSnapshot {
        var r: BinaryReader = .init(bytes);
        const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
        if (tag != .host_world_snapshot) {
            return error.InvalidEnumTag;
        }
        var out: P2pHostSnapshot = .{};
        out.seq = try r.readLeInt(u32);
        out.world_time_ticks = try r.readLeInt(u64);
        out.weather_kind = try r.readU8();
        out.weather_target_kind = try r.readU8();
        out.weather_transition_t = try r.readF32();
        out.rain_intensity = try r.readF32();
        out.wind_speed = try r.readF32();
        out.wind_angle_rad = try r.readF32();

        const h_count: usize = try r.readU8();
        if (h_count > p2p_max_hikers) {
            return error.PayloadTooLarge;
        }
        out.hiker_count = h_count;
        var hi: usize = 0;
        while (hi < h_count) : (hi += 1) {
            var h: P2pHikerSnapshot = .{};
            h.peer_id = try r.readLeInt(u32);
            h.pose.world_pos[0] = try r.readF64();
            h.pose.world_pos[1] = try r.readF64();
            h.pose.world_pos[2] = try r.readF64();
            h.pose.yaw_rad = try r.readF32();
            h.pose.pitch_rad = try r.readF32();
            h.pose.speed_mps = try r.readF32();
            h.pose.flags = try r.readU8();
            h.pose.held_item_id = try r.readLeInt(u16);
            const nlen: usize = @min(try r.readU8(), h.pose.name_buf.len);
            const nslice: []const u8 = try r.readSlice(nlen);
            @memcpy(h.pose.name_buf[0..nlen], nslice);
            h.pose.name_len = @intCast(nlen);
            if (!isFinitePlayerCoord(h.pose.world_pos[0]) or
                !isFinitePlayerCoord(h.pose.world_pos[1]) or
                !isFinitePlayerCoord(h.pose.world_pos[2]))
            {
                return error.InvalidEnumTag;
            }
            out.hikers[hi] = h;
        }

        const b_count: usize = try r.readU8();
        if (b_count > p2p_max_snapshot_bodies) {
            return error.PayloadTooLarge;
        }
        out.body_count = b_count;
        var bi: usize = 0;
        while (bi < b_count) : (bi += 1) {
            const b: P2pBodySnapshot = .{
                .body_id = try r.readLeInt(u32),
                .kind = try r.readU8(),
                .world_pos = .{ try r.readF64(), try r.readF64(), try r.readF64() },
                .rot = .{ try r.readF32(), try r.readF32(), try r.readF32(), try r.readF32() },
            };
            if (!isFinitePlayerCoord(b.world_pos[0]) or
                !isFinitePlayerCoord(b.world_pos[1]) or
                !isFinitePlayerCoord(b.world_pos[2]) or
                !isUnitQuat(b.rot))
            {
                return error.InvalidEnumTag;
            }
            out.bodies[bi] = b;
        }

        const r_count: usize = try r.readU8();
        if (r_count > p2p_max_snapshot_rabbits) {
            return error.PayloadTooLarge;
        }
        out.rabbit_count = r_count;
        var ri: usize = 0;
        while (ri < r_count) : (ri += 1) {
            const rb: P2pRabbitSnapshot = .{
                .rabbit_id = try r.readLeInt(u32),
                .pos = .{ try r.readF64(), try r.readF64(), try r.readF64() },
                .yaw_rad = try r.readF32(),
                .mode = try r.readU8(),
            };
            if (!isFinitePlayerCoord(rb.pos[0]) or
                !isFinitePlayerCoord(rb.pos[1]) or
                !isFinitePlayerCoord(rb.pos[2]) or
                !isFinitePlayerCoord(rb.yaw_rad))
            {
                return error.InvalidEnumTag;
            }
            out.rabbits[ri] = rb;
        }
        return out;
    }
};

/// One moving `Thing` pose entry streamed over Channel 0 (`P2pThingPoses`).
pub const P2pThingPoseEntry = struct {
    thing_id: u32 = 0,
    place: [3]f64 = .{ 0.0, 0.0, 0.0 },
    turn: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 },
};

/// Unreliable Channel 0 batch of up to 48 moving `Thing` poses (`<= 2.2 KiB`) for smooth motion.
pub const P2pThingPoses = struct {
    seq: u32 = 0,
    entries: [p2p_max_thing_poses]P2pThingPoseEntry = @splat(.{}),
    count: usize = 0,

    pub fn encode(self: *const P2pThingPoses, allocator: Allocator) Allocator.Error![]u8 {
        var w: BinaryWriter = .{};
        errdefer w.deinit(allocator);
        try w.writeU8(allocator, @backingInt(P2pPacketKind.thing_poses));
        try w.writeLeInt(allocator, u32, self.seq);
        const n: usize = @min(self.count, p2p_max_thing_poses);
        try w.writeU8(allocator, @intCast(n));
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const e: P2pThingPoseEntry = self.entries[i];
            try w.writeLeInt(allocator, u32, e.thing_id);
            try w.writeF64(allocator, e.place[0]);
            try w.writeF64(allocator, e.place[1]);
            try w.writeF64(allocator, e.place[2]);
            try w.writeF32(allocator, e.turn[0]);
            try w.writeF32(allocator, e.turn[1]);
            try w.writeF32(allocator, e.turn[2]);
            try w.writeF32(allocator, e.turn[3]);
        }
        return w.bytes.toOwnedSlice(allocator);
    }

    pub fn decode(bytes: []const u8) BinaryReader.ReadError!P2pThingPoses {
        var r: BinaryReader = .init(bytes);
        const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
        if (tag != .thing_poses) {
            return error.InvalidEnumTag;
        }
        var out: P2pThingPoses = .{};
        out.seq = try r.readLeInt(u32);
        const n: usize = try r.readU8();
        if (n > p2p_max_thing_poses) {
            return error.PayloadTooLarge;
        }
        out.count = n;
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const e: P2pThingPoseEntry = .{
                .thing_id = try r.readLeInt(u32),
                .place = .{ try r.readF64(), try r.readF64(), try r.readF64() },
                .turn = .{ try r.readF32(), try r.readF32(), try r.readF32(), try r.readF32() },
            };
            if (!isFinitePlayerCoord(e.place[0]) or
                !isFinitePlayerCoord(e.place[1]) or
                !isFinitePlayerCoord(e.place[2]) or
                !isUnitQuat(e.turn))
            {
                return error.InvalidEnumTag;
            }
            out.entries[i] = e;
        }
        return out;
    }
};

/// Authoritative Channel 1 welcome packet sent by host to each newly connected guest.
pub const P2pWelcomeState = struct {
    world_seed: u64 = 0,
    world_time_ticks: u64 = 0,
    spawn_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    /// The first number that this guest gives to a thing of its own (`BackcountryState.numberThingsFrom`).
    first_number: u32 = 0,
    world_name: []const u8 = "",
    /// What `BackcountryState.encodeCamp` wrote.
    camp: []const u8 = &.{},

    pub fn encode(
        allocator: Allocator,
        world_seed: u64,
        world_time_ticks: u64,
        spawn_pos: [3]f64,
        first_number: u32,
        world_name: []const u8,
        camp: []const u8,
    ) Allocator.Error![]u8 {
        var w: BinaryWriter = .{};
        errdefer w.deinit(allocator);
        try w.writeU8(allocator, @backingInt(P2pPacketKind.welcome_state));
        try w.writeLeInt(allocator, u64, world_seed);
        try w.writeLeInt(allocator, u64, world_time_ticks);
        try w.writeF64(allocator, spawn_pos[0]);
        try w.writeF64(allocator, spawn_pos[1]);
        try w.writeF64(allocator, spawn_pos[2]);
        try w.writeLeInt(allocator, u32, first_number);
        try w.writeLenPrefixedBytes(allocator, world_name[0..@min(world_name.len, 64)]);
        try w.writeLenPrefixedBytes(allocator, camp);
        return w.bytes.toOwnedSlice(allocator);
    }

    pub fn decode(bytes: []const u8) BinaryReader.ReadError!P2pWelcomeState {
        var r: BinaryReader = .init(bytes);
        const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
        if (tag != .welcome_state) {
            return error.InvalidEnumTag;
        }
        const seed: u64 = try r.readLeInt(u64);
        const ticks: u64 = try r.readLeInt(u64);
        const sp: [3]f64 = .{ try r.readF64(), try r.readF64(), try r.readF64() };
        if (!isFinitePlayerCoord(sp[0]) or !isFinitePlayerCoord(sp[1]) or !isFinitePlayerCoord(sp[2])) {
            return error.InvalidEnumTag;
        }
        const first_number: u32 = try r.readLeInt(u32);
        const name: []const u8 = try r.readLenPrefixedBytes(64);
        const camp: []const u8 = try r.readLenPrefixedBytes(p2p_max_reassembled_bytes);
        return .{
            .world_seed = seed,
            .world_time_ticks = ticks,
            .spawn_pos = sp,
            .first_number = first_number,
            .world_name = name,
            .camp = camp,
        };
    }
};

/// Authoritative backcountry action tags replicated reliably over Channel 1 in star P2P co-op.
pub const P2pBackcountryActionKind = enum(u8) {
    drop_wood = 1,
    match_ignite = 2,
    place_flag = 3,
    remove_flag = 4,
    stack_cairn = 5,
    place_snare = 6,
    place_fish_trap = 7,
    drop_food = 8,
    take_wood = 9,
    take_food = 10,
    take_trap = 11,
    take_flag = 12,
    settle_wood = 13,
    settle_food = 14,
};

/// Compact Channel 1 backcountry action message (guests -> host -> all guests but the one who did it).
pub const P2pBackcountryAction = struct {
    kind: P2pBackcountryActionKind = .drop_wood,
    /// Counts a guest's actions, from 1 on (`P2pCampSync.heard`).
    action_number: u32 = 0,
    /// The number of the wood or food that this is about.
    thing_id: u32 = 0,
    arg_u8: u8 = 0,
    arg_u32: u32 = 0,
    block_a: [3]i32 = .{ 0, 0, 0 },
    block_b: [3]i32 = .{ 0, 0, 0 },
    pos_f64: [3]f64 = .{ 0.0, 0.0, 0.0 },
    vec_f32: [3]f32 = .{ 0.0, 0.0, 0.0 },
    /// How something is turned that comes into the world, as a unit quaternion.
    turn_f32: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 },

    pub fn encode(self: *const P2pBackcountryAction, allocator: Allocator) Allocator.Error![]u8 {
        var w: BinaryWriter = .{};
        errdefer w.deinit(allocator);
        try w.writeU8(allocator, @backingInt(P2pPacketKind.backcountry_action));
        try w.writeU8(allocator, @backingInt(self.kind));
        try w.writeLeInt(allocator, u32, self.action_number);
        try w.writeLeInt(allocator, u32, self.thing_id);
        try w.writeU8(allocator, self.arg_u8);
        try w.writeLeInt(allocator, u32, self.arg_u32);
        inline for (0..3) |i| {
            try w.writeLeInt(allocator, i32, self.block_a[i]);
        }
        inline for (0..3) |i| {
            try w.writeLeInt(allocator, i32, self.block_b[i]);
        }
        inline for (0..3) |i| {
            try w.writeF64(allocator, self.pos_f64[i]);
        }
        inline for (0..3) |i| {
            try w.writeF32(allocator, self.vec_f32[i]);
        }
        inline for (0..4) |i| {
            try w.writeF32(allocator, self.turn_f32[i]);
        }
        return w.bytes.toOwnedSlice(allocator);
    }

    pub fn decode(bytes: []const u8) BinaryReader.ReadError!P2pBackcountryAction {
        var r: BinaryReader = .init(bytes);
        const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
        if (tag != .backcountry_action) {
            return error.InvalidEnumTag;
        }
        var out: P2pBackcountryAction = .{};
        out.kind = try r.readEnum(P2pBackcountryActionKind);
        out.action_number = try r.readLeInt(u32);
        out.thing_id = try r.readLeInt(u32);
        out.arg_u8 = try r.readU8();
        out.arg_u32 = try r.readLeInt(u32);
        inline for (0..3) |i| {
            out.block_a[i] = try r.readLeInt(i32);
        }
        inline for (0..3) |i| {
            out.block_b[i] = try r.readLeInt(i32);
        }
        inline for (0..3) |i| {
            out.pos_f64[i] = try r.readF64();
        }
        inline for (0..3) |i| {
            out.vec_f32[i] = try r.readF32();
        }
        for (0..3) |i| {
            if (!isFinitePlayerCoord(out.pos_f64[i]) or !isFinitePlayerCoord(out.vec_f32[i])) {
                return error.InvalidEnumTag;
            }
        }
        // Anything but a turn, which has length one, would tear the physics apart.
        for (&out.turn_f32) |*part| {
            part.* = try r.readF32();
        }
        if (!isUnitQuat(out.turn_f32)) {
            return error.InvalidEnumTag;
        }
        return out;
    }
};

/// What the host tells each guest of its camp.
pub const P2pCampSync = struct {
    /// The number of this guest's last action that the host had heard of when it wrote this. An older camp than the
    /// guest's own last action would undo what they have done since, so the guest passes over it.
    heard: u32,
    /// What `BackcountryState.encodeCamp` wrote.
    camp: []const u8,

    pub fn encode(self: P2pCampSync, allocator: Allocator) Allocator.Error![]u8 {
        var w: BinaryWriter = .{};
        errdefer w.deinit(allocator);
        try w.writeU8(allocator, @backingInt(P2pPacketKind.backcountry_sync));
        try w.writeLeInt(allocator, u32, self.heard);
        try w.writeLenPrefixedBytes(allocator, self.camp);
        return w.bytes.toOwnedSlice(allocator);
    }

    pub fn decode(bytes: []const u8) BinaryReader.ReadError!P2pCampSync {
        var r: BinaryReader = .init(bytes);
        const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
        if (tag != .backcountry_sync) {
            return error.InvalidEnumTag;
        }
        const heard: u32 = try r.readLeInt(u32);
        return .{ .heard = heard, .camp = try r.readLenPrefixedBytes(p2p_max_reassembled_bytes) };
    }
};

/// Encode a Channel 1 P2P packet with one edit of the blocks.
pub fn encodeP2pBlockEdit(allocator: Allocator, edit: world_sim.Edit) Allocator.Error![]u8 {
    var w: BinaryWriter = .{};
    errdefer w.deinit(allocator);
    try w.writeU8(allocator, @backingInt(P2pPacketKind.block_edit));
    try writeEdit(&w, allocator, edit);
    return w.bytes.toOwnedSlice(allocator);
}

pub fn decodeP2pBlockEdit(bytes: []const u8) BinaryReader.ReadError!world_sim.Edit {
    var r: BinaryReader = .init(bytes);
    const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
    if (tag != .block_edit) {
        return error.InvalidEnumTag;
    }
    return readEdit(&r);
}

/// Host-authoritative single-block override (`0x66`) guaranteeing total-order convergence even under
/// concurrent conflicting `.put` / `.take` edits.
pub const P2pBlockOverride = struct {
    pos: [3]i32 = .{ 0, 0, 0 },
    block: voxel.Block = .air,

    pub fn encode(self: P2pBlockOverride, allocator: Allocator) Allocator.Error![]u8 {
        var w: BinaryWriter = .{};
        errdefer w.deinit(allocator);
        try w.writeU8(allocator, @backingInt(P2pPacketKind.block_override));
        try w.writeLeInt(allocator, i32, self.pos[0]);
        try w.writeLeInt(allocator, i32, self.pos[1]);
        try w.writeLeInt(allocator, i32, self.pos[2]);
        try w.writeLeInt(allocator, u16, self.block.typ);
        try w.writeLeInt(allocator, u16, self.block.data);
        return w.bytes.toOwnedSlice(allocator);
    }

    pub fn decode(bytes: []const u8) BinaryReader.ReadError!P2pBlockOverride {
        var r: BinaryReader = .init(bytes);
        const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
        if (tag != .block_override) {
            return error.InvalidEnumTag;
        }
        const pos: [3]i32 = .{
            try r.readLeInt(i32),
            try r.readLeInt(i32),
            try r.readLeInt(i32),
        };
        if (!isValidBlockCoord(pos)) {
            return error.InvalidEnumTag;
        }
        return .{
            .pos = pos,
            .block = .{
                .typ = try r.readLeInt(u16),
                .data = try r.readLeInt(u16),
            },
        };
    }
};

/// Zero-copy decoded view of a Channel 1 `things_delta` (`0x67`) packet carrying up to 64
/// 96-byte `Thing` records and up to 128 removed `ThingId`s.
pub const P2pThingsDelta = struct {
    pub const flag_reset: u8 = 1 << 0;

    flags: u8 = 0,
    thing_count: usize = 0,
    thing_bytes: []const u8 = &.{},
    removed_count: usize = 0,
    removed_bytes: []const u8 = &.{},

    pub fn thingRecord(self: P2pThingsDelta, idx: usize) *const [p2p_thing_wire_bytes]u8 {
        const off: usize = idx * p2p_thing_wire_bytes;
        return self.thing_bytes[off..][0..p2p_thing_wire_bytes];
    }

    pub fn removedId(self: P2pThingsDelta, idx: usize) u32 {
        const off: usize = idx * 4;
        return readInt(u32, self.removed_bytes[off..][0..4], .little);
    }

    pub fn encode(
        allocator: Allocator,
        flags: u8,
        encoded_things: []const [p2p_thing_wire_bytes]u8,
        removed_ids: []const u32,
    ) Allocator.Error![]u8 {
        var w: BinaryWriter = .{};
        errdefer w.deinit(allocator);
        try w.writeU8(allocator, @backingInt(P2pPacketKind.things_delta));
        try w.writeU8(allocator, flags);
        const t_count: usize = @min(encoded_things.len, p2p_max_things_per_delta);
        try w.writeU8(allocator, @intCast(t_count));
        for (encoded_things[0..t_count]) |rec| {
            try w.writeSlice(allocator, &rec);
        }
        const r_count: usize = @min(removed_ids.len, p2p_max_removed_per_delta);
        try w.writeU8(allocator, @intCast(r_count));
        for (removed_ids[0..r_count]) |rid| {
            try w.writeLeInt(allocator, u32, rid);
        }
        return w.bytes.toOwnedSlice(allocator);
    }

    pub fn decode(bytes: []const u8) BinaryReader.ReadError!P2pThingsDelta {
        var r: BinaryReader = .init(bytes);
        const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
        if (tag != .things_delta) {
            return error.InvalidEnumTag;
        }
        const flags: u8 = try r.readU8();
        const t_count: usize = try r.readU8();
        if (t_count > p2p_max_things_per_delta) {
            return error.PayloadTooLarge;
        }
        const thing_bytes: []const u8 = try r.readSlice(t_count * p2p_thing_wire_bytes);
        const r_count: usize = try r.readU8();
        if (r_count > p2p_max_removed_per_delta) {
            return error.PayloadTooLarge;
        }
        const removed_bytes: []const u8 = try r.readSlice(r_count * 4);
        return .{
            .flags = flags,
            .thing_count = t_count,
            .thing_bytes = thing_bytes,
            .removed_count = r_count,
            .removed_bytes = removed_bytes,
        };
    }
};

/// Encode a Channel 1 `rabbits_sync` (`0x68`) snapshot carrying host-authoritative `rabbits.bin` bytes.
pub fn encodeP2pRabbitsSync(allocator: Allocator, rabbits_bin: []const u8) Allocator.Error![]u8 {
    var w: BinaryWriter = .{};
    errdefer w.deinit(allocator);
    try w.writeU8(allocator, @backingInt(P2pPacketKind.rabbits_sync));
    try w.writeLenPrefixedBytes(allocator, rabbits_bin);
    return w.bytes.toOwnedSlice(allocator);
}

pub fn decodeP2pRabbitsSync(bytes: []const u8) BinaryReader.ReadError![]const u8 {
    var r: BinaryReader = .init(bytes);
    const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
    if (tag != .rabbits_sync) {
        return error.InvalidEnumTag;
    }
    return r.readLenPrefixedBytes(p2p_max_reassembled_bytes);
}

/// Guest-to-host rabbit snare action tag (`0x69`).
pub const P2pRabbitActionKind = enum(u8) {
    build_snare = 1,
    dismantle_snare = 2,
    harvest_snare = 3,
};

/// Channel 1 guest-to-host snare action (`0x69`). Carries any locally spawned `ThingId`s so the
/// host can cleanly retract duplicates if two players harvest or dismantle the same snare concurrently.
pub const P2pRabbitAction = struct {
    kind: P2pRabbitActionKind = .build_snare,
    snare_thing_id: u32 = 0,
    spawned_id_0: u32 = 0,
    spawned_id_1: u32 = 0,
    pos_f64: [3]f64 = .{ 0.0, 0.0, 0.0 },
    yaw_f32: f32 = 0.0,

    pub fn encode(self: P2pRabbitAction, allocator: Allocator) Allocator.Error![]u8 {
        var w: BinaryWriter = .{};
        errdefer w.deinit(allocator);
        try w.writeU8(allocator, @backingInt(P2pPacketKind.rabbit_action));
        try w.writeU8(allocator, @backingInt(self.kind));
        try w.writeLeInt(allocator, u32, self.snare_thing_id);
        try w.writeLeInt(allocator, u32, self.spawned_id_0);
        try w.writeLeInt(allocator, u32, self.spawned_id_1);
        try w.writeF64(allocator, self.pos_f64[0]);
        try w.writeF64(allocator, self.pos_f64[1]);
        try w.writeF64(allocator, self.pos_f64[2]);
        try w.writeF32(allocator, self.yaw_f32);
        return w.bytes.toOwnedSlice(allocator);
    }

    pub fn decode(bytes: []const u8) BinaryReader.ReadError!P2pRabbitAction {
        var r: BinaryReader = .init(bytes);
        const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
        if (tag != .rabbit_action) {
            return error.InvalidEnumTag;
        }
        const out: P2pRabbitAction = .{
            .kind = try r.readEnum(P2pRabbitActionKind),
            .snare_thing_id = try r.readLeInt(u32),
            .spawned_id_0 = try r.readLeInt(u32),
            .spawned_id_1 = try r.readLeInt(u32),
            .pos_f64 = .{ try r.readF64(), try r.readF64(), try r.readF64() },
            .yaw_f32 = try r.readF32(),
        };
        if (!isFinitePlayerCoord(out.pos_f64[0]) or
            !isFinitePlayerCoord(out.pos_f64[1]) or
            !isFinitePlayerCoord(out.pos_f64[2]) or
            !isFinitePlayerCoord(out.yaw_f32))
        {
            return error.InvalidEnumTag;
        }
        return out;
    }
};

/// Channel 1 sign text update (`0x6A`) replicating carved wooden signs across peers.
pub const P2pSignUpdate = struct {
    pos: [3]i32 = .{ 0, 0, 0 },
    text: []const u8 = "",

    pub fn encode(self: P2pSignUpdate, allocator: Allocator) Allocator.Error![]u8 {
        var w: BinaryWriter = .{};
        errdefer w.deinit(allocator);
        try w.writeU8(allocator, @backingInt(P2pPacketKind.sign_update));
        try w.writeLeInt(allocator, i32, self.pos[0]);
        try w.writeLeInt(allocator, i32, self.pos[1]);
        try w.writeLeInt(allocator, i32, self.pos[2]);
        try w.writeLenPrefixedBytes(allocator, self.text[0..@min(self.text.len, 180)]);
        return w.bytes.toOwnedSlice(allocator);
    }

    pub fn decode(bytes: []const u8) BinaryReader.ReadError!P2pSignUpdate {
        var r: BinaryReader = .init(bytes);
        const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
        if (tag != .sign_update) {
            return error.InvalidEnumTag;
        }
        const pos: [3]i32 = .{
            try r.readLeInt(i32),
            try r.readLeInt(i32),
            try r.readLeInt(i32),
        };
        if (!isValidBlockCoord(pos)) {
            return error.InvalidEnumTag;
        }
        const text: []const u8 = try r.readLenPrefixedBytes(180);
        return .{ .pos = pos, .text = text };
    }
};

/// Channel 1 dropped physics body (`0x6B`) replicating hearth river stones, dropped item stacks, and
/// dropped procedural tools across peers.
pub const P2pDropBody = struct {
    net_id: u32 = 0,
    is_stone: bool = false,
    block_type: u16 = 0,
    stack: items.ItemStack = .empty,
    drop_tint: ?[3]f32 = null,
    pos_f64: [3]f64 = .{ 0.0, 0.0, 0.0 },
    vel_f32: [3]f32 = .{ 0.0, 0.0, 0.0 },
    rot_f32: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 },

    pub fn encode(self: P2pDropBody, allocator: Allocator) Allocator.Error![]u8 {
        var w: BinaryWriter = .{};
        errdefer w.deinit(allocator);
        try w.writeU8(allocator, @backingInt(P2pPacketKind.drop_body));
        try w.writeLeInt(allocator, u32, self.net_id);
        var flags: u8 = 0;
        if (self.is_stone) {
            flags |= 1 << 0;
        }
        if (self.drop_tint != null) {
            flags |= 1 << 1;
        }
        const payload_kind: u8 = switch (self.stack.payload) {
            .empty => 0,
            .base_item => 1,
            .procedural_tool => 2,
        };
        try w.writeU8(allocator, flags);
        try w.writeU8(allocator, payload_kind);
        try w.writeLeInt(allocator, u16, self.block_type);
        try w.writeLeInt(allocator, u16, self.stack.count);
        switch (self.stack.payload) {
            .empty => {},
            .base_item => |item_id| try w.writeLeInt(allocator, u16, item_id),
            .procedural_tool => |tool| {
                try w.writeLeInt(allocator, u32, tool.seed);
                try w.writeLeInt(allocator, u16, tool.head_item_id);
                try w.writeLeInt(allocator, u16, tool.handle_item_id);
                try w.writeLeInt(allocator, u16, tool.binding_item_id);
                try w.writeF32(allocator, tool.damage);
                try w.writeF32(allocator, tool.swing_speed);
                try w.writeLeInt(allocator, u32, tool.max_durability);
                try w.writeLeInt(allocator, u32, tool.durability);
            },
        }
        if (self.drop_tint) |tint| {
            try w.writeF32(allocator, tint[0]);
            try w.writeF32(allocator, tint[1]);
            try w.writeF32(allocator, tint[2]);
        }
        inline for (0..3) |i| {
            try w.writeF64(allocator, self.pos_f64[i]);
        }
        inline for (0..3) |i| {
            try w.writeF32(allocator, self.vel_f32[i]);
        }
        inline for (0..4) |i| {
            try w.writeF32(allocator, self.rot_f32[i]);
        }
        return w.bytes.toOwnedSlice(allocator);
    }

    pub fn decode(bytes: []const u8) BinaryReader.ReadError!P2pDropBody {
        var r: BinaryReader = .init(bytes);
        const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
        if (tag != .drop_body) {
            return error.InvalidEnumTag;
        }
        var out: P2pDropBody = .{};
        out.net_id = try r.readLeInt(u32);
        const flags: u8 = try r.readU8();
        out.is_stone = (flags & (1 << 0)) != 0;
        const has_tint: bool = (flags & (1 << 1)) != 0;
        const payload_kind: u8 = try r.readU8();
        out.block_type = try r.readLeInt(u16);
        const count: u16 = try r.readLeInt(u16);
        out.stack = switch (payload_kind) {
            0 => .empty,
            1 => items.ItemStack.fromBaseItem(try r.readLeInt(u16), count),
            2 => items.ItemStack.fromTool(.{
                .seed = try r.readLeInt(u32),
                .head_item_id = try r.readLeInt(u16),
                .handle_item_id = try r.readLeInt(u16),
                .binding_item_id = try r.readLeInt(u16),
                .damage = try r.readF32(),
                .swing_speed = try r.readF32(),
                .max_durability = try r.readLeInt(u32),
                .durability = try r.readLeInt(u32),
            }),
            else => return error.InvalidEnumTag,
        };
        if (has_tint) {
            const t: [3]f32 = .{ try r.readF32(), try r.readF32(), try r.readF32() };
            if (!isFinitePlayerCoord(t[0]) or !isFinitePlayerCoord(t[1]) or !isFinitePlayerCoord(t[2])) {
                return error.InvalidEnumTag;
            }
            out.drop_tint = t;
        }
        inline for (0..3) |i| {
            out.pos_f64[i] = try r.readF64();
        }
        inline for (0..3) |i| {
            out.vel_f32[i] = try r.readF32();
        }
        inline for (0..4) |i| {
            out.rot_f32[i] = try r.readF32();
        }
        for (0..3) |i| {
            if (!isFinitePlayerCoord(out.pos_f64[i]) or !isFinitePlayerCoord(out.vel_f32[i])) {
                return error.InvalidEnumTag;
            }
        }
        if (!isUnitQuat(out.rot_f32)) {
            return error.InvalidEnumTag;
        }
        return out;
    }
};

/// Channel 1 packet (`0x6C`) announcing that a replicated dropped stone/item body was picked up.
pub fn encodeP2pTakeDrop(allocator: Allocator, net_id: u32) Allocator.Error![]u8 {
    var w: BinaryWriter = .{};
    errdefer w.deinit(allocator);
    try w.writeU8(allocator, @backingInt(P2pPacketKind.take_drop));
    try w.writeLeInt(allocator, u32, net_id);
    return w.bytes.toOwnedSlice(allocator);
}

pub fn decodeP2pTakeDrop(bytes: []const u8) BinaryReader.ReadError!u32 {
    var r: BinaryReader = .init(bytes);
    const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
    if (tag != .take_drop) {
        return error.InvalidEnumTag;
    }
    return r.readLeInt(u32);
}

/// Encode a Channel 1 P2P compressed chunk sync packet.
pub fn encodeP2pChunkSync(
    allocator: Allocator,
    pos: voxel.ChunkPosition,
    compressed_voxels: []const u8,
) Allocator.Error![]u8 {
    var w: BinaryWriter = .{};
    errdefer w.deinit(allocator);
    try w.writeU8(allocator, @backingInt(P2pPacketKind.chunk_sync));
    try w.writeChunkPos(allocator, pos);
    try w.writeLenPrefixedBytes(allocator, compressed_voxels);
    return w.bytes.toOwnedSlice(allocator);
}

pub fn decodeP2pChunkSync(bytes: []const u8) BinaryReader.ReadError!ChunkDataPacket {
    var r: BinaryReader = .init(bytes);
    const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
    if (tag != .chunk_sync) {
        return error.InvalidEnumTag;
    }
    const pos: voxel.ChunkPosition = try r.readChunkPos();
    const voxels: []const u8 = try r.readLenPrefixedBytes(p2p_max_reassembled_bytes);
    return .{ .pos = pos, .compressed_voxels = voxels };
}

/// Encode a Channel 1 P2P chat message (`sender_peer_id`, `text`).
pub fn encodeP2pChat(
    allocator: Allocator,
    sender_peer_id: u32,
    text: []const u8,
) Allocator.Error![]u8 {
    var w: BinaryWriter = .{};
    errdefer w.deinit(allocator);
    try w.writeU8(allocator, @backingInt(P2pPacketKind.chat));
    try w.writeLeInt(allocator, u32, sender_peer_id);
    try w.writeLenPrefixedBytes(allocator, text[0..@min(text.len, 180)]);
    return w.bytes.toOwnedSlice(allocator);
}

pub fn decodeP2pChat(bytes: []const u8) BinaryReader.ReadError!ChatPacket {
    var r: BinaryReader = .init(bytes);
    const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
    if (tag != .chat) {
        return error.InvalidEnumTag;
    }
    const sender: u32 = try r.readLeInt(u32);
    const msg: []const u8 = try r.readLenPrefixedBytes(180);
    return .{ .sender_id = sender, .message = msg };
}

/// Channel 1 reliable packet (`0x6D`) carrying host-authoritative quest/cutscene sync (`subkind = 0`)
/// or a single guest-observed milestone `Fact` (`subkind = 1`) back to the star host (D5=A).
pub const P2pQuestSync = union(enum) {
    host_state: []const u8,
    guest_fact: u8,
};

pub fn encodeP2pQuestSyncHost(allocator: Allocator, quest_payload: []const u8) Allocator.Error![]u8 {
    var w: BinaryWriter = .{};
    errdefer w.deinit(allocator);
    try w.writeU8(allocator, @backingInt(P2pPacketKind.quest_sync));
    try w.writeU8(allocator, 0);
    try w.writeLenPrefixedBytes(allocator, quest_payload);
    return w.bytes.toOwnedSlice(allocator);
}

pub fn encodeP2pQuestFactGuest(allocator: Allocator, fact_id: u8) Allocator.Error![]u8 {
    var w: BinaryWriter = .{};
    errdefer w.deinit(allocator);
    try w.writeU8(allocator, @backingInt(P2pPacketKind.quest_sync));
    try w.writeU8(allocator, 1);
    try w.writeU8(allocator, fact_id);
    return w.bytes.toOwnedSlice(allocator);
}

pub fn decodeP2pQuestSync(bytes: []const u8) BinaryReader.ReadError!P2pQuestSync {
    var r: BinaryReader = .init(bytes);
    const tag: P2pPacketKind = try r.readEnum(P2pPacketKind);
    if (tag != .quest_sync) {
        return error.InvalidEnumTag;
    }
    const subkind: u8 = try r.readU8();
    return switch (subkind) {
        0 => .{ .host_state = try r.readLenPrefixedBytes(256) },
        1 => .{ .guest_fact = try r.readU8() },
        else => error.InvalidEnumTag,
    };
}

/// Split `payload` into `<= 8000 B` Channel 1 frames (zero-copy single frame when `<= 8000 B`,
/// otherwise 8-byte `0xF7` fragment headers capped at `32` fragments = `255 KiB`), invoking
/// `sendFn(ctx, frame)` for each piece.
pub fn sendFragmentedP2p(
    msg_id: u16,
    payload: []const u8,
    ctx: anytype,
    comptime sendFn: fn (@TypeOf(ctx), []const u8) void,
) error{PayloadTooLarge}!void {
    if (payload.len > p2p_max_reassembled_bytes) {
        return error.PayloadTooLarge;
    }
    if (payload.len <= p2p_max_single_frame_bytes and
        (payload.len == 0 or payload[0] != p2p_frag_magic))
    {
        sendFn(ctx, payload);
        return;
    }
    const frag_total: usize = @max(1, (payload.len + p2p_max_frag_payload_bytes - 1) / p2p_max_frag_payload_bytes);
    if (frag_total > p2p_max_fragments) {
        return error.PayloadTooLarge;
    }
    var frame_buf: [p2p_max_single_frame_bytes]u8 = undefined;
    var frag_idx: usize = 0;
    while (frag_idx < frag_total) : (frag_idx += 1) {
        const start: usize = frag_idx * p2p_max_frag_payload_bytes;
        const end: usize = @min(start + p2p_max_frag_payload_bytes, payload.len);
        const chunk: []const u8 = payload[start..end];
        frame_buf[0] = p2p_frag_magic;
        frame_buf[1] = 0;
        writeInt(u16, frame_buf[2..4], msg_id, .little);
        writeInt(u16, frame_buf[4..6], @intCast(frag_idx), .little);
        writeInt(u16, frame_buf[6..8], @intCast(frag_total), .little);
        @memcpy(frame_buf[p2p_frag_header_bytes .. p2p_frag_header_bytes + chunk.len], chunk);
        sendFn(ctx, frame_buf[0 .. p2p_frag_header_bytes + chunk.len]);
    }
}

/// Per-peer Channel 1 fragment reassembler supporting up to 16 simultaneous P2P peers cleanly.
/// Heap-allocates staging buffers lazily per peer so stack usage stays tiny on WASM.
pub const P2pReassembler = struct {
    const PeerSlot = struct {
        active: bool = false,
        peer_id: u32 = 0,
        msg_id: u16 = 0,
        frag_total: u16 = 0,
        received_mask: u32 = 0,
        final_len: usize = 0,
        buf: ArrayList(u8) = .empty,
    };

    allocator: Allocator,
    slots: [p2p_max_hikers]PeerSlot = @splat(.{}),

    pub fn init(allocator: Allocator) P2pReassembler {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *P2pReassembler) void {
        for (&self.slots) |*slot| {
            slot.buf.deinit(self.allocator);
            slot.* = .{};
        }
    }

    pub fn resetPeer(self: *P2pReassembler, peer_id: u32) void {
        for (&self.slots) |*slot| {
            if (slot.active and slot.peer_id == peer_id) {
                slot.active = false;
                slot.received_mask = 0;
                slot.final_len = 0;
                slot.buf.clearRetainingCapacity();
            }
        }
    }

    /// Feed one raw Channel 1 frame from `peer_id`. Returns `frame` immediately for unfragmented
    /// messages, `null` while waiting for remaining fragments, or the complete reassembled slice
    /// (valid until the next `feed` for that peer) once the final missing fragment arrives.
    pub fn feed(
        self: *P2pReassembler,
        peer_id: u32,
        frame: []const u8,
    ) error{ CorruptFragment, OutOfMemory }!?[]const u8 {
        if (frame.len == 0 or frame[0] != p2p_frag_magic) {
            return frame;
        }
        if (frame.len < p2p_frag_header_bytes) {
            return error.CorruptFragment;
        }
        const msg_id: u16 = readInt(u16, frame[2..4], .little);
        const frag_idx: u16 = readInt(u16, frame[4..6], .little);
        const frag_total: u16 = readInt(u16, frame[6..8], .little);
        if (frag_total == 0 or frag_total > p2p_max_fragments or frag_idx >= frag_total) {
            return error.CorruptFragment;
        }
        const piece: []const u8 = frame[p2p_frag_header_bytes..];
        if (piece.len > p2p_max_frag_payload_bytes) {
            return error.CorruptFragment;
        }
        if (frag_idx + 1 < frag_total and piece.len != p2p_max_frag_payload_bytes) {
            return error.CorruptFragment;
        }

        // Find existing slot for `peer_id`, or claim an unused slot.
        var target: ?*PeerSlot = null;
        for (&self.slots) |*slot| {
            if (slot.active and slot.peer_id == peer_id) {
                target = slot;
                break;
            }
        }
        if (target == null) {
            for (&self.slots) |*slot| {
                if (!slot.active) {
                    slot.active = true;
                    slot.peer_id = peer_id;
                    slot.received_mask = 0;
                    slot.final_len = 0;
                    slot.msg_id = msg_id;
                    slot.frag_total = frag_total;
                    target = slot;
                    break;
                }
            }
        }
        const slot: *PeerSlot = target orelse return error.CorruptFragment;

        // Starting a fresh message resets partial state cleanly.
        if (slot.received_mask == 0 or slot.msg_id != msg_id or slot.frag_total != frag_total) {
            slot.msg_id = msg_id;
            slot.frag_total = frag_total;
            slot.received_mask = 0;
            slot.final_len = 0;
            const max_needed: usize = @as(usize, frag_total) * p2p_max_frag_payload_bytes;
            try slot.buf.resize(self.allocator, max_needed);
        }
        const offset: usize = @as(usize, frag_idx) * p2p_max_frag_payload_bytes;
        if (offset + piece.len > slot.buf.items.len) {
            return error.CorruptFragment;
        }
        @memcpy(slot.buf.items[offset .. offset + piece.len], piece);
        slot.received_mask |= (@as(u32, 1) << @intCast(frag_idx));
        if (frag_idx + 1 == frag_total) {
            slot.final_len = offset + piece.len;
        }

        const full_mask: u32 = if (frag_total == 32)
            ~@as(u32, 0)
        else
            (@as(u32, 1) << @intCast(frag_total)) - 1;
        if (slot.received_mask == full_mask) {
            slot.received_mask = 0;
            return slot.buf.items[0..slot.final_len];
        }
        return null;
    }
};

test "B5.1 P2P <= 8 KiB fragmenter round-trips 32 KiB payload out-of-order and rejects corrupt headers" {
    var payload: [32 * 1024]u8 = undefined;
    for (&payload, 0..) |*b, idx| {
        b.* = @truncate((idx *% 73 +% 19) ^ (idx >> 5));
    }

    const Capture = struct {
        alloc: Allocator,
        frames: ArrayList([]u8) = .empty,
        oom: bool = false,

        fn onFrame(self: *@This(), frame: []const u8) void {
            const copy: []u8 = self.alloc.dupe(u8, frame) catch {
                self.oom = true;
                return;
            };
            self.frames.append(self.alloc, copy) catch {
                self.alloc.free(copy);
                self.oom = true;
                return;
            };
        }

        fn deinit(self: *@This()) void {
            for (self.frames.items) |f| {
                self.alloc.free(f);
            }
            self.frames.deinit(self.alloc);
        }
    };

    var cap: Capture = .{ .alloc = testing_allocator };
    defer cap.deinit();
    try sendFragmentedP2p(42, &payload, &cap, Capture.onFrame);
    try expect(!cap.oom);
    // 32 KiB splits cleanly into 5 frames, every single one <= 8000 B!
    try expectEqual(@as(usize, 5), cap.frames.items.len);
    for (cap.frames.items) |f| {
        try expect(f.len <= p2p_max_single_frame_bytes);
    }

    // Deliver fragments out of order (4, 1, 3, 0, 2) and confirm exact byte-for-byte reassembly.
    var reasm: P2pReassembler = .init(testing_allocator);
    defer reasm.deinit();
    const order = [5]usize{ 4, 1, 3, 0, 2 };
    var assembled: ?[]const u8 = null;
    for (order) |fi| {
        assembled = try reasm.feed(7, cap.frames.items[fi]);
    }
    try expect(assembled != null);
    try expectEqualSlices(u8, &payload, assembled.?);

    // Small unfragmented frame fast-paths zero-copy.
    const small: []const u8 = "trail-chat-hi";
    const direct: ?[]const u8 = try reasm.feed(7, small);
    try expect(direct != null);
    try expectEqualStrings(small, direct.?);

    // Truncated or out-of-bounds fragment header fails cleanly with CorruptFragment.
    const bad_short = [_]u8{ p2p_frag_magic, 0, 1, 0 };
    try expectError(error.CorruptFragment, reasm.feed(7, &bad_short));
    const bad_total = [_]u8{ p2p_frag_magic, 0, 1, 0, 0, 0, 99, 0 };
    try expectError(error.CorruptFragment, reasm.feed(7, &bad_total));
}

test "B5.2 coalesced 16-player Channel 0 snapshot and WelcomeState fit wire budgets cleanly" {
    var snap: P2pHostSnapshot = .{
        .seq = 77,
        .world_time_ticks = 18_420,
        .weather_kind = 2,
        .weather_target_kind = 3,
        .weather_transition_t = 0.42,
        .rain_intensity = 0.65,
        .wind_speed = 0.80,
        .wind_angle_rad = 1.25,
        .hiker_count = p2p_max_hikers,
        .body_count = p2p_max_snapshot_bodies,
        .rabbit_count = p2p_max_snapshot_rabbits,
    };
    var hi: usize = 0;
    var hiker_x: f64 = 120.0;
    while (hi < p2p_max_hikers) : ({
        hi += 1;
        hiker_x += 2.5;
    }) {
        snap.hikers[hi] = .{
            .peer_id = @intCast(hi + 1),
            .pose = .{
                .world_pos = .{ hiker_x, -44.0, 38.2 },
                .yaw_rad = 0.4,
                .pitch_rad = -0.1,
                .speed_mps = 3.2,
                .flags = P2pHikerFlags.match_lit | P2pHikerFlags.grounded,
                .held_item_id = 12,
            },
        };
        snap.hikers[hi].pose.setName("Hiker");
    }
    var bi: usize = 0;
    while (bi < p2p_max_snapshot_bodies) : (bi += 1) {
        snap.bodies[bi] = .{
            .body_id = @intCast(100 + bi),
            .kind = 2,
            .world_pos = .{ 120_000.125, -44_000.25, 38.125 },
            .rot = .{ 0.0, 0.0, 0.0, 1.0 },
        };
    }
    var ri: usize = 0;
    while (ri < p2p_max_snapshot_rabbits) : (ri += 1) {
        snap.rabbits[ri] = .{
            .rabbit_id = @intCast(500 + ri),
            .pos = .{ 140.5, -22.25, 39.0 },
            .yaw_rad = 1.1,
            .mode = 1,
        };
    }

    const encoded_snap: []u8 = try snap.encode(testing_allocator);
    defer testing_allocator.free(encoded_snap);
    // Full worst-case 16 hikers + 48 f64 rigid bodies + 16 live rabbits stays well under 4 KiB!
    try expect(encoded_snap.len < 4000);
    const decoded_snap: P2pHostSnapshot = try .decode(encoded_snap);
    try expectEqual(snap.seq, decoded_snap.seq);
    try expectEqual(snap.world_time_ticks, decoded_snap.world_time_ticks);
    try expectEqual(snap.weather_target_kind, decoded_snap.weather_target_kind);
    try expectEqual(@as(usize, p2p_max_hikers), decoded_snap.hiker_count);
    try expectEqual(@as(usize, p2p_max_snapshot_bodies), decoded_snap.body_count);
    try expectEqual(@as(usize, p2p_max_snapshot_rabbits), decoded_snap.rabbit_count);
    try expectEqual(@as(f64, 120_000.125), decoded_snap.bodies[0].world_pos[0]);
    try expectEqual(@as(u32, 515), decoded_snap.rabbits[15].rabbit_id);
    try expectEqualStrings("Hiker", decoded_snap.hikers[15].pose.nameSlice());

    const welcome_bytes: []u8 = try P2pWelcomeState.encode(
        testing_allocator,
        0x5A17_C0B12,
        12345,
        .{ 10.5, 20.5, 42.0 },
        0x8010_0000,
        "CascadeRidge",
        "OFTB-payload",
    );
    defer testing_allocator.free(welcome_bytes);
    const decoded_w: P2pWelcomeState = try .decode(welcome_bytes);
    try expectEqual(@as(u64, 0x5A17_C0B12), decoded_w.world_seed);
    try expectEqualStrings("CascadeRidge", decoded_w.world_name);
    try expectEqualStrings("OFTB-payload", decoded_w.camp);
    try expectEqual(@as(u32, 0x8010_0000), decoded_w.first_number);
    const sync: P2pCampSync = .{ .heard = 41, .camp = decoded_w.camp };
    const sync_bytes: []u8 = try sync.encode(testing_allocator);
    defer testing_allocator.free(sync_bytes);
    const decoded_sync: P2pCampSync = try .decode(sync_bytes);
    try expectEqual(@as(u32, 41), decoded_sync.heard);
    try expectEqualStrings("OFTB-payload", decoded_sync.camp);
}

test "wood that somebody drops lies the same way in the worlds of the others, and a turn that is none is refused" {
    const drop: P2pBackcountryAction = .{
        .kind = .drop_wood,
        .action_number = 7,
        .thing_id = 0x8010_0003,
        .arg_u8 = 2,
        .arg_u32 = 300,
        .pos_f64 = .{ -404.5, 403.25, 17.75 },
        .vec_f32 = .{ 0.5, -0.25, 1.5 },
        .turn_f32 = .{ 0.5, -0.5, 0.5, 0.5 },
    };
    const packet: []u8 = try drop.encode(testing_allocator);
    defer testing_allocator.free(packet);
    try expectEqual(drop, try P2pBackcountryAction.decode(packet));
    var twice: P2pBackcountryAction = drop;
    twice.turn_f32 = .{ 1.0, -1.0, 1.0, 1.0 };
    const bent: []u8 = try twice.encode(testing_allocator);
    defer testing_allocator.free(bent);
    try expectError(error.InvalidEnumTag, P2pBackcountryAction.decode(bent));
    var nowhere: P2pBackcountryAction = drop;
    nowhere.pos_f64[1] = @bitCast(@as(u64, 0x7FF8_0000_0000_0000));
    const lost: []u8 = try nowhere.encode(testing_allocator);
    defer testing_allocator.free(lost);
    try expectError(error.InvalidEnumTag, P2pBackcountryAction.decode(lost));
}

test "an edit goes from player to player as it is, and a chunk from beyond the end of the world is refused" {
    const edit: world_sim.Edit = .{
        .kind = .put,
        .box = .{ .low = .{ -2_000_001, 70, -384 }, .high = .{ -1_999_999, 72, -382 } },
        .block = .{ .typ = 17, .data = 0x8003 },
    };
    const packet: []u8 = try encodeP2pBlockEdit(testing_allocator, edit);
    defer testing_allocator.free(packet);
    try expectEqual(edit, try decodeP2pBlockEdit(packet));
    try expectError(error.UnexpectedEof, decodeP2pBlockEdit(packet[0 .. packet.len - 1]));
    packet[1] = 7;
    try expectError(error.InvalidEnumTag, decodeP2pBlockEdit(packet));

    // A tree that falls takes the same way in every world.
    const fell: world_sim.Edit = .fell(.{ -1210, 1271, 55 }, 13, 4.2);
    const fell_packet: []u8 = try encodeP2pBlockEdit(testing_allocator, fell);
    defer testing_allocator.free(fell_packet);
    const arrived: world_sim.Edit = try decodeP2pBlockEdit(fell_packet);
    try expectEqual(fell, arrived);
    try expect(@abs(arrived.fallYaw() - 4.2) < 0.001);

    const far_out: [2]voxel.ChunkPosition = .{
        .{ .world_x = -world_sim.Edit.farthest, .world_y = 0, .world_z = 0 },
        .{ .world_x = 0, .world_y = 0, .world_z = world_sim.Edit.farthest + voxel.chunk_size },
    };
    const chunk: []u8 = try encodeP2pChunkSync(testing_allocator, far_out[0], "voxels");
    defer testing_allocator.free(chunk);
    try expectEqual(far_out[0], (try decodeP2pChunkSync(chunk)).pos);
    const beyond: []u8 = try encodeP2pChunkSync(testing_allocator, far_out[1], "voxels");
    defer testing_allocator.free(beyond);
    try expectError(error.InvalidEnumTag, decodeP2pChunkSync(beyond));
}

test "whoever joins waits for a server that wakes up, and for a friend who looks elsewhere" {
    var wait: JoinWait = .{};
    try expectEqual(JoinWait.Stage.asks_server, wait.step(1.0, false));
    // It takes a minute until the server is awake, and some seconds until the friend's game answers.
    for (0..60) |_| {
        _ = wait.step(1.0, false);
    }
    try expectEqual(JoinWait.Stage.wakes_server, wait.step(1.0, false));
    for (0..17) |_| {
        try expectEqual(JoinWait.Stage.asks_host, wait.step(1.0, true));
    }
    // The friend has sent the code and waits in the messenger for an answer. The guest does not give up meanwhile.
    for (0..600) |_| {
        _ = wait.step(1.0, true);
    }
    try expectEqual(JoinWait.Stage.host_looks_away, wait.step(1.0, true));

    // A server that never answers is given up.
    var without_server: JoinWait = .{};
    for (0..180) |_| {
        _ = without_server.step(1.0, false);
    }
    try expectEqual(JoinWait.Stage.no_server, without_server.step(1.0, false));
}

test "P2pQuestSync host state and guest fact packets round-trip cleanly" {
    const sample = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const host_pkt: []u8 = try encodeP2pQuestSyncHost(testing_allocator, &sample);
    defer testing_allocator.free(host_pkt);
    const decoded_host: P2pQuestSync = try decodeP2pQuestSync(host_pkt);
    try expectEqualStrings(&sample, decoded_host.host_state);

    const guest_pkt: []u8 = try encodeP2pQuestFactGuest(testing_allocator, 11);
    defer testing_allocator.free(guest_pkt);
    const decoded_guest: P2pQuestSync = try decodeP2pQuestSync(guest_pkt);
    try expectEqual(@as(u8, 11), decoded_guest.guest_fact);
}

test "P2P replication packet codecs round-trip cleanly and reject invalid bounds or quats" {
    // 1. Wrapping sequence order across 2^32 boundary.
    try expect(isNewerSeq(2, 1));
    try expect(!isNewerSeq(1, 2));
    try expect(!isNewerSeq(5, 5));
    try expect(isNewerSeq(0, 0xFFFF_FFFF));
    try expect(isNewerSeq(1, 0xFFFF_FFFF));
    try expect(!isNewerSeq(0xFFFF_FFFF, 0));

    // 2. P2pBlockOverride round-trip and out-of-world rejection.
    const ov: P2pBlockOverride = .{ .pos = .{ -123, 456, 78 }, .block = .{ .typ = 14, .data = 9 } };
    const ov_bytes: []u8 = try ov.encode(testing_allocator);
    defer testing_allocator.free(ov_bytes);
    try expectEqual(ov, try P2pBlockOverride.decode(ov_bytes));
    const bad_ov: P2pBlockOverride = .{ .pos = .{ world_sim.Edit.farthest + 5, 0, 0 }, .block = .air };
    const bad_ov_bytes: []u8 = try bad_ov.encode(testing_allocator);
    defer testing_allocator.free(bad_ov_bytes);
    try expectError(error.InvalidEnumTag, P2pBlockOverride.decode(bad_ov_bytes));

    // 3. P2pThingPoses Channel 0 motion batch.
    var tp: P2pThingPoses = .{ .seq = 42, .count = 2 };
    tp.entries[0] = .{ .thing_id = 10, .place = .{ 1234.5, -567.25, 42.125 }, .turn = .{ 0.0, 0.0, 0.0, 1.0 } };
    tp.entries[1] = .{ .thing_id = 11, .place = .{ 0.0, 1.0, 2.0 }, .turn = .{ 0.5, -0.5, 0.5, 0.5 } };
    const tp_bytes: []u8 = try tp.encode(testing_allocator);
    defer testing_allocator.free(tp_bytes);
    const tp_dec: P2pThingPoses = try .decode(tp_bytes);
    try expectEqual(@as(u32, 42), tp_dec.seq);
    try expectEqual(@as(usize, 2), tp_dec.count);
    try expectEqual(tp.entries[0], tp_dec.entries[0]);
    try expectEqual(tp.entries[1], tp_dec.entries[1]);

    // 4. P2pThingsDelta batch with reset flag, 96-byte records, and removals.
    var rec0: [p2p_thing_wire_bytes]u8 = @splat(0x3A);
    var rec1: [p2p_thing_wire_bytes]u8 = @splat(0x7C);
    rec0[0] = 1;
    rec1[0] = 2;
    const recs = [_][p2p_thing_wire_bytes]u8{ rec0, rec1 };
    const rems = [_]u32{ 99, 100 };
    const td_bytes: []u8 = try P2pThingsDelta.encode(testing_allocator, P2pThingsDelta.flag_reset, &recs, &rems);
    defer testing_allocator.free(td_bytes);
    const td_dec: P2pThingsDelta = try .decode(td_bytes);
    try expectEqual(P2pThingsDelta.flag_reset, td_dec.flags);
    try expectEqual(@as(usize, 2), td_dec.thing_count);
    try expectEqualSlices(u8, &rec0, td_dec.thingRecord(0));
    try expectEqualSlices(u8, &rec1, td_dec.thingRecord(1));
    try expectEqual(@as(usize, 2), td_dec.removed_count);
    try expectEqual(@as(u32, 99), td_dec.removedId(0));
    try expectEqual(@as(u32, 100), td_dec.removedId(1));

    // 5. Rabbits sync & snare action packets.
    const rsync_bytes: []u8 = try encodeP2pRabbitsSync(testing_allocator, "OFTR-payload");
    defer testing_allocator.free(rsync_bytes);
    try expectEqualStrings("OFTR-payload", try decodeP2pRabbitsSync(rsync_bytes));
    const ract: P2pRabbitAction = .{
        .kind = .dismantle_snare,
        .snare_thing_id = 0x8010_0001,
        .spawned_id_0 = 0x8010_0002,
        .spawned_id_1 = 0x8010_0003,
        .pos_f64 = .{ 12.5, -8.25, 33.0 },
        .yaw_f32 = 1.25,
    };
    const ract_bytes: []u8 = try ract.encode(testing_allocator);
    defer testing_allocator.free(ract_bytes);
    try expectEqual(ract, try P2pRabbitAction.decode(ract_bytes));

    // 6. Sign update packet.
    const sig: P2pSignUpdate = .{ .pos = .{ 10, -20, 35 }, .text = "North Ridge | Water 200m" };
    const sig_bytes: []u8 = try sig.encode(testing_allocator);
    defer testing_allocator.free(sig_bytes);
    const sig_dec: P2pSignUpdate = try .decode(sig_bytes);
    try expectEqual(sig.pos, sig_dec.pos);
    try expectEqualStrings(sig.text, sig_dec.text);

    // 7. Dropped procedural tool & take_drop packets + invalid quat rejection.
    const tool: items.ProceduralTool = .{
        .seed = 42,
        .head_item_id = 5,
        .handle_item_id = 6,
        .binding_item_id = 7,
        .damage = 14.5,
        .swing_speed = 1.15,
        .max_durability = 220,
        .durability = 185,
    };
    const drop_pkt: P2pDropBody = .{
        .net_id = 0x8020_0009,
        .is_stone = false,
        .block_type = 0,
        .stack = items.ItemStack.fromTool(tool),
        .drop_tint = .{ 0.8, 0.5, 0.2 },
        .pos_f64 = .{ 55.25, -19.5, 41.0 },
        .vel_f32 = .{ 1.5, -0.5, 2.0 },
        .rot_f32 = .{ 0.0, 0.0, 0.0, 1.0 },
    };
    const drop_bytes: []u8 = try drop_pkt.encode(testing_allocator);
    defer testing_allocator.free(drop_bytes);
    const drop_dec: P2pDropBody = try .decode(drop_bytes);
    try expectEqual(drop_pkt.net_id, drop_dec.net_id);
    try expectEqual(drop_pkt.stack.payload.procedural_tool, drop_dec.stack.payload.procedural_tool);
    try expectEqual(drop_pkt.drop_tint.?, drop_dec.drop_tint.?);

    var bad_drop: P2pDropBody = drop_pkt;
    bad_drop.rot_f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    const bad_drop_bytes: []u8 = try bad_drop.encode(testing_allocator);
    defer testing_allocator.free(bad_drop_bytes);
    try expectError(error.InvalidEnumTag, P2pDropBody.decode(bad_drop_bytes));

    const take_bytes: []u8 = try encodeP2pTakeDrop(testing_allocator, 0x8020_0009);
    defer testing_allocator.free(take_bytes);
    try expectEqual(@as(u32, 0x8020_0009), try decodeP2pTakeDrop(take_bytes));
}
