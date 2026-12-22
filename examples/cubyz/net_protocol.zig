//! Zero-global multiplayer protocol and cryptographic authentication for the Cubyz zimr port.
//!
//! Replaces Cubyz's global `key_collection.storage`, `clientReceiveList[256]`, and `libressl`/UDP
//! globals with flat, explicit structs built directly on `zimr`'s clean-room `net_core` primitives
//! (`SecureChannel`, `LocalChannelPair`, `UdpSocket`, `WebSocketServer`) and `std.crypto`.
//!
//! Handshake overview:
//!   1. Cleartext `handshake_hello` exchange: both peers exchange ephemeral X25519 public keys and
//!      derive directional `ChaCha20Poly1305` keys plus a canonical 32-byte SHA-256 `transcriptHash`.
//!   2. Encrypted `handshake_auth` (client -> server): client sends its username, chosen signature
//!      algorithm (`ed25519`, `ecdsa_p256_sha256`, or post-quantum `mldsa44`), public key, and a
//!      signature over `transcriptHash`, binding identity to this exact encrypted channel.
//!   3. Encrypted `handshake_welcome` (server -> client): server assigns `player_id`, world seed,
//!      and initial spawn coordinates. All subsequent gameplay packets flow over `SecureChannel`.

const std = @import("std");
const cubyz_opts = @import("cubyz_opts");
const net_core = if (cubyz_opts.enable_client) @import("zimr").net else @import("net_core");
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

pub const protocol_version: u32 = 1;
pub const max_packet_payload_bytes: usize = 512 * 1024;
pub const max_player_name_bytes: usize = 48;

/// Signature algorithms supported for player account identity, matching Cubyz's three-key model
/// so servers can migrate smoothly if one algorithm is ever deprecated.
pub const AccountKeyType = enum(u8) {
    ed25519 = 0,
    ecdsa_p256_sha256 = 1,
    mldsa44 = 2,

    pub fn publicKeyEncodedLength(self: AccountKeyType) usize {
        return switch (self) {
            .ed25519 => Ed25519.PublicKey.encoded_length,
            .ecdsa_p256_sha256 => EcdsaP256Sha256.PublicKey.uncompressed_sec1_encoded_length,
            .mldsa44 => MLDSA44.PublicKey.encoded_length,
        };
    }

    pub fn signatureEncodedLength(self: AccountKeyType) usize {
        return switch (self) {
            .ed25519 => Ed25519.Signature.encoded_length,
            .ecdsa_p256_sha256 => EcdsaP256Sha256.Signature.encoded_length,
            .mldsa44 => MLDSA44.Signature.encoded_length,
        };
    }
};

/// Decoded public key of any supported account signature algorithm.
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

/// Explicit, zero-global owner of a player's three deterministic signing key pairs derived from
/// an account phrase using Cubyz's salted 2,048-round SHA-512 key derivation function.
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

    fn deriveSeed32(
        allocator: Allocator,
        account_phrase: []const u8,
        salt: []const u8,
    ) Allocator.Error![32]u8 {
        const salted: []u8 = try allocator.alloc(u8, account_phrase.len + salt.len);
        defer {
            std.crypto.secureZero(u8, salted);
            allocator.free(salted);
        }
        @memcpy(salted[0..account_phrase.len], account_phrase);
        @memcpy(salted[account_phrase.len..], salt);

        var digest: [64]u8 = undefined;
        defer std.crypto.secureZero(u8, &digest);
        Sha512.hash(salted, &digest, .{});

        var round: usize = 1;
        while (round < kdf_rounds) : (round += 1) {
            var next_digest: [64]u8 = undefined;
            Sha512.hash(&digest, &next_digest, .{});
            digest = next_digest;
        }
        return digest[0..32].*;
    }

    pub fn initFromAccountPhrase(allocator: Allocator, account_phrase: []const u8) DeriveError!AccountKeyRing {
        var ed_seed: [32]u8 = try deriveSeed32(allocator, account_phrase, ed25519_salt);
        defer std.crypto.secureZero(u8, &ed_seed);
        var ec_seed: [32]u8 = try deriveSeed32(allocator, account_phrase, ecdsa_salt);
        defer std.crypto.secureZero(u8, &ec_seed);
        var pq_seed: [32]u8 = try deriveSeed32(allocator, account_phrase, mldsa_salt);
        defer std.crypto.secureZero(u8, &pq_seed);

        const ed_pair: Ed25519.KeyPair = Ed25519.KeyPair.generateDeterministic(ed_seed) catch
            return error.KeyDerivationFailed;
        const ec_pair: EcdsaP256Sha256.KeyPair = EcdsaP256Sha256.KeyPair.generateDeterministic(ec_seed) catch
            return error.KeyDerivationFailed;
        const pq_pair: MLDSA44.KeyPair = MLDSA44.KeyPair.generateDeterministic(pq_seed) catch
            return error.KeyDerivationFailed;

        return .{
            .ed25519 = ed_pair,
            .ecdsa_p256_sha256 = ec_pair,
            .mldsa44 = pq_pair,
        };
    }

    pub fn deinit(self: *AccountKeyRing) void {
        std.crypto.secureZero(u8, asBytes(self));
    }

    pub fn publicKey(self: *const AccountKeyRing, key_type: AccountKeyType) AccountPublicKey {
        return switch (key_type) {
            .ed25519 => .{ .ed25519 = self.ed25519.public_key },
            .ecdsa_p256_sha256 => .{ .ecdsa_p256_sha256 = self.ecdsa_p256_sha256.public_key },
            .mldsa44 => .{ .mldsa44 = self.mldsa44.public_key },
        };
    }

    /// Sign `message` with `key_type` and write the encoded signature bytes into `out_buffer`.
    /// Passing `noise_opt = null` produces deterministic signatures (ideal for reproducible tests).
    pub fn signMessage(
        self: *const AccountKeyRing,
        key_type: AccountKeyType,
        message: []const u8,
        noise_opt: ?[32]u8,
        out_buffer: []u8,
    ) error{ BufferTooSmall, SigningFailed }![]u8 {
        const needed: usize = key_type.signatureEncodedLength();
        if (out_buffer.len < needed) {
            return error.BufferTooSmall;
        }
        switch (key_type) {
            .ed25519 => {
                const sig: Ed25519.Signature = self.ed25519.sign(message, noise_opt) catch
                    return error.SigningFailed;
                const encoded: [Ed25519.Signature.encoded_length]u8 = sig.toBytes();
                @memcpy(out_buffer[0..encoded.len], &encoded);
            },
            .ecdsa_p256_sha256 => {
                const sig: EcdsaP256Sha256.Signature = self.ecdsa_p256_sha256.sign(message, noise_opt) catch
                    return error.SigningFailed;
                const encoded: [EcdsaP256Sha256.Signature.encoded_length]u8 = sig.toBytes();
                @memcpy(out_buffer[0..encoded.len], &encoded);
            },
            .mldsa44 => {
                const sig: MLDSA44.Signature = self.mldsa44.sign(message, noise_opt) catch
                    return error.SigningFailed;
                const encoded: [MLDSA44.Signature.encoded_length]u8 = sig.toBytes();
                @memcpy(out_buffer[0..encoded.len], &encoded);
            },
        }
        return out_buffer[0..needed];
    }
};

/// Flat enum of every wire packet kind. Replaces Cubyz's runtime-registered 256-slot global table.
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

/// Simple little-endian binary writer backed by an explicit `ArrayList(u8)`.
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

    pub fn writeLenPrefixedBytes(
        self: *BinaryWriter,
        allocator: Allocator,
        data: []const u8,
    ) Allocator.Error!void {
        const len_u32: u32 = @intCast(data.len);
        try self.writeLeInt(allocator, u32, len_u32);
        try self.bytes.appendSlice(allocator, data);
    }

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

/// Bounds-checked little-endian binary reader over an immutable byte slice.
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

    pub fn readChunkPos(self: *BinaryReader) ReadError!voxel.ChunkPosition {
        const wx: i32 = try self.readLeInt(i32);
        const wy: i32 = try self.readLeInt(i32);
        const wz: i32 = try self.readLeInt(i32);
        const raw_voxel_size: u32 = try self.readLeInt(u32);
        const valid_voxel_size: bool = raw_voxel_size >= 1 and raw_voxel_size <= 32 and
            (raw_voxel_size & (raw_voxel_size - 1)) == 0;
        if (!valid_voxel_size) {
            return error.InvalidEnumTag;
        }
        return .{ .world_x = wx, .world_y = wy, .world_z = wz, .voxel_size = @intCast(raw_voxel_size) };
    }
};

pub const HandshakeState = enum(u8) {
    awaiting_hello = 0,
    awaiting_auth = 1,
    awaiting_welcome = 2,
    authenticated = 3,
    disconnected = 4,
};

pub const DecodedPacket = struct {
    protocol_id: ProtocolId,
    payload: []u8,

    pub fn deinit(self: DecodedPacket, allocator: Allocator) void {
        allocator.free(self.payload);
    }
};

pub const WelcomeInfo = struct {
    player_id: u32,
    world_seed: u64,
    spawn_pos: [3]f64,
    server_tick: u64,
};

pub const ChunkDataPacket = struct {
    pos: voxel.ChunkPosition,
    compressed_voxels: []const u8,
};

pub const BlockUpdatePacket = struct {
    world_pos: [3]i32,
    block: voxel.Block,
};

pub const ChatPacket = struct {
    sender_id: u32,
    message: []const u8,
};

/// Per-connection encrypted and authenticated protocol state. Owned explicitly by the caller
/// (client or server peer list) with zero global state.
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
    } || BinaryReader.ReadError || AccountPublicKey.DecodeError || AccountPublicKey.VerifyError || Allocator.Error;

    pub fn init(role: net_core.SecureChannel.Role, ephemeral_secret_seed: [32]u8) AuthenticatedSession {
        return .{
            .role = role,
            .state = .awaiting_hello,
            .channel = net_core.SecureChannel.init(role, ephemeral_secret_seed),
        };
    }

    pub fn peerName(self: *const AuthenticatedSession) []const u8 {
        return self.peer_name_buf[0..self.peer_name_len];
    }

    /// Build the cleartext `handshake_hello` frame containing protocol version, sender role, and
    /// our ephemeral X25519 public key.
    pub fn buildHelloFrame(self: *AuthenticatedSession, allocator: Allocator) Allocator.Error![]u8 {
        var writer: BinaryWriter = .{};
        errdefer writer.deinit(allocator);
        try writer.writeU8(allocator, @backingInt(ProtocolId.handshake_hello));
        try writer.writeLeInt(allocator, u32, protocol_version);
        try writer.writeU8(allocator, @backingInt(self.role));
        try writer.writeSlice(allocator, &self.channel.local_public_key);
        const frame: []u8 = try writer.bytes.toOwnedSlice(allocator);
        self.bytes_sent += frame.len;
        self.packets_sent += 1;
        return frame;
    }

    /// Consume the peer's cleartext `handshake_hello` frame and complete X25519 key derivation.
    pub fn processHelloFrame(self: *AuthenticatedSession, frame: []const u8) ProtocolError!void {
        if (self.state != .awaiting_hello) {
            return error.WrongHandshakeState;
        }
        var reader: BinaryReader = .init(frame);
        const proto: ProtocolId = try reader.readEnum(ProtocolId);
        if (proto != .handshake_hello) {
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
        const pk_slice: []const u8 = try reader.readSlice(32);
        const peer_pk: [32]u8 = pk_slice[0..32].*;
        self.channel.completeHandshake(peer_pk) catch return error.CryptoError;

        self.bytes_received += frame.len;
        self.packets_received += 1;
        self.state = switch (self.role) {
            .client => .awaiting_welcome,
            .server => .awaiting_auth,
        };
    }

    /// Seal an arbitrary `(protocol_id, payload)` pair inside an authenticated `ChaCha20Poly1305` frame.
    pub fn sealPacket(
        self: *AuthenticatedSession,
        allocator: Allocator,
        protocol_id: ProtocolId,
        payload: []const u8,
    ) ProtocolError![]u8 {
        if (!self.channel.handshake_complete) {
            return error.HandshakeNotComplete;
        }
        const plaintext: []u8 = try allocator.alloc(u8, 1 + payload.len);
        defer allocator.free(plaintext);
        plaintext[0] = @backingInt(protocol_id);
        @memcpy(plaintext[1..], payload);

        const out_frame: []u8 = try allocator.alloc(u8, plaintext.len + net_core.SecureChannel.frame_overhead);
        errdefer allocator.free(out_frame);
        const sealed: []const u8 = self.channel.sealFrame(plaintext, out_frame) catch return error.CryptoError;
        self.bytes_sent += sealed.len;
        self.packets_sent += 1;
        return out_frame;
    }

    /// Open an authenticated `ChaCha20Poly1305` frame and return its owned `(protocol_id, payload)`.
    pub fn openPacket(
        self: *AuthenticatedSession,
        allocator: Allocator,
        frame: []const u8,
    ) ProtocolError!DecodedPacket {
        if (!self.channel.handshake_complete) {
            return error.HandshakeNotComplete;
        }
        if (frame.len < net_core.SecureChannel.frame_overhead + 1) {
            return error.EmptyPacket;
        }
        const max_plain_len: usize = frame.len - net_core.SecureChannel.frame_overhead;
        const plain_buf: []u8 = try allocator.alloc(u8, max_plain_len);
        defer allocator.free(plain_buf);

        const opened: []const u8 = self.channel.openFrame(frame, plain_buf) catch return error.CryptoError;
        if (opened.len == 0) {
            return error.EmptyPacket;
        }
        const proto: ProtocolId = fromInt(ProtocolId, opened[0]) orelse return error.UnknownProtocolId;
        const payload_copy: []u8 = try allocator.dupe(u8, opened[1..]);

        self.bytes_received += frame.len;
        self.packets_received += 1;
        return .{ .protocol_id = proto, .payload = payload_copy };
    }

    /// Client step: build encrypted `handshake_auth` signing `SecureChannel.transcriptHash()`.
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
        const transcript: [32]u8 = self.channel.transcriptHash() orelse return error.HandshakeNotComplete;

        var pk_buf: [MLDSA44.PublicKey.encoded_length]u8 = undefined;
        const pk_bytes: []u8 = key_ring.publicKey(key_type).encodeBytes(&pk_buf) catch return error.CryptoError;

        var sig_buf: [MLDSA44.Signature.encoded_length]u8 = undefined;
        const sig_bytes: []u8 = key_ring.signMessage(key_type, &transcript, signing_noise, &sig_buf) catch
            return error.CryptoError;

        var writer: BinaryWriter = .{};
        defer writer.deinit(allocator);
        try writer.writeLenPrefixedBytes(allocator, player_name);
        try writer.writeU8(allocator, @backingInt(key_type));
        try writer.writeLenPrefixedBytes(allocator, pk_bytes);
        try writer.writeLenPrefixedBytes(allocator, sig_bytes);

        return self.sealPacket(allocator, .handshake_auth, writer.bytes.items);
    }

    /// Server step: verify encrypted `handshake_auth` signature against `transcriptHash()`,
    /// register the player in `world`, and return the encrypted `handshake_welcome` frame.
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
        const pk_bytes: []const u8 = try reader.readLenPrefixedBytes(MLDSA44.PublicKey.encoded_length);
        const sig_bytes: []const u8 = try reader.readLenPrefixedBytes(MLDSA44.Signature.encoded_length);

        const decoded_pk: AccountPublicKey = try .decodeBytes(key_type, pk_bytes);
        const transcript: [32]u8 = self.channel.transcriptHash() orelse return error.HandshakeNotComplete;
        try decoded_pk.verifySignature(&transcript, sig_bytes);

        const player: *world_sim.PlayerRecord = try world.addPlayer(name_slice);
        @memcpy(self.peer_name_buf[0..name_slice.len], name_slice);
        self.peer_name_len = @intCast(name_slice.len);
        self.peer_player_id = player.id;
        self.peer_key_type = key_type;
        self.state = .authenticated;

        var writer: BinaryWriter = .{};
        defer writer.deinit(allocator);
        try writer.writeLeInt(allocator, u32, player.id);
        try writer.writeLeInt(allocator, u64, world.world_seed);
        try writer.writeF64(allocator, player.position[0]);
        try writer.writeF64(allocator, player.position[1]);
        try writer.writeF64(allocator, player.position[2]);
        try writer.writeLeInt(allocator, u64, world.tick_count);
        return self.sealPacket(allocator, .handshake_welcome, writer.bytes.items);
    }

    /// Client step: consume encrypted `handshake_welcome` and transition to `.authenticated`.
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
        const info: WelcomeInfo = .{
            .player_id = try reader.readLeInt(u32),
            .world_seed = try reader.readLeInt(u64),
            .spawn_pos = .{
                try reader.readF64(),
                try reader.readF64(),
                try reader.readF64(),
            },
            .server_tick = try reader.readLeInt(u64),
        };
        self.peer_player_id = info.player_id;
        self.state = .authenticated;
        return info;
    }

    pub fn buildChunkRequestFrame(
        self: *AuthenticatedSession,
        allocator: Allocator,
        pos: voxel.ChunkPosition,
    ) ProtocolError![]u8 {
        var writer: BinaryWriter = .{};
        defer writer.deinit(allocator);
        try writer.writeChunkPos(allocator, pos);
        return self.sealPacket(allocator, .chunk_request, writer.bytes.items);
    }

    pub fn buildBlockUpdateFrame(
        self: *AuthenticatedSession,
        allocator: Allocator,
        world_pos: [3]i32,
        block: voxel.Block,
    ) ProtocolError![]u8 {
        var writer: BinaryWriter = .{};
        defer writer.deinit(allocator);
        try writer.writeLeInt(allocator, i32, world_pos[0]);
        try writer.writeLeInt(allocator, i32, world_pos[1]);
        try writer.writeLeInt(allocator, i32, world_pos[2]);
        try writer.writeLeInt(allocator, u32, @bitCast(block));
        return self.sealPacket(allocator, .block_update, writer.bytes.items);
    }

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

    pub fn buildPlayerStateFrame(
        self: *AuthenticatedSession,
        allocator: Allocator,
        world_pos: [3]f64,
    ) ProtocolError![]u8 {
        var writer: BinaryWriter = .{};
        defer writer.deinit(allocator);
        try writer.writeF64(allocator, world_pos[0]);
        try writer.writeF64(allocator, world_pos[1]);
        try writer.writeF64(allocator, world_pos[2]);
        return self.sealPacket(allocator, .player_state, writer.bytes.items);
    }

    pub fn buildDisconnectFrame(
        self: *AuthenticatedSession,
        allocator: Allocator,
    ) ProtocolError![]u8 {
        return self.sealPacket(allocator, .disconnect, &.{});
    }

    pub fn decodeChunkDataPayload(payload: []const u8) BinaryReader.ReadError!ChunkDataPacket {
        var reader: BinaryReader = .init(payload);
        const pos: voxel.ChunkPosition = try reader.readChunkPos();
        const compressed: []const u8 = try reader.readLenPrefixedBytes(max_packet_payload_bytes);
        return .{ .pos = pos, .compressed_voxels = compressed };
    }

    pub fn decodeBlockUpdatePayload(payload: []const u8) BinaryReader.ReadError!BlockUpdatePacket {
        var reader: BinaryReader = .init(payload);
        const wx: i32 = try reader.readLeInt(i32);
        const wy: i32 = try reader.readLeInt(i32);
        const wz: i32 = try reader.readLeInt(i32);
        const raw_block: u32 = try reader.readLeInt(u32);
        return .{ .world_pos = .{ wx, wy, wz }, .block = @bitCast(raw_block) };
    }

    pub fn decodeChatPayload(payload: []const u8) BinaryReader.ReadError!ChatPacket {
        var reader: BinaryReader = .init(payload);
        const sender_id: u32 = try reader.readLeInt(u32);
        const msg: []const u8 = try reader.readLenPrefixedBytes(4096);
        return .{ .sender_id = sender_id, .message = msg };
    }
};

/// Server-side dispatch for an authenticated client packet. Appends zero or more encrypted reply
/// frames (caller owns every slice) into `out_replies`.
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
            const pos: voxel.ChunkPosition = try reader.readChunkPos();
            const chunk_ptr: *voxel.Chunk = try world.getOrGenerateChunk(vfs, pos);
            const compressed: []u8 = try chunk_ptr.voxels.serializeCompressed(allocator);
            defer allocator.free(compressed);

            var writer: BinaryWriter = .{};
            defer writer.deinit(allocator);
            try writer.writeChunkPos(allocator, pos);
            try writer.writeLenPrefixedBytes(allocator, compressed);
            const reply: []u8 = try session.sealPacket(allocator, .chunk_data, writer.bytes.items);
            try out_replies.append(allocator, reply);
        },
        .block_update => {
            const upd: BlockUpdatePacket = try AuthenticatedSession.decodeBlockUpdatePayload(packet.payload);
            try world.setBlock(vfs, upd.world_pos[0], upd.world_pos[1], upd.world_pos[2], upd.block);
            const confirmed: voxel.Block = world.getLoadedBlock(
                upd.world_pos[0],
                upd.world_pos[1],
                upd.world_pos[2],
            ) orelse upd.block;
            const reply: []u8 = try session.buildBlockUpdateFrame(allocator, upd.world_pos, confirmed);
            try out_replies.append(allocator, reply);
        },
        .player_state => {
            var reader: BinaryReader = .init(packet.payload);
            const px: f64 = try reader.readF64();
            const py: f64 = try reader.readF64();
            const pz: f64 = try reader.readF64();
            for (world.players.items) |*player| {
                if (player.id == session.peer_player_id) {
                    player.position = .{ px, py, pz };
                    break;
                }
            }
        },
        .chat_message => {
            const chat: ChatPacket = try AuthenticatedSession.decodeChatPayload(packet.payload);
            const is_slash_command: bool = chat.message.len > 0 and chat.message[0] == '/';
            if (is_slash_command) {
                var player_index: usize = 0;
                for (world.players.items, 0..) |player, idx| {
                    if (player.id == session.peer_player_id) {
                        player_index = idx;
                        break;
                    }
                }
                var reply_buf: [256]u8 = undefined;
                const reply_text: []const u8 = world.executeCommand(player_index, chat.message, &reply_buf);
                const reply: []u8 = try session.buildChatFrame(allocator, 0, reply_text);
                try out_replies.append(allocator, reply);
            } else {
                const echo: []u8 = try session.buildChatFrame(allocator, session.peer_player_id, chat.message);
                try out_replies.append(allocator, echo);
            }
        },
        .keepalive => {
            const reply: []u8 = try session.sealPacket(allocator, .keepalive, packet.payload);
            try out_replies.append(allocator, reply);
        },
        .disconnect => {
            session.state = .disconnected;
        },
        .handshake_hello, .handshake_auth, .handshake_welcome, .chunk_data, .item_drop_sync => {
            return error.WrongHandshakeState;
        },
    }
}

/// Summary returned when a live `WebSocketPeer` session disconnects cleanly.
pub const PeerSessionSummary = struct {
    player_id: u32 = 0,
    packets_received: u64 = 0,
    packets_sent: u64 = 0,
    bytes_received: u64 = 0,
    bytes_sent: u64 = 0,
};

/// Serve one accepted binary WebSocket peer (`WebGPU` browser or native client) through the
/// complete X25519 + ChaCha20-Poly1305 + Ed25519/ECDSA/MLDSA44 handshake and gameplay loop.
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

    // Step 1: Receive client's cleartext `handshake_hello`, reply with server's `handshake_hello`.
    const hello_msg: net_core.WebSocketPeer.ReceivedMessage = try peer.readMessage(io, recv_buf);
    if (hello_msg.kind == .closed) {
        return .{};
    }
    try session.processHelloFrame(hello_msg.payload);
    const server_hello: []u8 = try session.buildHelloFrame(allocator);
    defer allocator.free(server_hello);
    try peer.writeBinary(io, server_hello);

    // Step 2: Receive encrypted `handshake_auth`, verify transcript signature, send `handshake_welcome`.
    const auth_msg: net_core.WebSocketPeer.ReceivedMessage = try peer.readMessage(io, recv_buf);
    if (auth_msg.kind == .closed) {
        return .{};
    }
    const welcome_frame: []u8 = try session.processClientAuthAndBuildWelcome(allocator, auth_msg.payload, world);
    defer allocator.free(welcome_frame);
    try peer.writeBinary(io, welcome_frame);

    // Step 3: Continuous encrypted binary WebSocket gameplay loop.
    var replies: ArrayList([]u8) = .empty;
    defer {
        for (replies.items) |buf| {
            allocator.free(buf);
        }
        replies.deinit(allocator);
    }

    while (session.state == .authenticated) {
        const msg: net_core.WebSocketPeer.ReceivedMessage = peer.readMessage(io, recv_buf) catch break;
        if (msg.kind == .closed) {
            break;
        }
        if (msg.payload.len == 0) {
            continue;
        }
        try handleServerGameplayFrame(allocator, &session, world, vfs, msg.payload, &replies);
        for (replies.items) |reply| {
            try peer.writeBinary(io, reply);
            allocator.free(reply);
        }
        replies.clearRetainingCapacity();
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
    const items = @import("items.zig");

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

    // 4. Client edits a block and runs `/stats` over the same encrypted session.
    const placed_block: voxel.Block = .{ .typ = blocks.built_ins.oak_planks, .data = 0 };
    const edit_frame: []u8 = try client_session.buildBlockUpdateFrame(allocator, .{ 4, 5, 20 }, placed_block);
    defer allocator.free(edit_frame);
    const edit_reply_idx: usize = replies.items.len;
    try handleServerGameplayFrame(allocator, &server_session, &world, &vfs, edit_frame, &replies);
    try expectEqual(placed_block, world.getLoadedBlock(4, 5, 20).?);
    const edit_confirm_pkt: DecodedPacket = try client_session.openPacket(allocator, replies.items[edit_reply_idx]);
    defer edit_confirm_pkt.deinit(allocator);
    try expectEqual(ProtocolId.block_update, edit_confirm_pkt.protocol_id);
    const confirmed_edit: BlockUpdatePacket = try AuthenticatedSession.decodeBlockUpdatePayload(
        edit_confirm_pkt.payload,
    );
    try expectEqual(placed_block, confirmed_edit.block);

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
    const items = @import("items.zig");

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
    const items = @import("items.zig");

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

    const placed: voxel.Block = .{ .typ = blocks.built_ins.torch, .data = 0 };
    const edit_frame: []u8 = try client_session.buildBlockUpdateFrame(allocator, .{ 2, 3, 24 }, placed);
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
