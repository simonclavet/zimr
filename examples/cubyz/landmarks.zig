//! Places worth a walk (`examples/cubyz/landmarks.zig`): lakes in the woods, the mountains beside them, and the
//! clearings on their shores.
//!
//! The noises of the land (`terrain.zig`) make rolling hills, but neither a lake, whose water has to lie at one height
//! all around, nor a mountain that stands alone. So these are set into the land. The world is a grid of cells a
//! kilometer wide. A cell holds one landmark at most, all of it, and the landmark follows from the world's seed and
//! the cell alone. So whoever asks for a column of blocks finds the one landmark that may reach it: in any chunk, at
//! any level, on any worker.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const zm = @import("zm");
const Vec2 = zm.Vec2;
const _f32 = zm._f32;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const lerp = zm.lerp;
const pi = zm.pi;
const pow = zm.pow;
const sinRad = zm.sinRad;
const smoothStep = zm.smoothStep;
const splat2 = zm.splat2;
const noise = @import("noise.zig");
const stream_chute = @import("stream_chute.zig");
const voxel = @import("voxel.zig");

/// How wide a cell is.
pub const cell_m: f32 = 1000.0;
/// How long the log in a clearing is.
pub const seat_length_m: f32 = 3.7;
/// No landmark reaches farther than this from its own middle, and that lies this far from the cell's sides or farther.
const reach_m: f32 = 335.0;
/// Tells the numbers that make landmarks from those of every noise and every plant.
const landmark_seed: u64 = 0x1A2D_3A4C;

/// The water of a lake looks equally high from near and far only where its height is a whole number of the coarsest
/// voxels.
const water_step_z: i32 = voxel.LodLevel.lod_32.voxelSize();

/// The noises that give a landmark its outlines, as `noise.sampleFbm2D` and `noise.sampleRidged2D` take them.
pub const outline_seed: u64 = 0x0A7E_51DE;
pub const outline_wavelength_m: f32 = 44.0;
pub const outline_octaves: u8 = 2;
pub const ridge_seed: u64 = 0x31D6_E5A1;
pub const ridge_wavelength_m: f32 = 150.0;
pub const ridge_octaves: u8 = 4;

/// What the noises are at one column, from -1 to 1 the first three, from 0 to 1 the last.
pub const Waves = struct {
    hill: f32 = 0.0,
    rough: f32 = 0.0,
    outline: f32 = 0.0,
    ridge: f32 = 0.36,
};

/// What a landmark makes of one column of the land.
pub const Imprint = struct {
    /// From 0 to 1: how much the land lies in the landmark's valley, where it is green and wooded in any country.
    valley: f32 = 0.0,
    /// How far the column lies from the lake's shore, in meters. Below 0 it lies in the lake.
    from_shore_m: f32 = 10_000.0,
    /// From 0 to 1: how much of the mountain's way up lies below the column.
    way_up: f32 = 0.0,
    /// From 0 to 1: how far the woods stay away.
    openness: f32 = 0.0,
    /// From 0 to 1: carved pebble/rock bed of the landmark's flank waterfall & stream chute.
    chute_bed: f32 = 0.0,
    /// From 0 to 1: steep stone rock face of the landmark's waterfall cliff.
    chute_cliff: f32 = 0.0,
};

pub const Landmark = struct {
    /// The middle of all of it.
    middle: Vec2,
    /// Which way the mountain lies from the lake: a vector as long as 1.
    toward_peak: Vec2,
    /// The highest block of the lake's water, chosen by `TerrainGenerator.landmarkIn`. The foot of the mountain lies
    /// little higher.
    water_z: i32 = 0,

    /// The middle of the lake.
    lake: Vec2,
    /// How far its shore lies from there on average, in meters, or 0 where there is no lake.
    lake_radius_m: f32,
    deepest_m: f32,
    /// A small island, or 0 for its radius.
    islet: Vec2,
    islet_radius_m: f32,

    peak: Vec2,
    /// How high the mountain rises over the water, in meters, or 0 where there is no mountain.
    rise_m: f32,
    /// How far its foot lies from the peak.
    foot_radius_m: f32,
    /// A second summit beside the peak: how far its own foot lies from it, and its share of the way up.
    shoulder: Vec2,
    shoulder_radius_m: f32,
    shoulder_share: f32,
    /// `+1.0` or `-1.0` side of the mountain shoulder, also placing the flank waterfall & stream chute.
    shoulder_side: f32 = 1.0,
    /// Deterministic meander phase `[-1, 1]` for the flank stream chute.
    chute_meander: f32 = 0.0,

    /// The middle of the clearing on the shore. The lake lies between it and the mountain.
    clearing: Vec2,
    clearing_radius_m: f32,
    /// The log that lies in the clearing, to sit on with the lake before one's eyes: the end of it that has the lower x
    /// or y, and which of the two it lies along.
    seat: Vec2,
    seat_along_x: bool,

    /// Flank waterfall & rocky canoe-width stream chute populated once `water_z` is attached.
    chute: stream_chute.StreamChute = .{},

    pub fn hasLake(self: *const Landmark) bool {
        return self.lake_radius_m > 0.0;
    }

    pub fn hasMountain(self: *const Landmark) bool {
        return self.rise_m > 0.0;
    }

    /// Assign `water_z` and build the deterministic flank waterfall & stream chute for lake+mountain landmarks.
    pub fn attachWaterLevel(self: *Landmark, water_z: i32) void {
        self.water_z = water_z;
        if (self.hasLake() and self.hasMountain()) {
            self.chute = .initForLandmark(.{
                .lake = self.lake,
                .lake_radius_m = self.lake_radius_m,
                .foot_radius_m = self.foot_radius_m,
                .toward_peak = self.toward_peak,
                .flank_sign = self.shoulder_side,
                .water_m = noise.metersAt(water_z + 1),
                .meander_phase = self.chute_meander,
            });
        } else {
            self.chute = .{};
        }
    }

    /// What it makes of the column at `place`, in meters. `waves` are the noises there.
    pub fn imprintAt(self: *const Landmark, place: Vec2, waves: Waves) Imprint {
        const from_middle_m: f32 = zm.distance(place, self.middle);
        if (from_middle_m >= reach_m) {
            return .{};
        }
        var imprint: Imprint = .{ .valley = 1.0 - smoothStep(reach_m - 90.0, reach_m, from_middle_m) };
        if (self.hasLake()) {
            const from_clearing_m: f32 = zm.distance(place, self.clearing);
            // The shore winds, but not beside the clearing: there the water lies where one expects it.
            const winding: f32 = 0.42 * smoothStep(20.0, 48.0, from_clearing_m);
            const shore_m: f32 = self.lake_radius_m * (1.0 + winding * waves.outline);
            imprint.from_shore_m = zm.distance(place, self.lake) - shore_m;
            const from_edge_m: f32 = from_clearing_m + 4.0 * waves.outline - self.clearing_radius_m;
            imprint.openness = 1.0 - smoothStep(-2.0, 2.0, from_edge_m);
        }
        if (self.hasMountain()) {
            // Its foot runs far out in some places, and not in others.
            const wide: f32 = 1.0 + 0.24 * waves.hill + 0.08 * waves.outline;
            const up_peak: f32 = clamp01(1.0 - zm.distance(place, self.peak) / (self.foot_radius_m * wide));
            const up_shoulder: f32 = clamp01(1.0 - zm.distance(place, self.shoulder) / (self.shoulder_radius_m * wide));
            imprint.way_up = @max(up_peak, self.shoulder_share * up_shoulder);
        }
        if (self.chute.active and imprint.from_shore_m > 0.0) {
            const carve: stream_chute.ColumnCarve = self.chute.columnImprint(place, imprint.from_shore_m);
            imprint.chute_bed = carve.bed_weight;
            imprint.chute_cliff = carve.cliff_weight;
            imprint.openness = @max(imprint.openness, carve.openness);
        }
        return imprint;
    }

    /// How high the ground stands in a column, in meters, where the land without the landmark would stand at
    /// `natural_m`.
    pub fn groundAt(
        self: *const Landmark,
        place: Vec2,
        imprint: Imprint,
        waves: Waves,
        natural_m: f32,
    ) f32 {
        const water_m: f32 = noise.metersAt(self.water_z + 1);
        var ground_m: f32 = natural_m;

        if (imprint.way_up > 0.0) {
            const way_up: f32 = imprint.way_up;
            // Ridges and gullies run down its sides, but neither the peak nor the foot is moved by them.
            const ridge_m: f32 = (waves.ridge - 0.36) * 130.0 * way_up * (1.06 - way_up);
            var rise_m: f32 = @max(self.rise_m * pow(way_up, 1.45) + ridge_m, 0.0);
            // In places hard rock comes out in bands: walls, and ledges between them, higher here and lower there.
            const rocky: f32 = smoothStep(-0.10, 0.34, waves.outline) * smoothStep(0.10, 0.34, way_up);
            rise_m += 2.6 * sinRad(rise_m * 0.42 + 9.0 * waves.hill + 5.0 * waves.ridge) * rocky;
            const foot_m: f32 = water_m + 4.0 + 4.0 * waves.hill + 1.5 * waves.rough;
            ground_m = lerp(natural_m, foot_m, smoothStep(0.0, 0.30, way_up)) + rise_m;
        }

        if (self.hasLake()) {
            const from_shore_m: f32 = imprint.from_shore_m;
            if (from_shore_m > 0.0) {
                // The shore begins level with the water, and rises behind that: one wades out by steps of one block.
                const rim_m: f32 = water_m - 0.15 + 0.25 * smoothStep(0.0, 3.0, from_shore_m);
                const bumps_m: f32 = (1.4 * waves.hill + 0.7 * waves.rough) * smoothStep(3.0, 26.0, from_shore_m);
                const bank_m: f32 = rim_m + 0.055 * from_shore_m + bumps_m;
                ground_m = lerp(bank_m, ground_m, smoothStep(14.0, 84.0, from_shore_m));
                // Whatever the land around does, the water stays in.
                ground_m = lerp(@max(ground_m, rim_m), ground_m, smoothStep(20.0, 60.0, from_shore_m));
                if (self.chute.active) {
                    ground_m = self.chute.carveGround(place, from_shore_m, ground_m);
                }
            } else {
                ground_m = water_m - 0.40 - self.deepest_m * smoothStep(0.0, 26.0, -from_shore_m);
                if (self.islet_radius_m > 0.0) {
                    const from_islet: f32 = zm.distance(place, self.islet) / self.islet_radius_m + 0.25 * waves.rough;
                    ground_m = @max(ground_m, water_m + 1.3 - 1.7 * from_islet * from_islet);
                }
            }
        }
        return ground_m;
    }
};

/// The highest block of a lake's water in land that is `natural_m` high.
pub fn waterLevelIn(natural_m: f32) i32 {
    const steps: i32 = @round(natural_m * voxel.blocks_per_m / _f32(water_step_z));
    return @max(steps, 1) * water_step_z;
}

/// The cell that holds `place`, in meters.
pub fn cellOf(place: Vec2) [2]i32 {
    return .{ @floor(place[0] / cell_m), @floor(place[1] / cell_m) };
}

/// The landmark of a cell, or null where there is none.
pub fn inCell(world_seed: u64, cell_x: i32, cell_y: i32) ?Landmark {
    var rng: noise.SpatialRng = .fromSeed2D(world_seed ^ landmark_seed, cell_x, cell_y);
    const kind_roll: f32 = rng.nextFloat01();
    const has_lake: bool = kind_roll < 0.80;
    const has_mountain: bool = kind_roll < 0.62 or (kind_roll >= 0.80 and kind_roll < 0.93);
    if (!has_lake and !has_mountain) {
        return null;
    }
    const room_m: f32 = 0.5 * cell_m - reach_m;
    const middle: Vec2 = .{
        (_f32(cell_x) + 0.5) * cell_m + room_m * rng.nextFloatSigned(),
        (_f32(cell_y) + 0.5) * cell_m + room_m * rng.nextFloatSigned(),
    };
    // The sun and the moon always stand on the +y side. So the mountain lies more or less toward -y: whoever looks at
    // it across the lake sees its bright side.
    const heading_rad: f32 = -0.5 * pi + 1.25 * rng.nextFloatSigned();
    const toward_peak: Vec2 = .{ cosRad(heading_rad), sinRad(heading_rad) };
    const beside_peak: Vec2 = .{ -toward_peak[1], toward_peak[0] };

    const lake_radius_m: f32 = 44.0 + 16.0 * rng.nextFloat01();
    const deepest_m: f32 = 3.2 + 2.8 * rng.nextFloat01();
    const foot_radius_m: f32 = 150.0 + 30.0 * rng.nextFloat01();
    const rise_m: f32 = 92.0 + 34.0 * rng.nextFloat01();
    const clearing_radius_m: f32 = 16.0 + 4.0 * rng.nextFloat01();
    const islet_side: f32 = rng.nextFloatSigned();
    const islet_radius_m: f32 = 5.5 + 3.0 * rng.nextFloat01();
    const has_islet: bool = rng.nextFloat01() < 0.6;
    const shoulder_side: f32 = if (rng.nextBits(1) == 0) -1.0 else 1.0;
    const shoulder_radius_m: f32 = 88.0 + 18.0 * rng.nextFloat01();
    const shoulder_share: f32 = 0.60 + 0.16 * rng.nextFloat01();
    const seat_side: f32 = if (rng.nextBits(1) == 0) -1.0 else 1.0;
    const chute_meander: f32 = rng.nextFloatSigned();

    // The mountain begins to rise on the far shore. The two together lie around the landmark's middle.
    const to_peak_m: f32 = lake_radius_m + 0.92 * foot_radius_m;
    const lake_at_m: f32 = if (has_mountain) -0.5 * (to_peak_m + 1.15 * foot_radius_m - lake_radius_m - 90.0) else 0.0;
    const lake: Vec2 = middle + toward_peak * splat2(lake_at_m);
    const peak: Vec2 = if (has_lake) lake + toward_peak * splat2(to_peak_m) else middle;
    const islet_at: Vec2 = beside_peak * splat2((if (islet_side < 0.0) @as(f32, -1.0) else 1.0) * 0.42) +
        toward_peak * splat2(0.18 * islet_side);
    const clearing: Vec2 = lake - toward_peak * splat2(lake_radius_m + 15.0);
    // Before whoever stands in the middle, and a little to the side.
    const seat_middle: Vec2 = clearing + toward_peak * splat2(4.6) + beside_peak * splat2(3.4 * seat_side);
    const seat_along_x: bool = @abs(toward_peak[1]) > @abs(toward_peak[0]);
    const along_seat: Vec2 = if (seat_along_x) .{ 1.0, 0.0 } else .{ 0.0, 1.0 };

    return .{
        .middle = middle,
        .toward_peak = toward_peak,
        .lake = lake,
        .lake_radius_m = if (has_lake) lake_radius_m else 0.0,
        .deepest_m = deepest_m,
        .islet = lake + islet_at * splat2(lake_radius_m),
        .islet_radius_m = if (has_lake and has_islet) islet_radius_m else 0.0,
        .peak = peak,
        .rise_m = if (has_mountain) rise_m else 0.0,
        .foot_radius_m = foot_radius_m,
        .shoulder = peak + beside_peak * splat2(80.0 * shoulder_side) - toward_peak * splat2(16.0),
        .shoulder_radius_m = shoulder_radius_m,
        .shoulder_share = shoulder_share,
        .shoulder_side = shoulder_side,
        .chute_meander = chute_meander,
        .clearing = clearing,
        .clearing_radius_m = clearing_radius_m,
        .seat = seat_middle - along_seat * splat2(0.5 * seat_length_m),
        .seat_along_x = seat_along_x,
    };
}
