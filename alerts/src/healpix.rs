/// The HEALPix cell of a right ascension and declination in degrees, in the nested
/// order.
pub fn cell(order: u32, [ra, dec]: [f64; 2]) -> i64 {
    let side = f64::from(1_u32 << order);
    let z = dec.to_radians().sin();
    // In quarters of a turn.
    let turn = ra.rem_euclid(360.0) / 90.0;
    let (face, x, y) = if z.abs() <= 2.0 / 3.0 {
        // Lines that rise and fall across the equator.
        let (a, b) = (side * (0.5 + turn), side * z * 0.75);
        let (up, down) = ((a - b).floor(), (a + b).floor());
        let (i, j) = ((up / side) as i64, (down / side) as i64);
        let face = match i.cmp(&j) {
            std::cmp::Ordering::Equal => i % 4 + 4,
            std::cmp::Ordering::Less => i % 4,
            std::cmp::Ordering::Greater => j % 4 + 8,
        };
        let y = side - 1.0 - up.rem_euclid(side);
        (face, down.rem_euclid(side), y)
    } else {
        let quarter = (turn as i64).min(3);
        let part = turn - quarter as f64;
        // Exact close to a pole.
        let far = if z > 0.0 { 90.0 - dec } else { 90.0 + dec };
        let r = side * 6.0_f64.sqrt() * (far.to_radians() / 2.0).sin();
        let up = (part * r).floor().min(side - 1.0);
        let down = ((1.0 - part) * r).floor().min(side - 1.0);
        if z > 0.0 {
            (quarter, side - 1.0 - down, side - 1.0 - up)
        } else {
            (quarter + 8, up, down)
        }
    };
    let spread = |v: f64| {
        let v = v as i64;
        (0..order).fold(0, |bits, i| bits | (v >> i & 1) << (2 * i))
    };
    face << (2 * order) | spread(x) | spread(y) << 1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// From the cdshealpix crate.
    #[test]
    fn cells_are_those_of_another_library() {
        for (sky, six, nine) in [
            ([150.3, 2.75], 27259, 1744587),
            ([34.9, -4.6], 17690, 1132189),
            ([0.0, 90.0], 4095, 262143),
            ([359.99, -89.9], 45056, 2883585),
            ([268.5, -28.9], 28823, 1844729),
            ([180.0, 41.810314895778596], 10922, 699050),
            ([10.0, 66.0], 3749, 239946),
            ([275.1, -66.2], 45737, 2927198),
        ] {
            assert_eq!((cell(6, sky), cell(9, sky)), (six, nine), "{sky:?}");
        }
    }
}
