//! Fixed random choices of places.

/// Whether a place is among the about `most` that are chosen of `of` places. That depends on
/// the place and hardly on the others, so that one more or less of them changes no more than
/// a few of the chosen, and what is measured with them.
pub fn chosen(at: (usize, usize), most: usize, of: usize) -> bool {
    // The last steps of splitmix64.
    let mut z = ((at.0 as u64) << 32 | at.1 as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    of <= most || ((z >> 32) * of as u64) >> 32 < most as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_place_less_changes_few_of_the_chosen() {
        const MOST: usize = 5000;
        let all: Vec<(usize, usize)> = (0..90_000).map(|i| (i / 300, i % 300)).collect();
        let pick = |of: &[(usize, usize)]| -> Vec<(usize, usize)> {
            let some = of.iter().copied();
            some.filter(|&p| chosen(p, MOST, of.len())).collect()
        };
        let (with, without) = (pick(&all), pick(&all[1..]));
        assert!(with.len().abs_diff(MOST) < 300, "{}", with.len());
        let other = without.iter().filter(|p| !with.contains(p)).count();
        assert!(other < 5, "{other}");
        let low = with.iter().filter(|p| p.0 < 150).count();
        assert!((low * 2).abs_diff(with.len()) < 300, "{low}");
        assert_eq!(pick(&all[..100]).len(), 100);
    }
}
