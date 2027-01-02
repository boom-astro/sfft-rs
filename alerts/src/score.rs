use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{Candidate, Cutouts, Error, FEATURES, Network, Telescope};

/// How much lower the logarithm of the odds is for what can be a cosmic ray.
const RAY: f64 = 8.0;

/// Decision trees that tell real detections from others by their features, and a network
/// that looks at the cutouts of those that the trees find likely.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    /// The score from which on a detection is taken to be real.
    pub threshold: f64,
    pub features: Vec<String>,
    /// The logarithm of the odds before any tree.
    base: f64,
    trees: Vec<Tree>,
    /// The part of the network in the logarithm of the odds.
    #[serde(default)]
    share: f64,
    /// The least score of what looks like a comet, as the model was trained on stars only.
    #[serde(default)]
    comets: f64,
    #[serde(skip)]
    network: Option<Network>,
}

/// The nodes of a tree, the first one at its root.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Tree {
    /// What feature to compare; negative at a leaf.
    feature: Vec<i32>,
    /// Smaller values go left. At a leaf, what it adds.
    value: Vec<f32>,
    left: Vec<u32>,
    right: Vec<u32>,
    /// Where missing values go.
    missing_left: Vec<bool>,
}

impl Model {
    /// The one for the images of a telescope.
    pub fn of(telescope: Telescope) -> Result<Model, Error> {
        let (trees, network): (&[u8], &[u8]) = match telescope {
            Telescope::Roman => (
                include_bytes!("../model/roman.json"),
                include_bytes!("../model/roman.net"),
            ),
            Telescope::Jwst => (
                include_bytes!("../model/jwst.json"),
                include_bytes!("../model/jwst.net"),
            ),
            Telescope::Ztf => (
                include_bytes!("../model/ztf.json"),
                include_bytes!("../model/ztf.net"),
            ),
            Telescope::Decam => (
                include_bytes!("../model/decam.json"),
                include_bytes!("../model/decam.net"),
            ),
        };
        Ok(Model {
            network: Some(Network::parse(network)?),
            ..Self::parse(trees)?
        })
    }

    /// The network is in a file beside that of the trees, with the ending `net`.
    pub fn open(path: &Path) -> Result<Model, Error> {
        let mut model = Self::parse(&std::fs::read(path)?)?;
        if model.share > 0.0 {
            let network = std::fs::read(path.with_extension("net"))?;
            model.network = Some(Network::parse(&network)?);
        }
        Ok(model)
    }

    fn parse(json: &[u8]) -> Result<Model, Error> {
        let model: Model = serde_json::from_slice(json)?;
        let bad = |why: &str| Error::Input(format!("the model {} {why}", model.name));
        if model.features != FEATURES {
            return Err(bad("is for other features"));
        }
        let whole = |tree: &Tree| {
            let n = tree.feature.len();
            let lengths = [tree.value.len(), tree.left.len(), tree.right.len()];
            let leads_on = |(i, feature): (usize, &i32)| {
                let after = |to: u32| to as usize > i && (to as usize) < n;
                *feature < 0
                    || (*feature as usize) < FEATURES.len()
                        && after(tree.left[i])
                        && after(tree.right[i])
            };
            n > 0
                && lengths.iter().all(|len| *len == n)
                && tree.missing_left.len() == n
                && tree.feature.iter().enumerate().all(leads_on)
        };
        if !model.trees.iter().all(whole) {
            return Err(bad("has a broken tree"));
        }
        Ok(model)
    }

    /// How likely a detection is to be real, from 0 to 1. Where the image does not tell
    /// which pixels cosmic rays hit, anything but the change of a star must be far more likely.
    /// Without cutouts, only the trees tell. `noise` is that of a pixel.
    pub fn score(
        &self,
        candidate: &Candidate,
        cutouts: &Cutouts,
        noise: f64,
        rays_marked: bool,
    ) -> f64 {
        let mut odds = self.odds(&candidate.features);
        if let Some(network) = &self.network
            && let Some(seen) = network.odds(&candidate.features, cutouts, noise)
        {
            odds += self.share * (seen - odds);
        }
        let score = if rays_marked || is_of_a_star(candidate) {
            chance(odds)
        } else {
            chance(odds - RAY)
        };
        if self.comets > score && is_like_a_comet(candidate) {
            self.comets
        } else {
            score
        }
    }

    /// The logarithm of the odds that a detection is real.
    fn odds(&self, features: &[f32]) -> f64 {
        let leaf = |tree: &Tree| {
            let mut i = 0;
            while let Ok(feature) = usize::try_from(tree.feature[i]) {
                let v = features.get(feature).copied().unwrap_or(f32::NAN);
                let left = if v.is_nan() {
                    tree.missing_left[i]
                } else {
                    v < tree.value[i]
                };
                i = if left { tree.left[i] } else { tree.right[i] } as usize;
            }
            f64::from(tree.value[i])
        };
        self.base + self.trees.iter().map(leaf).sum::<f64>()
    }
}

fn chance(odds: f64) -> f64 {
    1.0 / (1.0 + (-odds).exp())
}

/// Whether a source looks like a star and the references have one there, which did not
/// just vanish: that is what a cosmic ray in a reference does.
fn is_of_a_star(candidate: &Candidate) -> bool {
    let snr = candidate.flux / candidate.error;
    let before = candidate.reference.map_or(0.0, |[flux, _]| flux);
    let least = if candidate.flux > 0.0 { 0.5 } else { 1.2 };
    candidate.chi2 < 3.0 + 0.005 * snr * snr && before > least * candidate.flux.abs()
}

/// Whether new light is round but wider than a star, where the references have none.
fn is_like_a_comet(candidate: &Candidate) -> bool {
    let within = |name, [low, high]: [f64; 2]| {
        let value = candidate.feature(name);
        value.is_some_and(|value| (low..high).contains(&value))
    };
    candidate.flux > 0.0
        && within("snr", [10.0, f64::INFINITY])
        && within("misfit", [0.25, 0.9])
        && within("size", [1.5, 3.5])
        && within("elongation", [1.0, 1.3])
        && within("naive_ratio", [0.9, 1.1])
        && within("naive_alone", [0.0, 0.22])
        && within("reference_share", [-0.1, 0.1])
        && within("reference_peak", [-0.05, 0.05])
        && within("opposite", [0.0, 0.12])
        && within("streak_share", [-1.0, 0.15])
        && candidate.feature("missing7") == Some(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tree_sends_values_to_its_leaves() {
        let model = Model {
            name: "test".into(),
            threshold: 0.5,
            features: Vec::new(),
            base: 0.0,
            trees: vec![Tree {
                feature: vec![1, -1, -1],
                value: vec![3.0, -20.0, 20.0],
                left: vec![1, 0, 0],
                right: vec![2, 0, 0],
                missing_left: vec![true, false, false],
            }],
            share: 0.0,
            comets: 0.0,
            network: None,
        };
        assert!(chance(model.odds(&[0.0, 2.9])) < 0.01);
        assert!(chance(model.odds(&[0.0, 3.0])) > 0.99);
        assert!(chance(model.odds(&[0.0, f32::NAN])) < 0.01);
    }

    #[test]
    fn all_but_stars_need_better_odds_where_no_cosmic_ray_is_marked() {
        let score = |odds: f64, flux: f64, chi2: f64, before: f64, marked: bool| {
            let model = Model {
                name: "test".into(),
                threshold: 0.5,
                features: Vec::new(),
                base: odds,
                trees: Vec::new(),
                share: 0.0,
                comets: 0.0,
                network: None,
            };
            let candidate = Candidate {
                at: [0.0; 2],
                at_error: [0.1; 2],
                sky: [0.0; 2],
                flux,
                error: 1.0,
                chi2,
                pixels: 9,
                science: None,
                reference: Some([before, 1.0]),
                features: Vec::new(),
                score: None,
                look: None,
                near: None,
                span: None,
            };
            model.score(&candidate, &Cutouts::default(), 1.0, marked)
        };
        assert!(score(5.0, 30.0, 1.0, 100.0, false) > 0.99);
        assert!(score(5.0, -30.0, 1.0, 100.0, false) > 0.99);
        // Nothing was there, it does not look like a star, or all of it is gone.
        for (flux, chi2, before) in [(30.0, 1.0, 0.0), (30.0, 40.0, 100.0), (-30.0, 1.0, 30.0)] {
            assert!(score(5.0, flux, chi2, before, false) < 0.3);
            assert!(score(5.0, flux, chi2, before, true) > 0.99);
            assert!(score(13.0, flux, chi2, before, false) > 0.99);
        }
    }

    #[test]
    fn what_looks_like_a_comet_gets_its_own_least_score() {
        let score = |comets: f64, change: Option<(&str, f32)>| {
            let model = Model {
                name: "test".into(),
                threshold: 0.3,
                features: Vec::new(),
                base: -5.0,
                trees: Vec::new(),
                share: 0.0,
                comets,
                network: None,
            };
            let comet = [
                ("snr", 177.5),
                ("misfit", 0.67),
                ("elongation", 1.04),
                ("size", 2.41),
                ("naive_ratio", 1.02),
                ("naive_alone", 0.17),
                ("streak_share", 0.04),
            ];
            let mut features = vec![0.0; FEATURES.len()];
            for (name, value) in comet.into_iter().chain(change) {
                let i = FEATURES.iter().position(|own| *own == name).unwrap();
                features[i] = value;
            }
            let candidate = Candidate {
                at: [0.0; 2],
                at_error: [0.1; 2],
                sky: [0.0; 2],
                flux: 177.5,
                error: 1.0,
                chi2: 435.0,
                pixels: 9,
                science: None,
                reference: None,
                features,
                score: None,
                look: None,
                near: None,
                span: None,
            };
            model.score(&candidate, &Cutouts::default(), 1.0, true)
        };
        assert_eq!(score(0.9, None), 0.9);
        assert!(score(0.0, None) < 0.1);
        for change in [
            ("elongation", 2.0),
            ("misfit", 0.0),
            ("reference_share", 1.0),
            ("missing7", 3.0),
            ("opposite", 0.5),
            ("naive_alone", f32::NAN),
        ] {
            assert!(score(0.9, Some(change)) < 0.1, "{change:?}");
        }
    }

    #[test]
    fn the_model_for_roman_fits_the_features() {
        for telescope in [
            Telescope::Roman,
            Telescope::Jwst,
            Telescope::Ztf,
            Telescope::Decam,
        ] {
            Model::of(telescope).unwrap();
        }
    }
}
