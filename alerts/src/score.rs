use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{Error, FEATURES};

/// Decision trees that tell real detections from others by their features.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    /// The score from which on a detection is taken to be real.
    pub threshold: f64,
    pub features: Vec<String>,
    /// The logarithm of the odds before any tree.
    base: f64,
    trees: Vec<Tree>,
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
    /// The one trained on images of Roman.
    pub fn roman() -> Result<Model, Error> {
        Self::parse(include_bytes!("../model/roman.json"))
    }

    pub fn open(path: &Path) -> Result<Model, Error> {
        Self::parse(&std::fs::read(path)?)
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

    /// How likely a detection is to be real, from 0 to 1.
    pub fn score(&self, features: &[f32]) -> f64 {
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
        let sum = self.base + self.trees.iter().map(leaf).sum::<f64>();
        1.0 / (1.0 + (-sum).exp())
    }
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
        };
        assert!(model.score(&[0.0, 2.9]) < 0.01);
        assert!(model.score(&[0.0, 3.0]) > 0.99);
        assert!(model.score(&[0.0, f32::NAN]) < 0.01);
    }

    #[test]
    fn the_model_for_roman_fits_the_features() {
        Model::roman().unwrap();
    }
}
