use serde::{Deserialize, Serialize};

use crate::Error;

/// What the name of a Roman exposure says, such as
/// `r0104903003001002001_0001_wfi07_f158`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Name {
    pub program: i32,
    pub plan: i32,
    pub pass: i32,
    pub segment: i32,
    pub observation: i32,
    pub visit: i32,
    pub exposure: i32,
    pub detector: i32,
    pub band: String,
}

impl Name {
    pub fn parse(name: &str) -> Result<Name, Error> {
        Self::read(name).ok_or_else(|| Error::Input(format!("{name:?} names no Roman exposure")))
    }

    fn read(name: &str) -> Option<Name> {
        let name = name.strip_suffix("_cal.asdf").unwrap_or(name);
        let mut parts = name.split('_');
        let visit = parts.next()?.strip_prefix('r')?;
        if visit.len() != 19 || !visit.is_ascii() {
            return None;
        }
        let number = |from: usize, to: usize| visit[from..to].parse().ok();
        let out = Name {
            program: number(0, 5)?,
            plan: number(5, 7)?,
            pass: number(7, 10)?,
            segment: number(10, 13)?,
            observation: number(13, 16)?,
            visit: number(16, 19)?,
            exposure: parts.next()?.parse().ok()?,
            detector: parts.next()?.strip_prefix("wfi")?.parse().ok()?,
            band: parts.next()?.to_uppercase(),
        };
        parts.next().is_none().then_some(out)
    }

    /// The visit's part of the name.
    pub fn visit_id(&self) -> String {
        format!(
            "{:05}{:02}{:03}{:03}{:03}{:03}",
            self.program, self.plan, self.pass, self.segment, self.observation, self.visit
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_gives_its_parts() {
        let name = Name::parse("r0104903003001002001_0001_wfi07_f158_cal.asdf").unwrap();
        assert_eq!((name.program, name.plan, name.pass), (1049, 3, 3));
        assert_eq!((name.segment, name.observation, name.visit), (1, 2, 1));
        assert_eq!((name.exposure, name.detector), (1, 7));
        assert_eq!(name.band, "F158");
        assert_eq!(name.visit_id(), "0104903003001002001");
    }

    #[test]
    fn other_names_are_refused() {
        for name in ["", "r01049", "r01400_p_v01061001001001_035m03x26y38_f087"] {
            assert!(Name::parse(name).is_err(), "{name}");
        }
    }
}
