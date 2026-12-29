use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};

use phot::Exposure;

use crate::Error;

type Slot = Arc<Mutex<Option<Arc<Exposure>>>>;

/// Images that are kept in memory, as many new ones have the same references. An image
/// that several threads ask for is read once.
pub struct Shelf {
    most: usize,
    /// The one used last comes first.
    slots: Mutex<VecDeque<(String, Slot)>>,
}

impl Shelf {
    pub fn new(most: usize) -> Shelf {
        Shelf {
            most,
            slots: Mutex::default(),
        }
    }

    pub fn get(
        &self,
        name: &str,
        read: impl FnOnce() -> Result<Exposure, Error>,
    ) -> Result<Arc<Exposure>, Error> {
        let slot = {
            let mut slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
            let place = slots.iter().position(|(own, _)| own == name);
            let slot = place.and_then(|i| slots.remove(i));
            let slot = slot.unwrap_or_else(|| (name.into(), Slot::default()));
            slots.push_front(slot.clone());
            slots.truncate(self.most);
            slot.1
        };
        let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(image) = &*slot {
            return Ok(image.clone());
        }
        let image = Arc::new(read()?);
        *slot = Some(image.clone());
        Ok(image)
    }
}
