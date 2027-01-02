use std::collections::{BTreeMap, HashMap};
use std::fs::{create_dir_all, read_dir};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::watch::{now, send};
use crate::{Cell, Error, Pack, Packets, Store, Stored, Telescope, Topic, stack};

/// The fewest images of a stack.
pub const FEW: usize = 3;
/// Flaws of ZTF's references are looked for in the first images of a place, in this many or
/// twice those of the stack, from this many days before it or more.
const FIRST: usize = 16;
const LONG: f64 = 30.0;
/// With so many images a window ends early, as all of them are in memory at once.
const MANY: usize = 200;
/// The least significance of what is measured in a stack.
pub const THRESHOLD: f64 = 5.0;
/// Candidates with a smaller score are not linked.
const LEAST: f64 = 0.02;
/// What gives the scores of stacks.
pub const RULE: &str = "rule 2";
/// The days without a new image of a place after which no more are expected.
pub(crate) const QUIET: f64 = 0.5;
/// A window starts this long before its first image, in days, which is then no reference
/// from before it.
const BEFORE: f64 = 1e-5;

/// Stacks that a survey makes while it goes on: of the images of each place in a band, over
/// windows of time that start with the first image that is in none yet.
pub struct Stacks {
    /// The length of a window.
    pub days: f64,
    pub topic: Option<Topic>,
}

/// A [`Cell`] in a band. The band tells its grid.
pub(crate) type Place = (String, i32, i32);

/// The start and the end of a window that is over, and how many images were in it.
pub(crate) type Window = ([f64; 2], usize);

fn place(band: &str, cell: Cell) -> Place {
    (band.into(), cell.row, cell.column)
}

/// An image that the store does not have yet.
pub(crate) struct Expected {
    pub band: String,
    pub cells: Vec<Cell>,
    /// When it was taken (MJD).
    pub start: f64,
}

/// What is known of the images that the store has, or will have.
#[derive(Default)]
pub(crate) struct Outlook {
    pub expected: Vec<Expected>,
    /// When the archive had each of the recent ones (MJD).
    pub filed: HashMap<String, f64>,
}

/// The stacks of one length of a survey, in a folder of their own.
pub(crate) struct Running<'a> {
    about: &'a Stacks,
    folder: PathBuf,
    store: Store,
    packets: Packets,
    /// The score from which on an image has shown a detection itself.
    likely: f64,
    /// The images that are in no window that is over.
    waiting: BTreeMap<(String, Cell), Vec<Arc<Stored>>>,
    over: HashMap<Place, Vec<Window>>,
    /// The last image that was looked at.
    seen: i64,
}

/// A stack of images in a store, which are of one band and have something in the cell.
/// What alerts of those images show gets no score.
pub fn stack_of(
    store: &Store,
    images: &[Stored],
    cell: Cell,
    [start, days]: [f64; 2],
    (least, likely): (usize, f64),
) -> Result<Option<Pack>, Error> {
    let earlier = |name: &str| store.image(name);
    let before = match images.first() {
        Some(image) if Telescope::of(&image.name) == Telescope::Ztf => {
            let most = FIRST.max(2 * images.len());
            store.first(cell, &image.band, start - LONG, most)?
        }
        _ => Vec::new(),
    };
    let (window, limits) = ([start, days], (least, THRESHOLD));
    let Some(mut pack) = stack(images, &earlier, &before, cell, window, limits)? else {
        return Ok(None);
    };
    let header = &mut pack.header;
    for one in &mut header.candidates {
        let known = store.known(one.sky, &header.band, [start, start + days])?;
        one.span.iter_mut().for_each(|span| span.known = known);
        if known >= likely {
            one.score = Some(0.0);
        }
    }
    Ok(Some(pack))
}

/// The folder of each length of stacks that a survey has.
pub(crate) fn folders(survey: &Path) -> Result<Vec<PathBuf>, Error> {
    let all = survey.join("stacks");
    if !all.exists() {
        return Ok(Vec::new());
    }
    let folders = read_dir(all)?.map(|folder| Ok(folder?.path()));
    let mut folders = folders.collect::<Result<Vec<PathBuf>, Error>>()?;
    folders.retain(|folder| store_in(folder).exists());
    Ok(folders)
}

pub(crate) fn store_in(folder: &Path) -> PathBuf {
    folder.join("store.sqlite")
}

impl<'a> Running<'a> {
    /// Objects have the numbers that they have in the survey's store.
    pub fn open(
        survey: &Path,
        about: &'a Stacks,
        telescope: Telescope,
        likely: f64,
    ) -> Result<Running<'a>, Error> {
        let images = store_in(survey);
        let folder = survey.join("stacks").join(format!("{}d", about.days));
        for part in ["packs", "alerts"] {
            create_dir_all(folder.join(part))?;
        }
        let path = store_in(&folder);
        if !path.exists() {
            let others = folders(survey)?.into_iter().map(|folder| store_in(&folder));
            let used = others.chain([images.clone()]);
            let used = used.map(|store| Store::open(&store)?.part_number());
            let used = used.collect::<Result<Vec<u16>, Error>>()?;
            Store::open(&path)?.part(used.into_iter().max().unwrap_or(0) + 1)?;
        }
        let mut store = Store::open(&path)?;
        store.share(&[images])?;
        Ok(Running {
            about,
            over: store.windows()?,
            store,
            packets: Packets::stacked(telescope.stack_threshold(), RULE)?,
            likely,
            folder,
            waiting: BTreeMap::new(),
            seen: 0,
        })
    }

    /// Takes what is new in the store of the images, and makes each stack whose window is
    /// over, if none of the `shorter` ones has the same images. Gives whether it was not
    /// asked to `stop`.
    pub fn go_on(
        &mut self,
        images: &Store,
        shorter: &[Running],
        outlook: &dyn Fn() -> Outlook,
        stop: &dyn Fn() -> bool,
        say: &dyn Fn(String),
    ) -> Result<bool, Error> {
        // Before the images, so that none is missing in both.
        let Outlook { expected, filed } = outlook();
        for image in images.after(self.seen)? {
            self.seen = image.id;
            self.take(Arc::new(image));
        }
        let mut blocked: HashMap<Place, f64> = HashMap::new();
        for image in &expected {
            for cell in &image.cells {
                let first = blocked.entry(place(&image.band, *cell)).or_insert(f64::MAX);
                *first = first.min(image.start);
            }
        }
        let keys: Vec<(String, Cell)> = self.waiting.keys().cloned().collect();
        for (band, cell) in keys {
            let place = place(&band, cell);
            let blocked = blocked.get(&place).copied().unwrap_or(f64::MAX);
            let key = (band, cell);
            let before = self.over.get(&place).map_or(0, Vec::len);
            while let Some((count, window)) = self.next(&key, blocked, &filed) {
                if stop() {
                    return Ok(false);
                }
                let some = &self.waiting[&key][..count];
                let made = shorter.iter().any(|one| one.has(&place, some, count));
                if !made && !self.make(images, &key, count, window, say)? {
                    break;
                }
                self.store.close(&place, (window, count))?;
                let over = self.over.entry(place.clone()).or_default();
                over.push((window, count));
                let left = self.waiting.get_mut(&key);
                left.map(|left| left.drain(..count));
            }
            if self.over.get(&place).map_or(0, Vec::len) > before {
                self.send(say)?;
            }
        }
        self.waiting.retain(|_, images| !images.is_empty());
        self.send(say)?;
        Ok(true)
    }

    /// Whether one window that is over holds the times of all of these images and had at
    /// least so many.
    fn has(&self, place: &Place, images: &[Arc<Stored>], least: usize) -> bool {
        let holds = |([start, end], count): &Window| {
            let mut times = images.iter().map(|image| image.mjd);
            *count >= least && times.all(|mjd| *start < mjd && mjd <= *end)
        };
        self.over
            .get(place)
            .is_some_and(|over| over.iter().any(holds))
    }

    /// An image that came after the stack of its window was made is in none.
    fn take(&mut self, image: Arc<Stored>) {
        for cell in image.grid().around(image.middle) {
            if self.has(&place(&image.band, cell), std::slice::from_ref(&image), 0) {
                continue;
            }
            let images = self.waiting.entry((image.band.clone(), cell)).or_default();
            let at = images.partition_point(|other| other.mjd <= image.mjd);
            images.insert(at, image.clone());
        }
    }

    /// The first window of a place, if it is over, and how many of its images are in it.
    /// `blocked` is when the first image was taken that is still expected there.
    fn next(
        &self,
        key: &(String, Cell),
        blocked: f64,
        filed: &HashMap<String, f64>,
    ) -> Option<(usize, [f64; 2])> {
        let (count, window) = window(self.waiting.get(key)?, self.about.days)?;
        let filed = self.waiting[key][..count]
            .iter()
            .filter_map(|image| filed.get(&image.name));
        let last = filed.copied().fold(window[1], |a, b| a.max(b + QUIET));
        (blocked > window[1] && now() > last).then_some((count, window))
    }

    /// Gives whether the stack was made or never can be.
    fn make(
        &mut self,
        images: &Store,
        key: &(String, Cell),
        count: usize,
        [start, _]: [f64; 2],
        say: &dyn Fn(String),
    ) -> Result<bool, Error> {
        if count < FEW {
            return Ok(true);
        }
        let some = self.waiting[key][..count].iter();
        let some: Vec<Stored> = some.map(|image| Stored::clone(image)).collect();
        let window = [start, self.about.days];
        let likely = (FEW, self.likely);
        let work = || {
            let Some(pack) = stack_of(images, &some, key.1, window, likely)? else {
                return Ok(None);
            };
            let name = format!("{}.pack", pack.header.name);
            let path = self.folder.join("packs").join(name);
            pack.write(&path)?;
            Ok(Some((path, pack.header)))
        };
        // A panic in one stack must not stop the survey.
        let done = catch_unwind(AssertUnwindSafe(work))
            .unwrap_or_else(|_| Err(Error::Input("the program panicked".into())));
        match done {
            Ok(None) => Ok(true),
            Ok(Some((path, header))) => {
                self.store.add(&[path], LEAST)?;
                say(header.to_string());
                Ok(true)
            }
            Err(why) => {
                let (band, Cell { row, column, .. }) = key;
                say(format!("no stack of {band} at {row} {column}: {why}"));
                // What a disk does not give now it may give later.
                Ok(!matches!(why, Error::Io(_)))
            }
        }
    }

    fn send(&mut self, say: &dyn Fn(String)) -> Result<(), Error> {
        let (folder, topic) = (self.folder.join("alerts"), self.about.topic.as_ref());
        let (packets, days) = (&self.packets, self.about.days);
        match send(&mut self.store, packets, &folder, topic, packets.threshold) {
            Ok(0) => {}
            Ok(sent) => say(format!("{sent} alerts of stacks of {days} days")),
            Err(Error::Kafka(why)) => {
                say(format!("alerts are kept until Kafka takes them: {why}"));
            }
            Err(why) => return Err(why),
        }
        Ok(())
    }
}

/// The time from the first of images, which are in the order of time, until some days later
/// or until there are too many, and how many are in it.
fn window(images: &[Arc<Stored>], days: f64) -> Option<(usize, [f64; 2])> {
    let start = images.first()?.mjd - BEFORE;
    let until = |end: f64| images.partition_point(|image| image.mjd <= end);
    let end = start + days;
    let end = match images[..until(end)].get(MANY - 1) {
        Some(last) => last.mjd,
        None => end,
    };
    Some((until(end), [start, end]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(id: i64, mjd: f64) -> Arc<Stored> {
        Arc::new(Stored {
            id,
            name: format!("r0104903003001002001_{id:04}_wfi07_f158"),
            band: "F158".into(),
            detector: 7,
            mjd,
            middle: [150.0, 2.0],
            offset: [0.0; 2],
            depth: 10.0,
            pack: PathBuf::new(),
            access: None,
        })
    }

    #[test]
    fn a_window_ends_after_its_days_or_with_many_images() {
        let some: Vec<_> = [0.0, 3.0, 6.9, 7.1].map(|t| image(1, 61_375.0 + t)).into();
        let (count, [start, end]) = window(&some, 7.0).unwrap();
        assert_eq!(count, 3);
        assert!(start < 61_375.0 && (end - start - 7.0).abs() < 1e-9);
        // Detectors take images at the same time, which stay together.
        let many = (0..2 * MANY as i64 + 1).map(|i| image(i, 61_375.0 + 0.01 * (i / 3) as f64));
        let many: Vec<_> = many.collect();
        let (count, [_, end]) = window(&many, 7.0).unwrap();
        assert!(
            (MANY..MANY + 3).contains(&count) && count % 3 == 0,
            "{count}"
        );
        assert_eq!(end, many[count - 1].mjd);
        assert!(window(&[], 7.0).is_none());
    }

    #[test]
    fn a_window_waits_for_its_images() {
        let folder = std::env::temp_dir().join(format!("skydiff-windows-{}", std::process::id()));
        create_dir_all(&folder).unwrap();
        Store::open(&store_in(&folder)).unwrap();
        let about = Stacks {
            days: 1.0,
            topic: None,
        };
        let mut all = Running::open(&folder, &about, Telescope::Roman, 0.3).unwrap();
        let then = now() - 1.3;
        for (i, hours) in [2.0, 0.0, 30.0].into_iter().enumerate() {
            all.take(image(i as i64, then + hours / 24.0));
        }
        let cell = all.waiting.keys().next().unwrap().clone();
        let name = |i: i64| image(i, 0.0).name.clone();
        let filed = |ago: f64| HashMap::from([(name(0), now() - ago), (name(1), now() - 1.0)]);
        let (count, [start, end]) = all.next(&cell, f64::MAX, &filed(0.6)).unwrap();
        assert_eq!(count, 2);
        // The archive may get more, or one is still to be measured.
        assert!(all.next(&cell, f64::MAX, &filed(0.4)).is_none());
        assert!(all.next(&cell, then + 0.5, &filed(0.6)).is_none());
        assert!(all.next(&cell, then + 1.5, &filed(0.6)).is_some());

        let place = place(&cell.0, cell.1);
        all.store.close(&place, ([start, end], count)).unwrap();
        let mut again = Running::open(&folder, &about, Telescope::Roman, 0.3).unwrap();
        // Another window may have more images of the same time.
        let same: Vec<_> = (0..3).map(|i| image(i, then + 0.1 * i as f64)).collect();
        assert!(again.has(&place, &same[..2], 2) && !again.has(&place, &same, 3));
        again.take(image(3, then + 0.5));
        assert!(!again.waiting.contains_key(&cell));
        again.take(image(4, then + 1.1));
        assert_eq!(again.waiting[&cell].len(), 1);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
