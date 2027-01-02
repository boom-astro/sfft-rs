use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, OptionalExtension, Transaction, params};

use crate::stacks::{Place, Window};
use crate::subtract::is_placed;
use crate::{
    Candidate, Cell, Error, Forced, Grid, Header, Model, Name, Pack, Packed, Quality, Reference,
    Telescope,
};

/// Distances are those in images of Roman; [`Telescope::coarse`] tells those of others.
///
/// Detections at most this far apart, in degrees, are of one object: 0.09 arcseconds
/// or, if larger, this many times the error of the position.
const SAME: f64 = 0.09 / 3600.0;
const SAME_SIGMA: f64 = 4.0;
/// A new detection is of an object at most this far away, in degrees, or as above if
/// that is further. An outlier of a star must not begin a second object.
const LINK: f64 = 0.135 / 3600.0;
/// One that is likely false is of an object up to this far away, which it does not move:
/// what is left of a star must not begin a second object either.
const LEFT: f64 = 0.2 / 3600.0;
/// Objects are found by strips of this height in declination, in degrees.
const ZONE: f64 = 1.0 / 3600.0;
/// Objects, detections and images are numbered from here, where RAPID's numbers do not
/// reach and JSON's still do.
pub(crate) const FIRST: i64 = 8_000_000_000_000_000;
/// Stores of different parts of the sky number theirs this far apart. Up to 2000 parts
/// leave room for the numbers of fluxes.
const PART: i64 = 1_000_000_000;
/// Exposures up to this many days apart tell whether a detection is real.
const SOON: f64 = 0.5;
/// The part of a detection's flux that others may differ by if it is real.
const STEADY: f64 = 0.15;
/// What moves up to this fast, in degrees per day, still looks like a star after
/// minutes: 10 arcseconds per hour.
const FASTEST: f64 = 10.0 * 24.0 / 3600.0;
/// The least distance between two exposures, in degrees, that is not an error.
const MOVED: f64 = 0.12 / 3600.0;
/// Moving sources are linked between exposures this many days apart, and compared with
/// all detections this many degrees around them.
const HOUR: f64 = 0.05;
const AROUND: f64 = 12.0 / 3600.0;
/// The least trust in those.
const MOVING: f64 = 0.25;
/// What an exposure takes from the evidence if it does not show what moves where it must be.
const MISSED: f64 = 3.0;
/// The glare of bright stars that halves the trust in other exposures.
const GLARE: f64 = -0.2;
/// What is on a line of light: its least significance, and its least brightness over
/// that of the detection.
const STREAK: f64 = 5.0;
const STREAK_SHARE: f64 = 0.1;
/// The most that one other exposure adds to the evidence.
const EVIDENCE: f64 = 6.0;
/// The least significance of what is still there.
const THERE: f64 = 3.0;
/// Detections with this score are likely real, unless an image has more of them than
/// this where the sky is blank.
const LIKELY: f64 = 0.3;
const MANY: f64 = 20.0;
/// So many likely ones on blank sky, and at least one in this many of them, are on a
/// straight line to within these pixels only if a satellite flashed along it.
const FLASHES: usize = 6;
const AMONG: usize = 12;
const BESIDE: f64 = 2.0;
/// What remains of the score of what is most likely a flaw.
const FLAW: f64 = 0.25;
/// The largest part of the variance from bright sources where the sky is blank.
const BLANK: f64 = 0.3;
/// References with a smaller share of the light of a source do not count.
const SHARE: f64 = 0.01;
/// The error of what references have of an object, if it is only in some of them, relative
/// to that and to the share of the others.
const MIXED: f64 = 0.7;

const TABLES: &str = "
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, band TEXT NOT NULL,
    detector INTEGER NOT NULL, mjd REAL NOT NULL, ra REAL NOT NULL, dec REAL NOT NULL,
    north REAL NOT NULL, east REAL NOT NULL, depth REAL NOT NULL, pack TEXT NOT NULL,
    access REAL
);
CREATE INDEX IF NOT EXISTS images_place ON images (dec);
CREATE TABLE IF NOT EXISTS objects (
    id INTEGER PRIMARY KEY, zone INTEGER NOT NULL, ra REAL NOT NULL, dec REAL NOT NULL,
    ra0 REAL NOT NULL, dec0 REAL NOT NULL, weight REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS objects_place ON objects (zone, ra);
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY, object INTEGER NOT NULL REFERENCES objects,
    image INTEGER NOT NULL REFERENCES images, candidate INTEGER NOT NULL,
    ra REAL NOT NULL, dec REAL NOT NULL, flux REAL NOT NULL, error REAL NOT NULL,
    score REAL NOT NULL, trust REAL NOT NULL, total REAL, north REAL, east REAL, sent REAL,
    mjd REAL,
    UNIQUE (image, candidate)
);
CREATE INDEX IF NOT EXISTS sources_object ON sources (object);
CREATE INDEX IF NOT EXISTS sources_unsent ON sources (total) WHERE sent IS NULL;
CREATE TABLE IF NOT EXISTS forced (
    object INTEGER NOT NULL REFERENCES objects, image INTEGER NOT NULL REFERENCES images,
    flux REAL NOT NULL, error REAL NOT NULL, held REAL, whole REAL, base REAL, mjd REAL,
    PRIMARY KEY (object, image)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS forced_image ON forced (image);
CREATE TABLE IF NOT EXISTS retired (
    id INTEGER PRIMARY KEY, object INTEGER REFERENCES objects
);
CREATE INDEX IF NOT EXISTS retired_object ON retired (object);
CREATE TABLE IF NOT EXISTS windows (
    band TEXT NOT NULL, cell_row INTEGER NOT NULL, cell_column INTEGER NOT NULL,
    after REAL NOT NULL, until REAL NOT NULL, images REAL
);
";

/// A part of the sky between two right ascensions and two declinations, in degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Area {
    pub ra: [f64; 2],
    pub dec: [f64; 2],
}

impl Area {
    /// Whether a position is in the area or at most `more` degrees from it.
    pub fn holds(&self, [ra, dec]: [f64; 2], more: f64) -> bool {
        let half = (self.ra[1] - self.ra[0]).rem_euclid(360.0) / 2.0;
        let off = (ra - self.ra[0] - half + 540.0).rem_euclid(360.0) - 180.0;
        let width = half + more / dec.to_radians().cos().max(1e-6);
        // Areas next to each other share no place.
        let within = |v: f64, [low, high]: [f64; 2]| low - more <= v && v < high + more;
        within(off, [-width + more, width - more]) && within(dec, self.dec)
    }
}

/// All images, detections and objects so far, in a file.
pub struct Store {
    db: Connection,
    /// Other stores of the same sky.
    others: Vec<Connection>,
}

/// An image in the store.
#[derive(Debug, Clone, PartialEq)]
pub struct Stored {
    pub id: i64,
    pub name: String,
    pub band: String,
    pub detector: i32,
    pub mjd: f64,
    pub middle: [f64; 2],
    /// What to add to its sky coordinates, in degrees north and east.
    pub offset: [f64; 2],
    pub depth: f64,
    pub pack: PathBuf,
    /// As [`Header::access`].
    pub access: Option<i32>,
}

impl Stored {
    /// The larger, the fewer may see it. An image of ZTF that does not tell is for the fewest.
    pub(crate) fn closed(&self) -> i32 {
        self.access.unwrap_or(3)
    }

    /// How stacks of it cut the sky.
    pub fn grid(&self) -> Grid {
        Grid::of(Telescope::of(&self.name), self.detector)
    }

    /// Whether it is a stack, which is of no one detector.
    fn is_stack(&self) -> bool {
        self.detector == 0
    }

    fn coarse(&self) -> f64 {
        Telescope::of(&self.name).coarse()
    }

    /// The cell of a stack. Its name has the row.
    fn cell(&self) -> Option<Cell> {
        let name = self.name.strip_prefix("stack_")?;
        let row: i32 = name.rsplit('_').nth(4)?.parse().ok()?;
        let mut cells = Grid::ALL.iter().map(|grid| grid.cell(self.middle));
        cells.find(|cell| cell.row == row)
    }

    /// Whether it can have the flux of a place. Stacks next to each other share some, which
    /// only the one of its cell gives.
    fn reaches(&self, sky: [f64; 2]) -> bool {
        match self.cell() {
            Some(cell) => cell.grid.cell(sky) == cell,
            None => separation(sky, self.middle) < Telescope::of(&self.name).reach(),
        }
    }
}

/// A detection of an object.
#[derive(Debug, Clone, PartialEq)]
pub struct Source {
    pub id: i64,
    pub object: i64,
    pub image: Stored,
    /// When it was taken; of a stack, the mean time of the images that have this place.
    pub mjd: f64,
    /// Its place among the candidates of the image.
    pub candidate: usize,
    pub sky: [f64; 2],
    /// In the difference.
    pub flux: f64,
    pub error: f64,
    /// With what the references have of the object itself; `None` where that is not known.
    pub whole: Option<Forced>,
    /// How likely it is to be real, from its image and with others of the same time.
    pub score: f64,
    pub total: f64,
    /// How much it counts, from 0 to 1, that other exposures have it too.
    pub trust: f64,
    /// Degrees per day north and east, if others of the same time show that it moves.
    pub motion: Option<[f64; 2]>,
    /// Whether an alert was sent for it.
    pub sent: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Object {
    pub id: i64,
    pub sky: [f64; 2],
    /// Where it was first detected.
    pub first: [f64; 2],
}

/// The flux of an object in an image, wherever it is detected or not.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub image: Stored,
    /// When it was taken; of a stack, the mean time of the images that have this place.
    pub mjd: f64,
    /// In the difference.
    pub flux: f64,
    pub error: f64,
    /// With what the references have of the object itself; `None` where that is not known.
    pub whole: Option<Forced>,
}

/// All that is known of an object, in the order of time.
#[derive(Debug, Clone, PartialEq)]
pub struct History {
    pub object: Object,
    pub sources: Vec<Source>,
    pub points: Vec<Point>,
}

impl Store {
    pub fn open(path: &Path) -> Result<Store, Error> {
        Self::with(Connection::open(path)?)
    }

    /// Makes a new store the one of a part of the sky, whose numbers no other part uses.
    pub fn part(&self, part: u16) -> Result<(), Error> {
        Ok(self.db.pragma_update(None, "user_version", part)?)
    }

    pub(crate) fn part_number(&self) -> Result<u16, Error> {
        let sql = "PRAGMA user_version";
        Ok(self.db.query_row(sql, [], |row| row.get(0))?)
    }

    /// From now on, gives new objects the numbers that they have in other stores.
    pub fn share(&mut self, others: &[PathBuf]) -> Result<(), Error> {
        let others = others.iter().map(|path| Ok(Store::open(path)?.db));
        self.others = others.collect::<Result<_, Error>>()?;
        Ok(())
    }

    /// The times that stacks were made of and how many images they had, by band and the row
    /// and column of the cell.
    pub(crate) fn windows(&self) -> Result<HashMap<Place, Vec<Window>>, Error> {
        let sql = "SELECT band, cell_row, cell_column, after, until, coalesce(images, 0)
                   FROM windows";
        let mut ask = self.db.prepare(sql)?;
        let rows = ask.query_map([], |row| {
            let place = (row.get(0)?, row.get(1)?, row.get(2)?);
            let count: f64 = row.get(5)?;
            Ok((place, ([row.get(3)?, row.get(4)?], count as usize)))
        })?;
        let mut windows: HashMap<Place, Vec<Window>> = HashMap::new();
        for row in rows {
            let (place, window) = row?;
            windows.entry(place).or_default().push(window);
        }
        Ok(windows)
    }

    pub(crate) fn close(
        &self,
        (band, row, column): &Place,
        ([start, end], count): Window,
    ) -> Result<(), Error> {
        let sql = "INSERT INTO windows VALUES (?1, ?2, ?3, ?4, ?5, ?6)";
        let row = params![band, row, column, start, end, count as f64];
        self.db.prepare_cached(sql)?.execute(row)?;
        Ok(())
    }

    fn with(db: Connection) -> Result<Store, Error> {
        db.busy_timeout(std::time::Duration::from_secs(60))?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        db.pragma_update(None, "synchronous", "NORMAL")?;
        db.execute_batch(TABLES)?;
        // Stores of before do not have these.
        for (table, name) in [
            ("forced", "held"),
            ("forced", "whole"),
            ("forced", "base"),
            ("forced", "mjd"),
            ("sources", "mjd"),
            ("windows", "images"),
            ("images", "access"),
        ] {
            let sql = "SELECT count(*) FROM pragma_table_info(?1) WHERE name = ?2";
            if db.query_row(sql, [table, name], |row| row.get::<_, i64>(0))? == 0 {
                db.execute(&format!("ALTER TABLE {table} ADD COLUMN {name} REAL"), [])?;
            }
        }
        Ok(Store {
            db,
            others: Vec::new(),
        })
    }

    /// Adds measured images: links their candidates with a score of at least `least` to
    /// objects, and measures every object in every image, old or new, that holds it.
    /// Gives the detections that are new.
    pub fn add(&mut self, packs: &[PathBuf], least: f64) -> Result<Vec<i64>, Error> {
        let new = self.new_ones(packs, |header| header)?;
        let work = self.db.transaction()?;
        let mut images = Vec::new();
        let mut sources = Vec::new();
        for (path, header) in new {
            let image = insert_image(&work, &path, &header)?;
            let scale = header.plate.scale();
            let telescope = Telescope::of(&header.name);
            for (i, candidate) in shown(telescope, header.candidates, least) {
                let others = &self.others;
                sources.push(link((&work, others), &image, (i, &candidate), scale)?);
            }
            images.push(image);
        }
        measure_all(&work, &images, &sources)?;
        let mut again: Vec<i64> = Vec::new();
        for image in &images {
            let sql = "SELECT s.id FROM forced f JOIN sources s ON s.object = f.object
                       JOIN images i ON i.id = s.image
                       WHERE f.image = ?1 AND abs(i.mjd - ?2) < ?3";
            let mut ask = work.prepare_cached(sql)?;
            let rows = ask.query_map(params![image.id, image.mjd, SOON], |row| row.get(0))?;
            again.extend(rows.collect::<Result<Vec<i64>, _>>()?);
        }
        again.sort_unstable();
        again.dedup();
        for id in again {
            let source = source(&work, id)?;
            let points = points(&work, source.object)?;
            let points = points.iter().map(|p| (&p.image, [p.flux, p.error]));
            conclude(&work, &source, points)?;
        }
        work.commit()?;
        Ok(sources.into_iter().map(|(id, _)| id).collect())
    }

    /// Those of packs that the store does not have, in the order of time.
    fn new_ones<T: Send>(
        &self,
        packs: &[PathBuf],
        part: impl Fn(Header) -> T + Sync,
    ) -> Result<Vec<(PathBuf, T)>, Error> {
        let mut new = Vec::new();
        for path in packs {
            // The name of the file tells without opening it.
            let name = path.file_stem().unwrap_or_default().to_string_lossy();
            if self.image(&name)?.is_none() {
                new.push(path.clone());
            }
        }
        let read = |path: PathBuf| {
            let header = Pack::header(&path)?;
            Ok((header.mjd, path, part(header)))
        };
        let new = new.into_par_iter().map(read);
        let mut new = new.collect::<Result<Vec<(f64, PathBuf, T)>, Error>>()?;
        new.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(new
            .into_iter()
            .map(|(_, path, part)| (path, part))
            .collect())
    }

    /// Adds measured images, but nothing that they show. With copies of the store, many
    /// computers can then each `link` an area. Gives how many are new.
    pub fn register(&mut self, packs: &[PathBuf]) -> Result<usize, Error> {
        let new = self.new_ones(packs, |mut header| {
            header.candidates = Vec::new();
            header
        })?;
        let work = self.db.transaction()?;
        for (path, header) in &new {
            insert_image(&work, path, header)?;
        }
        work.commit()?;
        Ok(new.len())
    }

    /// Gives objects the numbers that they have in an earlier store, and other objects and
    /// all detections numbers that it does not use. Each takes that of the nearest, one to
    /// one. Earlier objects that are now one keep the first of their numbers, to which the
    /// others lead. Gives how many objects take an earlier number.
    pub fn follow(&mut self, earlier: &Store) -> Result<usize, Error> {
        let work = self.db.transaction()?;
        // One transaction, as each search would lock the file on its own.
        let earlier = earlier.db.unchecked_transaction()?;
        let mine = objects(&work)?;
        let coarse = coarse(&work)?;
        let mut pairs = Vec::new();
        for (id, at, weight) in &mine {
            let error2 = |weight: f64| 1.0 / (weight * 3600.0 * 3600.0);
            for (far, (old, _, other)) in near(&earlier, *at, 2.0 * coarse * SAME)? {
                if far <= same((error2(*weight) + error2(other)).sqrt(), coarse) {
                    pairs.push((far, *id, old));
                }
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        // The object that each earlier one is now, first by the pairs.
        let (mut number, mut now) = (HashMap::new(), HashMap::new());
        for (_, id, old) in &pairs {
            if !number.contains_key(id) && !now.contains_key(old) {
                number.insert(*id, *old);
                now.insert(*old, *id);
            }
        }
        let kept = number.len();
        for (_, id, old) in &pairs {
            now.entry(*old).or_insert(*id);
        }
        for (old, id) in &now {
            number
                .entry(*id)
                .and_modify(|n: &mut i64| *n = (*n).min(*old));
        }
        let leads: HashMap<i64, i64> = now.iter().map(|(old, id)| (*old, number[id])).collect();
        // The last number of each part that the earlier store used, and that any did.
        let mut used: HashMap<i64, [i64; 2]> = HashMap::new();
        for (id, ..) in &mine {
            let part = part_of(*id);
            if let Entry::Vacant(none) = used.entry(part) {
                let before = last(&earlier, "objects", part)?;
                none.insert([before, before.max(last(&work, "objects", part)?)]);
            }
            if let (Entry::Vacant(free), Some([before, last])) =
                (number.entry(*id), used.get_mut(&part))
            {
                *last += i64::from(id <= before);
                free.insert(if id <= before { *last } else { *id });
            }
        }
        work.execute_batch(
            "PRAGMA defer_foreign_keys = ON;
             CREATE TEMP TABLE number (id INTEGER PRIMARY KEY, now INTEGER NOT NULL);",
        )?;
        for (id, now) in &number {
            let mut put = work.prepare_cached("INSERT INTO number VALUES (?1, ?2)")?;
            put.execute([id, now])?;
        }
        // Through negative numbers, so that no two are the same on the way.
        work.execute_batch(
            "UPDATE objects SET id = -(SELECT now FROM number n WHERE n.id = objects.id);
             UPDATE objects SET id = -id;
             UPDATE sources SET object = (SELECT now FROM number n WHERE n.id = object);
             UPDATE forced SET object = -(SELECT now FROM number n WHERE n.id = object);
             UPDATE forced SET object = -object;
             UPDATE retired SET object = (SELECT now FROM number n WHERE n.id = object);
             DROP TABLE number;",
        )?;
        let retire = |id: i64, object: Option<i64>| {
            let sql = "INSERT INTO retired VALUES (?1, ?2) ON CONFLICT DO NOTHING";
            work.prepare_cached(sql)?.execute(params![id, object])?;
            Ok::<(), Error>(())
        };
        for (old, ..) in objects(&earlier)? {
            let now = leads.get(&old).copied();
            if now != Some(old) {
                retire(old, now)?;
            }
        }
        let mut ask = earlier.prepare("SELECT id, object FROM retired")?;
        let old = ask.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?;
        for old in old {
            let (id, object): (i64, Option<i64>) = old?;
            retire(id, object.and_then(|object| leads.get(&object).copied()))?;
        }
        let sql = "SELECT DISTINCT (id - ?1 - 1) / ?2 FROM sources";
        let mut ask = work.prepare(sql)?;
        let parts = ask.query_map([FIRST, PART], |row| row.get(0))?;
        for part in parts.collect::<Result<Vec<i64>, _>>()? {
            let before = FIRST + PART * part;
            let used = last(&earlier, "sources", part)? - before;
            let sql = "UPDATE sources SET id = -(id + ?1) WHERE id > ?2 AND id <= ?2 + ?3";
            work.execute(sql, [used, before, PART])?;
        }
        work.execute("UPDATE sources SET id = -id", [])?;
        drop(ask);
        work.commit()?;
        Ok(kept)
    }

    /// Links what registered images show in an area, as `add` does with new images, and
    /// keeps the fluxes of objects with a detection of a total score of at least `keep`.
    /// Gives the number of detections in the area.
    pub fn link(&mut self, area: &Area, least: f64, keep: f64) -> Result<usize, Error> {
        let work = self.db.transaction()?;
        let mut images = images(&work)?;
        images.retain(|image| area.holds(image.middle, Telescope::of(&image.name).reach()));
        images.sort_by(|a, b| a.mjd.total_cmp(&b.mjd));
        // What moves can come from outside, and has its alert there.
        let read = |image: &Stored| {
            let header = Pack::header(&image.pack)?;
            let scale = header.plate.scale();
            let telescope = Telescope::of(&image.name);
            let mut here = shown(telescope, header.candidates, least);
            let around = image.coarse() * AROUND;
            here.retain(|(_, one)| area.holds(moved(one.sky, image.offset), around));
            Ok((scale, here))
        };
        let shown = images.par_iter().map(read);
        let shown = shown.collect::<Result<Vec<(f64, Vec<(usize, Candidate)>)>, Error>>()?;
        let mut sources = Vec::new();
        for (image, (scale, shown)) in images.iter().zip(&shown) {
            for (i, candidate) in shown {
                sources.push(link((&work, &self.others), image, (*i, candidate), *scale)?);
            }
        }
        drop(shown);
        let objects = places(&work, &sources)?;
        let names: HashMap<&str, i64> = images.iter().map(|i| (&*i.name, i.id)).collect();
        // Pass 1: measure ONLY compact forced fluxes (16 bytes/entry, no `pack.shares()` or
        // heap-allocated `Past` vectors) for all objects. `Past` is only needed for the small
        // fraction of `kept` objects after `conclude`.
        let fluxes = |(k, image): (usize, &Stored)| {
            let here = |spot: &Spot| image.reaches(spot.at);
            let own = objects.iter().enumerate().filter(|(_, spot)| here(spot));
            let (own, spots): (Vec<usize>, Vec<Spot>) = own.map(|(o, spot)| (o, *spot)).unzip();
            if own.is_empty() {
                return Ok(Vec::new());
            }
            let measured = measure_fluxes(image, &spots)?;
            let of = |(o, forced): (usize, Option<Forced>)| {
                let forced = forced?;
                let flux = [forced.flux, forced.error].map(|v| v as f32);
                Some((o as u32, k as u32, flux))
            };
            Ok(own.into_iter().zip(measured).filter_map(of).collect())
        };
        let per_image = images.par_iter().enumerate().map(fluxes);
        let per_image = per_image.collect::<Result<Vec<Vec<(u32, u32, [f32; 2])>>, Error>>()?;
        let total_fluxes: usize = per_image.iter().map(Vec::len).sum();
        let mut fluxes = Vec::with_capacity(total_fluxes);
        for chunk in per_image {
            fluxes.extend(chunk);
        }
        fluxes.par_sort_unstable_by_key(|&(object, image, _)| (object, image));
        sources.sort_unstable_by_key(|(id, object)| (*object, *id));
        let mut here = 0;
        let mut kept_objects: Vec<(i64, u32, usize, usize)> = Vec::new();
        for of_object in sources.chunk_by(|a, b| a.1 == b.1) {
            let id = of_object[0].1;
            let o = objects.partition_point(|spot| spot.id < id) as u32;
            let first = fluxes.partition_point(|f| f.0 < o);
            let number = fluxes[first..].partition_point(|f| f.0 == o);
            let obj_fluxes = &fluxes[first..first + number];
            let points = obj_fluxes
                .iter()
                .map(|&(_, k, flux)| (&images[k as usize], flux.map(f64::from)));
            let mut kept = false;
            for (id, _) in of_object {
                let source = source(&work, *id)?;
                let total = conclude(&work, &source, points.clone())?;
                if area.holds(source.sky, 0.0) {
                    here += 1;
                    kept |= total >= keep;
                } else {
                    work.execute("UPDATE sources SET sent = 0 WHERE id = ?1", [id])?;
                }
            }
            if kept {
                kept_objects.push((id, o, first, number));
            }
        }
        // Pass 2: compute `pack.shares()` / `Past` ONLY for `kept` objects on images where
        // `spot.first <= image.mjd`, avoiding both OOM (~50x less RAM) and unnecessary disk I/O.
        // Stacks also tell the date of each flux there.
        if !kept_objects.is_empty() {
            let mut per_image_queries: Vec<Vec<(u32, Spot)>> = vec![Vec::new(); images.len()];
            for &(_, o, first, number) in &kept_objects {
                let spot = objects[o as usize];
                for &(_, k, _) in &fluxes[first..first + number] {
                    let image = &images[k as usize];
                    if image.is_stack() || spot.first <= image.mjd {
                        per_image_queries[k as usize].push((o, spot));
                    }
                }
            }
            type Known = (Option<Past>, Option<f64>);
            let past_per_image: Vec<Vec<((u32, u32), Known)>> = per_image_queries
                .into_par_iter()
                .enumerate()
                .map(|(k, queries)| {
                    if queries.is_empty() {
                        return Ok(Vec::new());
                    }
                    let image = &images[k];
                    let back = image.offset.map(|v| -v);
                    let places: Vec<[f64; 2]> =
                        queries.iter().map(|(_, s)| moved(s.at, back)).collect();
                    let pack = Packed::open(&image.pack)?;
                    let shares = pack.shares(&places)?;
                    let mut out = Vec::with_capacity(queries.len());
                    let known = shares.into_iter().zip(pack.dates(&places)?);
                    for ((o, spot), (share, date)) in queries.into_iter().zip(known) {
                        let past = |share: Vec<f64>| {
                            Past::new(pack.references(), &share, spot.first, &names)
                        };
                        out.push(((o, k as u32), (share.map(past), date)));
                    }
                    Ok(out)
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let mut past_map: HashMap<(u32, u32), Known> =
                past_per_image.into_iter().flatten().collect();
            let mut put = work.prepare_cached(FLUX)?;
            for (id, o, first, number) in kept_objects {
                let mut known = HashMap::new();
                for &(_, k, flux) in &fluxes[first..first + number] {
                    let image = &images[k as usize];
                    let [flux, error] = flux.map(f64::from);
                    let (past, date) = past_map.remove(&(o, k)).unwrap_or_default();
                    let held = match past {
                        Some(past) => past.held(error, |img_id| Ok(known.get(&img_id).copied()))?,
                        None => None,
                    };
                    if let Some(held) = &held {
                        known.insert(image.id, [flux + held.flux, held.base]);
                    }
                    put.execute(row([id, image.id], [flux, error], held, date))?;
                }
            }
        }
        work.commit()?;
        Ok(here)
    }

    pub fn image(&self, name: &str) -> Result<Option<Stored>, Error> {
        let sql = format!("SELECT {IMAGE} FROM images i WHERE i.name = ?1");
        let image = self.db.query_row(&sql, [name], |row| stored(row, 0));
        Ok(image.optional()?)
    }

    /// The telescope that took its images.
    pub fn telescope(&self) -> Result<Telescope, Error> {
        telescope(&self.db)
    }

    /// The score from which on its detections, in images or in stacks, are taken to be real.
    pub fn threshold(&self) -> Result<f64, Error> {
        let telescope = self.telescope()?;
        if some_name(&self.db)?.starts_with("stack_") {
            return Ok(telescope.stack_threshold());
        }
        Ok(Model::of(telescope)?.threshold)
    }

    /// The bands that it has images of.
    pub fn bands(&self) -> Result<Vec<String>, Error> {
        let mut ask = self
            .db
            .prepare("SELECT DISTINCT band FROM images ORDER BY band")?;
        let rows = ask.query_map([], |row| row.get(0))?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// The images with a number after this one, in the order of their numbers.
    pub(crate) fn after(&self, last: i64) -> Result<Vec<Stored>, Error> {
        let sql = format!("SELECT {IMAGE} FROM images i WHERE i.id > ?1 ORDER BY i.id");
        let mut ask = self.db.prepare_cached(&sql)?;
        let rows = ask.query_map([last], |row| stored(row, 0))?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// The images of a band after one time and up to another (MJD), in their order.
    pub fn taken(&self, band: &str, [after, end]: [f64; 2]) -> Result<Vec<Stored>, Error> {
        let sql = format!(
            "SELECT {IMAGE} FROM images i
             WHERE i.band = ?1 AND i.mjd > ?2 AND i.mjd <= ?3 ORDER BY i.mjd, i.id"
        );
        let mut ask = self.db.prepare(&sql)?;
        let rows = ask.query_map(params![band, after, end], |row| stored(row, 0))?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// The first images of a band that can reach into a cell, up to a time (MJD).
    pub fn first(
        &self,
        cell: Cell,
        band: &str,
        end: f64,
        most: usize,
    ) -> Result<Vec<Stored>, Error> {
        let [_, dec] = cell.middle();
        let far = cell.reach();
        let sql = format!(
            "SELECT {IMAGE} FROM images i WHERE i.dec BETWEEN ?1 AND ?2
             AND i.band = ?3 AND i.mjd <= ?4 ORDER BY i.mjd, i.id"
        );
        let mut ask = self.db.prepare_cached(&sql)?;
        let rows = ask.query_map(params![dec - far, dec + far, band, end], |row| {
            stored(row, 0)
        })?;
        let is_near = |image: &rusqlite::Result<Stored>| {
            image.as_ref().map_or(true, |i| cell.is_near(i.middle))
        };
        Ok(rows.filter(is_near).take(most).collect::<Result<_, _>>()?)
    }

    /// The best total score of what is detected at a place in images of a band after one
    /// time and up to another (MJD); 0 if nothing is.
    pub fn known(&self, sky: [f64; 2], band: &str, [after, end]: [f64; 2]) -> Result<f64, Error> {
        let sql = "SELECT max(coalesce(s.total, s.score)) FROM sources s
                   JOIN images i ON i.id = s.image
                   WHERE s.object = ?1 AND i.band = ?2 AND i.mjd > ?3 AND i.mjd <= ?4";
        let mut ask = self.db.prepare_cached(sql)?;
        let mut best = 0.0;
        for (_, (object, ..)) in near(&self.db, sky, coarse(&self.db)? * LEFT)? {
            let found = ask.query_row(params![object, band, after, end], |row| row.get(0));
            best = f64::max(best, found.optional()?.flatten().unwrap_or(0.0));
        }
        Ok(best)
    }

    pub fn source(&self, id: i64) -> Result<Source, Error> {
        source(&self.db, id)
    }

    pub fn object(&self, id: i64) -> Result<Object, Error> {
        let sql = "SELECT id, ra, dec, ra0, dec0 FROM objects WHERE id = ?1";
        Ok(self.db.query_row(sql, [id], |row| {
            Ok(Object {
                id: row.get(0)?,
                sky: [row.get(1)?, row.get(2)?],
                first: [row.get(3)?, row.get(4)?],
            })
        })?)
    }

    /// The detections of an object in the order of time.
    pub fn sources(&self, object: i64) -> Result<Vec<Source>, Error> {
        let sql = format!(
            "SELECT {SOURCE}, {IMAGE} FROM {SOURCES}
             WHERE s.object = ?1 ORDER BY coalesce(s.mjd, i.mjd), s.id"
        );
        let mut ask = self.db.prepare_cached(&sql)?;
        let rows = ask.query_map([object], as_source)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn history(&self, object: i64) -> Result<History, Error> {
        Ok(History {
            object: self.object(object)?,
            sources: self.sources(object)?,
            points: self.points(object)?,
        })
    }

    /// The flux of an object in every image, in the order of time.
    pub fn points(&self, object: i64) -> Result<Vec<Point>, Error> {
        points(&self.db, object)
    }

    /// Detections of a total score that no alert was sent for, the oldest first.
    pub fn unsent(&self, least: f64) -> Result<Vec<Source>, Error> {
        let sql = format!(
            "SELECT {SOURCE}, {IMAGE} FROM {SOURCES}
             WHERE s.sent IS NULL AND s.total >= ?1 ORDER BY i.mjd, s.image, s.candidate"
        );
        let mut ask = self.db.prepare(&sql)?;
        let rows = ask.query_map([least], as_source)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Detections of a total score that others show to move, the oldest first.
    pub fn moving(&self, least: f64) -> Result<Vec<Source>, Error> {
        let sql = format!(
            "SELECT {SOURCE}, {IMAGE} FROM {SOURCES}
             WHERE s.north IS NOT NULL AND s.total >= ?1 ORDER BY i.mjd, s.id"
        );
        let mut ask = self.db.prepare(&sql)?;
        let rows = ask.query_map([least], as_source)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Notes when alerts were sent (MJD).
    pub fn sent(&mut self, sources: &[i64], when: f64) -> Result<(), Error> {
        let work = self.db.transaction()?;
        for id in sources {
            work.execute(
                "UPDATE sources SET sent = ?1 WHERE id = ?2",
                params![when, id],
            )?;
        }
        Ok(work.commit()?)
    }
}

const IMAGE: &str = "i.id, i.name, i.band, i.detector, i.mjd, i.ra, i.dec, i.north, i.east, i.depth, i.pack, \
     i.access";
const FLUX: &str = "INSERT OR REPLACE INTO forced VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)";
/// When a flux was taken. That of a detection in a stack is of its exact place.
const DATE: &str = "CASE WHEN i.detector > 0 THEN i.mjd ELSE coalesce((SELECT s.mjd
    FROM sources s WHERE s.object = f.object AND s.image = f.image), f.mjd, i.mjd) END";
const SOURCE: &str = "s.id, s.object, s.candidate, s.ra, s.dec, s.flux, s.error, s.score, coalesce(s.total, s.score), s.trust, s.north, s.east, f.held, f.whole, coalesce(s.sent, 0) > 0, coalesce(s.mjd, i.mjd)";
const SOURCES: &str = "sources s JOIN images i ON i.id = s.image
    LEFT JOIN forced f ON f.object = s.object AND f.image = s.image";

type Row<'a> = rusqlite::Row<'a>;

fn stored(row: &Row, k: usize) -> rusqlite::Result<Stored> {
    Ok(Stored {
        id: row.get(k)?,
        name: row.get(k + 1)?,
        band: row.get(k + 2)?,
        detector: row.get(k + 3)?,
        mjd: row.get(k + 4)?,
        middle: [row.get(k + 5)?, row.get(k + 6)?],
        offset: [row.get(k + 7)?, row.get(k + 8)?],
        depth: row.get(k + 9)?,
        pack: PathBuf::from(row.get::<_, String>(k + 10)?),
        access: row
            .get::<_, Option<f64>>(k + 11)?
            .map(|access| access as i32),
    })
}

/// A flux in the difference with what the references have of the object, from its columns.
fn whole(row: &Row, k: usize, [flux, error]: [f64; 2]) -> rusqlite::Result<Option<Forced>> {
    let held: Option<f64> = row.get(k)?;
    let error = row.get::<_, Option<f64>>(k + 1)?.unwrap_or(error);
    Ok(held.map(|held| Forced {
        flux: flux + held,
        error,
    }))
}

fn as_source(row: &Row) -> rusqlite::Result<Source> {
    Ok(Source {
        id: row.get(0)?,
        object: row.get(1)?,
        candidate: row.get::<_, i64>(2)? as usize,
        sky: [row.get(3)?, row.get(4)?],
        flux: row.get(5)?,
        error: row.get(6)?,
        whole: whole(row, 12, [row.get(5)?, row.get(6)?])?,
        score: row.get(7)?,
        total: row.get(8)?,
        trust: row.get(9)?,
        motion: row
            .get::<_, Option<f64>>(10)?
            .zip(row.get::<_, Option<f64>>(11)?)
            .map(<[f64; 2]>::from),
        sent: row.get(14)?,
        mjd: row.get(15)?,
        image: stored(row, 16)?,
    })
}

fn source(db: &Connection, id: i64) -> Result<Source, Error> {
    let sql = format!("SELECT {SOURCE}, {IMAGE} FROM {SOURCES} WHERE s.id = ?1");
    Ok(db.prepare_cached(&sql)?.query_row([id], as_source)?)
}

fn points(db: &Connection, object: i64) -> Result<Vec<Point>, Error> {
    let sql = format!(
        "SELECT f.flux, f.error, f.held, f.whole, {DATE} AS date, {IMAGE}
         FROM forced f JOIN images i ON i.id = f.image WHERE f.object = ?1 ORDER BY date"
    );
    let mut ask = db.prepare_cached(&sql)?;
    let rows = ask.query_map([object], |row| {
        Ok(Point {
            flux: row.get(0)?,
            error: row.get(1)?,
            whole: whole(row, 2, [row.get(0)?, row.get(1)?])?,
            mjd: row.get(4)?,
            image: stored(row, 5)?,
        })
    })?;
    Ok(rows.collect::<Result<_, _>>()?)
}

fn next(db: &Connection, table: &str) -> Result<i64, Error> {
    let part = db.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    Ok(last(db, table, part)? + 1)
}

/// The last number of a part that a table has used, or the one before its first.
fn last(db: &Connection, table: &str, part: i64) -> Result<i64, Error> {
    let before = FIRST + PART * part;
    let of = |table: &str| {
        let sql = format!(
            "SELECT id FROM {table} WHERE id > ?1 AND id <= ?1 + {PART} ORDER BY id DESC LIMIT 1"
        );
        let mut ask = db.prepare_cached(&sql)?;
        let last = ask.query_row([before], |row| row.get(0)).optional()?;
        Ok::<i64, Error>(last.unwrap_or(before))
    };
    Ok(if table == "objects" {
        of(table)?.max(of("retired")?)
    } else {
        of(table)?
    })
}

/// The part of the sky that a number was given for.
fn part_of(id: i64) -> i64 {
    (id - FIRST - 1).div_euclid(PART)
}

fn insert_image(work: &Transaction, path: &Path, header: &Header) -> Result<Stored, Error> {
    // Its coordinates become those of its first reference, through the later ones.
    let mut offsets = Vec::new();
    let is_good = |quality: &Quality| is_placed(quality.scatter);
    let good = is_placed(header.scatter) || header.references.iter().any(|(.., q)| is_good(q));
    let references = header.references.iter();
    for (name, _, quality) in references.filter(|(.., q)| !good || is_good(q)) {
        let sql = "SELECT north, east FROM images WHERE name = ?1";
        let own = work.prepare_cached(sql)?.query_row([name], |row| {
            Ok([row.get::<_, f64>(0)?, row.get::<_, f64>(1)?])
        });
        let own = own.optional()?.unwrap_or_default();
        offsets.push([0, 1].map(|i| quality.offset[i] + own[i]));
    }
    let middle = |i: usize| {
        let mut values: Vec<f64> = offsets.iter().map(|o| o[i]).collect();
        values.sort_by(f64::total_cmp);
        values.get(values.len() / 2).copied().unwrap_or(0.0)
    };
    let pack = path.canonicalize()?;
    let image = Stored {
        id: next(work, "images")?,
        name: header.name.clone(),
        band: header.band.clone(),
        detector: Name::parse(&header.name).map_or(header.detector, |name| name.detector),
        mjd: header.mjd,
        middle: header.plate.middle_sky(),
        offset: [middle(0), middle(1)],
        depth: header.depth,
        pack,
        access: header.access,
    };
    work.execute(
        "INSERT INTO images VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        params![
            image.id,
            image.name,
            image.band,
            image.detector,
            image.mjd,
            image.middle[0],
            image.middle[1],
            image.offset[0],
            image.offset[1],
            image.depth,
            image.pack.to_string_lossy(),
            image.access.map(f64::from),
        ],
    )?;
    Ok(image)
}

/// A position moved by degrees north and east.
pub(crate) fn moved([ra, dec]: [f64; 2], [north, east]: [f64; 2]) -> [f64; 2] {
    let ra = ra + east / dec.to_radians().cos().max(1e-6);
    [ra.rem_euclid(360.0), dec + north]
}

/// How far apart what is the same can be, by the error of the distance, in degrees.
fn same(error: f64, coarse: f64) -> f64 {
    (SAME_SIGMA * error).clamp(coarse * SAME, 2.0 * coarse * SAME)
}

/// The name of one of the images of a store, which are all stacks or none.
fn some_name(db: &Connection) -> Result<String, Error> {
    let mut ask = db.prepare_cached("SELECT name FROM images LIMIT 1")?;
    let name: Option<String> = ask.query_row([], |row| row.get(0)).optional()?;
    Ok(name.unwrap_or_default())
}

/// The telescope of the images of a store, which are all of one.
fn telescope(db: &Connection) -> Result<Telescope, Error> {
    Ok(Telescope::of(&some_name(db)?))
}

fn coarse(db: &Connection) -> Result<f64, Error> {
    Ok(telescope(db)?.coarse())
}

/// Degrees between positions close to each other.
pub(crate) fn separation(a: [f64; 2], b: [f64; 2]) -> f64 {
    let east = (a[0] - b[0] + 540.0).rem_euclid(360.0) - 180.0;
    (east * a[1].to_radians().cos()).hypot(a[1] - b[1])
}

/// Links a candidate, by its place in the image, to the best known object around it that
/// the image does not show yet, or to a new one. `scale` is that of a pixel, in degrees.
fn link(
    (work, others): (&Transaction, &[Connection]),
    image: &Stored,
    (i, candidate): (usize, &Candidate),
    scale: f64,
) -> Result<(i64, i64), Error> {
    let sky = moved(candidate.sky, image.offset);
    // Positions are never better than a small part of a pixel.
    let error = candidate.at_error[0]
        .hypot(candidate.at_error[1])
        .hypot(0.05)
        * scale;
    let zone = (sky[1] / ZONE).floor() as i64;
    let coarse = image.coarse();
    let close = same(error, coarse).max(coarse * LINK);
    let most = if candidate.score.is_some_and(|score| score < LIKELY) {
        close.max(coarse * LEFT)
    } else {
        close
    };
    let mut around = near(work, sky, most)?;
    around.sort_by(|a, b| b.1.2.total_cmp(&a.1.2));
    let mut known = None;
    for (far, object) in around {
        // The detections of an image follow each other.
        let sql = "SELECT image FROM sources WHERE object = ?1 ORDER BY id DESC LIMIT 1";
        let mut ask = work.prepare_cached(sql)?;
        let last: Option<i64> = ask.query_row([object.0], |row| row.get(0)).optional()?;
        if last != Some(image.id) {
            known = Some((far, object));
            break;
        }
    }
    let weight = 1.0 / (error * 3600.0).powi(2);
    let object = match known {
        Some((far, (id, at, old))) => {
            let weight = if far > close { 0.0 } else { weight };
            let part = weight / (old + weight);
            let east = (sky[0] - at[0] + 540.0).rem_euclid(360.0) - 180.0;
            let at = [
                (at[0] + part * east).rem_euclid(360.0),
                at[1] + part * (sky[1] - at[1]),
            ];
            work.execute(
                "UPDATE objects SET zone = ?1, ra = ?2, dec = ?3, weight = ?4 WHERE id = ?5",
                params![
                    (at[1] / ZONE).floor() as i64,
                    at[0],
                    at[1],
                    old + weight,
                    id
                ],
            )?;
            id
        }
        None => {
            let id = match elsewhere(work, others, sky, close)? {
                Some(id) => id,
                None => next(work, "objects")?,
            };
            work.execute(
                "INSERT INTO objects VALUES (?1, ?2, ?3, ?4, ?3, ?4, ?5)",
                params![id, zone, sky[0], sky[1], weight],
            )?;
            id
        }
    };
    let id = next(work, "sources")?;
    work.execute(
        "INSERT INTO sources VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10,
             NULL, NULL, NULL, NULL, ?11)",
        params![
            id,
            object,
            image.id,
            i as i64,
            sky[0],
            sky[1],
            candidate.flux,
            candidate.error,
            candidate.score,
            trust(candidate),
            candidate.span.as_ref().map(|span| span.middle),
        ],
    )?;
    Ok((id, object))
}

/// The number that other stores have for the object at a place, unless it is taken.
fn elsewhere(
    work: &Transaction,
    others: &[Connection],
    sky: [f64; 2],
    most: f64,
) -> Result<Option<i64>, Error> {
    for other in others {
        let mut around = near(other, sky, most)?;
        around.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, (id, ..)) in around {
            let sql = "SELECT count(*) FROM objects WHERE id = ?1";
            if work.prepare_cached(sql)?.query_row([id], |row| row.get(0)) == Ok(0) {
                return Ok(Some(id));
            }
        }
    }
    Ok(None)
}

fn images(work: &Transaction) -> Result<Vec<Stored>, Error> {
    let mut ask = work.prepare(&format!("SELECT {IMAGE} FROM images i"))?;
    let images = ask.query_map([], |row| stored(row, 0))?;
    Ok(images.collect::<Result<_, _>>()?)
}

/// The number, place and weight of an object.
type Placed = (i64, [f64; 2], f64);

/// The objects at most this far from a place, in degrees, and how far they are.
fn near(db: &Connection, sky: [f64; 2], most: f64) -> Result<Vec<(f64, Placed)>, Error> {
    let zones = [sky[1] - most, sky[1] + most].map(|dec| (dec / ZONE).floor() as i64);
    let width = most / sky[1].to_radians().cos().max(1e-6);
    let sql = "SELECT id, ra, dec, weight FROM objects
               WHERE zone BETWEEN ?1 AND ?2 AND ra BETWEEN ?3 AND ?4";
    let range = params![zones[0], zones[1], sky[0] - width, sky[0] + width];
    let mut ask = db.prepare_cached(sql)?;
    let found = ask.query_map(range, |row| {
        Ok((row.get(0)?, [row.get(1)?, row.get(2)?], row.get(3)?))
    })?;
    let found: Vec<Placed> = found.collect::<Result<_, _>>()?;
    let far = found.into_iter().map(|o| (separation(sky, o.1), o));
    Ok(far.filter(|(far, _)| *far <= most).collect())
}

fn objects(db: &Connection) -> Result<Vec<Placed>, Error> {
    let mut ask = db.prepare("SELECT id, ra, dec, weight FROM objects")?;
    let all = ask.query_map([], |row| {
        Ok((row.get(0)?, [row.get(1)?, row.get(2)?], row.get(3)?))
    })?;
    Ok(all.collect::<Result<_, _>>()?)
}

/// An object to measure.
#[derive(Clone, Copy)]
struct Spot {
    id: i64,
    at: [f64; 2],
    /// When it was first detected (MJD).
    first: f64,
}

const SPOT: &str = "o.id, o.ra, o.dec, (SELECT min(i.mjd) FROM sources s
    JOIN images i ON i.id = s.image WHERE s.object = o.id)";

fn spot(row: &Row) -> rusqlite::Result<Spot> {
    Ok(Spot {
        id: row.get(0)?,
        at: [row.get(1)?, row.get(2)?],
        first: row.get(3)?,
    })
}

/// The objects of detections by their numbers.
fn places(work: &Transaction, sources: &[(i64, i64)]) -> Result<Vec<Spot>, Error> {
    let mut objects: Vec<i64> = sources.iter().map(|(_, object)| *object).collect();
    objects.sort_unstable();
    objects.dedup();
    let mut ask = work.prepare(&format!("SELECT {SPOT} FROM objects o WHERE o.id = ?1"))?;
    let mut place = |id: i64| ask.query_row([id], spot);
    Ok(objects
        .into_iter()
        .map(&mut place)
        .collect::<Result<_, _>>()?)
}

/// The flux of an object in the difference, and where its light in the references is from
/// if it was detected by then.
struct Measured {
    forced: Forced,
    /// In a stack (MJD).
    date: Option<f64>,
    past: Option<Past>,
}

/// What the references of an image count for at the place of an object.
struct Past {
    /// The sum of the squares of their shares, and of those from before the object.
    all: f32,
    before: f32,
    /// The images among them that can have the object, with their shares and dates (MJD).
    after: Vec<(i64, f32, f64)>,
}

/// What the references of an image have of an object.
struct Held {
    flux: f64,
    /// The error of the object's whole flux, and the part of it from the references.
    error: f64,
    base: f64,
}

/// Measures only forced fluxes of objects in an image, without loading reference shares.
fn measure_fluxes(image: &Stored, spots: &[Spot]) -> Result<Vec<Option<Forced>>, Error> {
    let back = image.offset.map(|v| -v);
    let places: Vec<[f64; 2]> = spots.iter().map(|spot| moved(spot.at, back)).collect();
    let pack = Packed::open(&image.pack)?;
    pack.fluxes(&places)
}

/// Measures objects in an image. `images` has the numbers of the others.
fn measure(
    image: &Stored,
    spots: &[Spot],
    images: &HashMap<&str, i64>,
) -> Result<Vec<Option<Measured>>, Error> {
    let back = image.offset.map(|v| -v);
    let places: Vec<[f64; 2]> = spots.iter().map(|spot| moved(spot.at, back)).collect();
    let pack = Packed::open(&image.pack)?;
    let fluxes = pack.fluxes(&places)?;
    let mut measured: Vec<Option<Measured>> = fluxes
        .into_iter()
        .zip(pack.dates(&places)?)
        .map(|(forced, date)| {
            forced.map(|forced| Measured {
                forced,
                date,
                past: None,
            })
        })
        .collect();
    let seen = |i: &usize| measured[*i].is_some() && spots[*i].first <= image.mjd;
    let seen: Vec<usize> = (0..spots.len()).filter(seen).collect();
    let places: Vec<[f64; 2]> = seen.iter().map(|i| places[*i]).collect();
    for (i, shares) in seen.into_iter().zip(pack.shares(&places)?) {
        if let Some((measured, shares)) = measured[i].as_mut().zip(shares) {
            measured.past = Some(Past::new(
                pack.references(),
                &shares,
                spots[i].first,
                images,
            ));
        }
    }
    Ok(measured)
}

impl Past {
    fn new(
        references: &[Reference],
        shares: &[f64],
        first: f64,
        images: &HashMap<&str, i64>,
    ) -> Past {
        let mut past = Past {
            all: 0.0,
            before: 0.0,
            after: Vec::new(),
        };
        for (reference, share) in references.iter().zip(shares) {
            let square = share.powi(2) as f32;
            past.all += square;
            if reference.mjd < first {
                past.before += square;
            } else if *share > SHARE {
                let id = images.get(&*reference.name).copied().unwrap_or_default();
                let share = (share * reference.scale) as f32;
                past.after.push((id, share, reference.mjd));
            }
        }
        past
    }

    /// Adds up what the references have, from the whole flux of the object in each of them
    /// and the error that its own references gave that. One that did not measure it has
    /// what the one closest in time has; `None` if none did.
    fn held(
        &self,
        error: f64,
        mut known: impl FnMut(i64) -> Result<Option<[f64; 2]>, Error>,
    ) -> Result<Option<Held>, Error> {
        // Images of the same sky have about the same noise.
        let own = error / f64::from(1.0 + self.all).sqrt();
        let (mut flux, mut base, mut part) = (0.0, 0.0, 0.0);
        let mut lights = Vec::new();
        for (id, _, mjd) in &self.after {
            lights.extend(known(*id)?.map(|light| (*mjd, light)));
        }
        let closest = |mjd: f64| {
            let away = |light: &&(f64, [f64; 2])| (light.0 - mjd).abs();
            lights.iter().min_by(|a, b| away(a).total_cmp(&away(b)))
        };
        for (_, share, mjd) in &self.after {
            let Some((_, [light, error])) = closest(*mjd) else {
                return Ok(None);
            };
            let share = f64::from(*share);
            (flux, base, part) = (flux + share * light, base + share * error, part + share);
        }
        let mixed = MIXED * (1.0 - part).max(0.0) * flux;
        let before = f64::from(self.before).sqrt() * own;
        let base = before.hypot(base).hypot(mixed);
        Ok(Some(Held {
            flux,
            error: own.hypot(base),
            base,
        }))
    }
}

/// A row of the fluxes. The error stays as it is where the references have nothing.
fn row(
    [object, image]: [i64; 2],
    [flux, error]: [f64; 2],
    held: Option<Held>,
    date: Option<f64>,
) -> [SqlValue; 8] {
    let real = |v: Option<f64>| v.map_or(SqlValue::Null, SqlValue::Real);
    let of = |f: fn(&Held) -> f64| real(held.as_ref().map(f));
    let whole = held.as_ref().filter(|held| held.flux != 0.0);
    [
        SqlValue::Integer(object),
        SqlValue::Integer(image),
        SqlValue::Real(flux),
        SqlValue::Real(error),
        of(|held| held.flux),
        real(whole.map(|held| held.error)),
        of(|held| held.base),
        real(date),
    ]
}

/// Measures the objects of new detections in all images, and all objects in new ones.
fn measure_all(work: &Transaction, new: &[Stored], sources: &[(i64, i64)]) -> Result<(), Error> {
    let fresh = places(work, sources)?;
    let sql = format!(
        "SELECT {IMAGE} FROM images i WHERE i.dec BETWEEN ?1 AND ?2
         AND (abs(i.ra - ?3) < ?4 OR abs(i.ra - ?3) > 360 - ?4)"
    );
    let mut ask = work.prepare(&sql)?;
    let mut images: BTreeMap<i64, Stored> = BTreeMap::new();
    let reach = |image: &Stored| Telescope::of(&image.name).reach();
    for image in new {
        let ([ra, dec], far) = (image.middle, 2.0 * reach(image));
        let width = far / dec.to_radians().cos().max(1e-6);
        let range = params![dec - far, dec + far, ra, width];
        for image in ask.query_map(range, |row| stored(row, 0))? {
            let image = image?;
            images.insert(image.id, image);
        }
    }
    let names: HashMap<&str, i64> = images.values().map(|i| (&*i.name, i.id)).collect();
    let mut wanted = Vec::new();
    for image in images.values() {
        let near = |spot: &Spot| image.reaches(spot.at);
        let mut here: Vec<Spot> = fresh.iter().copied().filter(near).collect();
        if new.iter().any(|new| new.id == image.id) {
            let ([ra, dec], far) = (image.middle, reach(image));
            let width = far / dec.to_radians().cos().max(1e-6);
            let zones = [dec - far, dec + far].map(|d| (d / ZONE).floor() as i64);
            let sql = format!(
                "SELECT {SPOT} FROM objects o WHERE o.zone BETWEEN ?1 AND ?2
                 AND (abs(o.ra - ?3) < ?4 OR abs(o.ra - ?3) > 360 - ?4)"
            );
            let mut ask = work.prepare_cached(&sql)?;
            let rows = ask.query_map(params![zones[0], zones[1], ra, width], spot)?;
            let rows: Vec<Spot> = rows.collect::<Result<_, _>>()?;
            here.extend(rows.into_iter().filter(near));
            here.sort_unstable_by_key(|spot| spot.id);
            here.dedup_by_key(|spot| spot.id);
        }
        if !here.is_empty() {
            wanted.push((image, here));
        }
    }
    // What the references of an image have of an object is known from before.
    wanted.sort_by(|a, b| a.0.mjd.total_cmp(&b.0.mjd));
    let measured = wanted.par_iter();
    let measured = measured.map(|(image, here)| measure(image, here, &names));
    let measured: Vec<Vec<Option<Measured>>> = measured.collect::<Result<_, Error>>()?;
    let mut put = work.prepare_cached(FLUX)?;
    let sql = "SELECT flux + held, base FROM forced
               WHERE object = ?1 AND image = ?2 AND held IS NOT NULL";
    let mut ask = work.prepare_cached(sql)?;
    for ((image, here), measured) in wanted.iter().zip(measured) {
        for (spot, measured) in here.iter().zip(measured) {
            let Some(Measured { forced, date, past }) = measured else {
                continue;
            };
            let known = |reference: i64| {
                let known =
                    ask.query_row([spot.id, reference], |row| Ok([row.get(0)?, row.get(1)?]));
                Ok(known.optional()?)
            };
            let held = match past {
                Some(past) => past.held(forced.error, known)?,
                None => None,
            };
            let flux = [forced.flux, forced.error];
            put.execute(row([spot.id, image.id], flux, held, date))?;
        }
    }
    Ok(())
}

/// Notes the total score of a detection, and its motion if it moves. Gives the score.
fn conclude<'a>(
    work: &Transaction,
    source: &Source,
    points: impl Iterator<Item = (&'a Stored, [f64; 2])>,
) -> Result<f64, Error> {
    let points: Vec<_> = points.collect();
    let stays = evidence(source, points.iter().copied());
    let (moves, motion) = if can_move(source) {
        let here = &source.image;
        let seen = points.iter().map(|(image, _)| *image);
        let seen = seen.filter(|image| image.band == here.band);
        let seen = seen.map(|image| (image.id, image.mjd));
        let seen = seen.filter(|(_, mjd)| (mjd - here.mjd).abs() < HOUR);
        motion(source, &around(work, source)?, seen.collect())
    } else {
        (0.0, [0.0; 2])
    };
    let (sum, motion) = if moves > stays.max(0.0) {
        (moves, motion.map(Some))
    } else {
        (stays, [None; 2])
    };
    let total = chance(logit(source.score) + sum);
    let sql = "UPDATE sources SET total = ?1, north = ?2, east = ?3 WHERE id = ?4";
    let mut put = work.prepare_cached(sql)?;
    put.execute(params![total, motion[0], motion[1], source.id])?;
    Ok(total)
}

fn logit(score: f64) -> f64 {
    let score = score.clamp(1e-6, 1.0 - 1e-6);
    (score / (1.0 - score)).ln()
}

fn chance(logit: f64) -> f64 {
    1.0 / (1.0 + (-logit).exp())
}

/// Whether the image has nothing at the place, so that only the references differ. A stack
/// does not tell.
fn absent(candidate: &Candidate) -> bool {
    candidate.span.is_none() && candidate.feature("science_snr").unwrap_or(0.0) < THERE
}

/// The detections of an image to link, with their numbers there. What is absent and was
/// in a single reference is most often a cosmic ray, and what looks brighter but is
/// absent is a flaw of the references: they count for less, but can still be looked up.
/// So do the flashes of satellites. Where an image has many likely ones on blank sky, most
/// are false, so that each needs more support from other exposures. Many stars may vary.
fn shown(telescope: Telescope, candidates: Vec<Candidate>, least: f64) -> Vec<(usize, Candidate)> {
    let possible = |one: &Candidate| {
        let references = one.feature("references").unwrap_or(0.0);
        !absent(one) || (one.flux < 0.0 && references > 1.5)
    };
    let mut shown: Vec<(usize, Candidate)> = candidates
        .into_iter()
        .enumerate()
        .filter(|(_, one)| one.score.is_some_and(|score| score >= least))
        .collect();
    for (_, one) in shown.iter_mut().filter(|(_, one)| !possible(one)) {
        one.score = one.score.map(|score| FLAW * score);
    }
    let blank = |one: &Candidate| one.span.is_none() && one.feature("doubt").unwrap_or(0.0) < BLANK;
    let likely = |(_, one): &&(usize, Candidate)| blank(one) && one.score >= Some(LIKELY);
    if telescope.has_flashes() {
        let bright = shown
            .iter()
            .filter(likely)
            .filter(|(_, one)| one.flux > 0.0);
        let mut places: Vec<[f64; 2]> = bright.map(|(_, one)| one.at).collect();
        while let Some(line) = line(&places) {
            places.retain(|at| !line.holds(*at));
            let on_it = |(_, one): &&mut (usize, Candidate)| one.flux > 0.0 && line.holds(one.at);
            for (_, one) in shown.iter_mut().filter(on_it) {
                one.score = one.score.map(|score| FLAW * score);
            }
        }
    }
    let excess = (shown.iter().filter(likely).count() as f64 / MANY).max(1.0);
    for (_, one) in shown.iter_mut().filter(|(_, one)| blank(one)) {
        one.score = one
            .score
            .map(|score| chance(logit(score) - 2.0 * excess.ln()));
    }
    shown
}

/// A straight line over an image, through a point and along a step of one pixel.
struct Line {
    from: [f64; 2],
    step: [f64; 2],
}

impl Line {
    fn through(from: [f64; 2], to: [f64; 2]) -> Option<Line> {
        let [x, y] = [to[0] - from[0], to[1] - from[1]];
        let length = x.hypot(y);
        (length > BESIDE).then_some(Line {
            from,
            step: [x / length, y / length],
        })
    }

    fn holds(&self, at: [f64; 2]) -> bool {
        let [x, y] = [at[0] - self.from[0], at[1] - self.from[1]];
        (x * self.step[1] - y * self.step[0]).abs() < BESIDE
    }
}

/// The line that holds the most of these places, if chance does not put as many on one.
fn line(places: &[[f64; 2]]) -> Option<Line> {
    let least = FLASHES.max(places.len().div_ceil(AMONG));
    let pairs = (0..places.len()).flat_map(|i| (0..i).map(move |j| (i, j)));
    pairs
        .filter_map(|(i, j)| Line::through(places[i], places[j]))
        .map(|line| (places.iter().filter(|at| line.holds(**at)).count(), line))
        .max_by_key(|(held, _)| *held)
        .filter(|(held, _)| *held >= least)
        .map(|(_, line)| line)
}

/// What is on the sky is in all exposures. So is what a galaxy or a star leaves in the
/// difference, so they confirm less where there is much light, or a bright star near,
/// and nothing on its spikes. Exposures share their references, and with them what is absent.
fn trust(candidate: &Candidate) -> f64 {
    let feature = |name| candidate.feature(name).unwrap_or(0.0);
    let on_line = feature("streak") > STREAK && feature("streak_share") > STREAK_SHARE;
    if on_line || absent(candidate) {
        return 0.0;
    }
    let doubt = candidate.feature("doubt").unwrap_or(1.0);
    let glare = feature("glare");
    (1.0 - doubt).powi(4) / (1.0 + 10_f64.powf(2.0 * (glare - GLARE)))
}

/// How much other exposures of the same band and time support a detection, as a
/// logarithm.
fn evidence<'a>(source: &Source, points: impl Iterator<Item = (&'a Stored, [f64; 2])>) -> f64 {
    let normal = |x: f64, width: f64| (-0.5 * (x / width).powi(2)).exp() / width;
    let evidence = |(_, [flux, error]): (&Stored, [f64; 2])| {
        let expected = source.flux / error;
        let found = flux / error;
        // Of its own noise and that of the detection.
        let own = (source.error / error).hypot(1.0);
        let real = normal(found - expected, own.hypot(STEADY * expected));
        let false_ = 0.9 * normal(found, 1.3) + 0.1 * normal(found, 0.5 * expected.abs() + 3.0);
        let evidence = (real.max(1e-30) / false_.max(1e-30)).ln();
        if evidence > 0.0 {
            evidence.min(EVIDENCE) * source.trust
        } else {
            evidence.max(-EVIDENCE)
        }
    };
    points
        .filter(|(image, _)| (image.mjd - source.image.mjd).abs() < SOON)
        .filter(|(image, _)| image.id != source.image.id && image.band == source.image.band)
        .map(evidence)
        .sum()
}

/// Whether other detections can show that one moves.
fn can_move(source: &Source) -> bool {
    source.flux > 0.0 && source.trust > MOVING
}

/// Detections around one in exposures of the same band and hour, its own included.
fn around(db: &Connection, source: &Source) -> Result<Vec<Source>, Error> {
    let [ra, dec] = source.sky;
    let most = source.image.coarse() * AROUND;
    let width = most / dec.to_radians().cos().max(1e-6);
    let zones = [dec - most, dec + most].map(|d| (d / ZONE).floor() as i64);
    let sql = format!(
        "SELECT {SOURCE}, {IMAGE} FROM objects o JOIN sources s ON s.object = o.id
         JOIN images i ON i.id = s.image
         LEFT JOIN forced f ON f.object = s.object AND f.image = s.image
         WHERE o.zone BETWEEN ?1 AND ?2 AND o.ra BETWEEN ?3 AND ?4
         AND i.band = ?5 AND abs(i.mjd - ?6) < ?7 AND s.id != ?8"
    );
    let image = &source.image;
    let range = params![
        zones[0],
        zones[1],
        ra - width,
        ra + width,
        image.band,
        image.mjd,
        HOUR,
        source.id
    ];
    let mut ask = db.prepare_cached(&sql)?;
    let rows = ask.query_map(range, as_source)?;
    let mut found: Vec<Source> = rows.collect::<Result<_, _>>()?;
    found.retain(|other| separation(other.sky, source.sky) < most);
    Ok(found)
}

/// How much the detections around one support that it moves along a line, as a
/// logarithm, and its motion in degrees per day north and east. Exposures that saw the
/// place, by their times, are against it if they do not show it on that line.
fn motion(source: &Source, around: &[Source], seen: BTreeMap<i64, f64>) -> (f64, [f64; 2]) {
    let coarse = source.image.coarse();
    let [alike, moved, fastest, far] = [SAME, MOVED, FASTEST, AROUND].map(|v| coarse * v);
    let step = |other: &Source| {
        let east = (other.sky[0] - source.sky[0] + 540.0).rem_euclid(360.0) - 180.0;
        let east = east * source.sky[1].to_radians().cos();
        [other.sky[1] - source.sky[1], east]
    };
    let like = |other: &&Source| {
        let ratio = other.flux / source.flux;
        can_move(source) && (0.4..2.5).contains(&ratio) && other.trust > MOVING
    };
    // What is like it in each other exposure.
    let empty = seen.into_iter().map(|(id, mjd)| (id, (mjd, Vec::new())));
    let mut shown: BTreeMap<i64, (f64, Vec<&Source>)> = empty.collect();
    for other in around {
        let image = shown.entry(other.image.id);
        let (_, others) = image.or_insert((other.image.mjd, Vec::new()));
        others.extend(Some(other).filter(like));
    }
    shown.remove(&source.image.id);
    // How many others an image has within a radius by chance. On average every other such
    // place has a detection.
    let chance = |others: &[&Source], radius: f64| {
        (others.len() as f64 - 1.0).max(0.5) * (radius / far).powi(2)
    };
    // Another detection counts more if it is likely real and few others are around.
    let support = |other: &Source, chance: f64| (logit(other.score) - chance.ln()).min(EVIDENCE);
    let reach = |mjd: f64| fastest * (mjd - source.image.mjd).abs();
    let images = shown.values();
    let any: f64 = images
        .map(|(mjd, others)| chance(others, reach(*mjd)))
        .sum();
    let same = |a: &Source, b: &Source| separation(a.sky, b.sky) < alike;
    // What is steady is in both exposures at the place that it has in one.
    let steady = |other: &Source| {
        around.iter().any(|o| {
            o.id != other.id
                && (o.image.id == other.image.id && same(o, source)
                    || o.image.id == source.image.id && same(o, other))
        })
    };
    let mut best = (0.0, [0.0; 2]);
    for first in around.iter().filter(like) {
        let days = first.image.mjd - source.image.mjd;
        let [north, east] = step(first);
        let distance = north.hypot(east);
        if distance < moved || distance > fastest * days.abs() || steady(first) {
            continue;
        }
        let rate = [north / days, east / days];
        let on_line = |other: &&&Source| {
            let days = other.image.mjd - source.image.mjd;
            let there = step(other);
            (there[0] - rate[0] * days).hypot(there[1] - rate[1] * days) < alike
        };
        let mut sum = support(first, any);
        for (id, (_, others)) in &shown {
            if *id != first.image.id {
                let there = others.iter().filter(on_line);
                let there = there.map(|o| support(o, chance(others, alike)));
                sum += there.reduce(f64::max).map_or(-MISSED, |v| v.max(0.0));
            }
        }
        if sum > best.0 {
            best = (sum, rate);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(id: i64, mjd: f64) -> Stored {
        Stored {
            id,
            name: id.to_string(),
            band: "F158".into(),
            detector: 1,
            mjd,
            middle: [150.0, 2.0],
            offset: [0.0; 2],
            depth: 50.0,
            pack: PathBuf::new(),
            access: None,
        }
    }

    fn source(id: i64, mjd: f64, step: [f64; 2], score: f64, trust: f64) -> Source {
        Source {
            id,
            object: id,
            image: image(id, mjd),
            mjd,
            candidate: 0,
            sky: moved([150.0, 2.0], step.map(|v| v / 3600.0)),
            flux: 500.0,
            error: 50.0,
            whole: None,
            score,
            total: score,
            trust,
            motion: None,
            sent: false,
        }
    }

    fn evidence_with(flux: f64, trust: f64) -> f64 {
        let point = |id, mjd, flux| Point {
            image: image(id, mjd),
            mjd,
            flux,
            error: 50.0,
            whole: None,
        };
        let points = [
            point(1, 100.0, 500.0),
            point(2, 100.1, flux),
            point(3, 101.0, 0.0),
        ];
        let points = points.iter().map(|p| (&p.image, [p.flux, p.error]));
        evidence(&source(1, 100.0, [0.0; 2], 0.3, trust), points)
    }

    fn candidate(flux: f64, there: f64, references: f64) -> Candidate {
        let of = |name: &&str| match *name {
            "science_snr" => there as f32,
            "references" => references as f32,
            _ => 0.0,
        };
        Candidate {
            at: [0.0; 2],
            at_error: [0.1; 2],
            sky: [150.0, 2.0],
            flux,
            error: 1.0,
            chi2: 1.0,
            pixels: 25,
            science: None,
            reference: None,
            features: crate::FEATURES.iter().map(of).collect(),
            score: Some(0.5),
            look: None,
            near: None,
            span: None,
        }
    }

    #[test]
    fn references_that_did_not_measure_an_object_have_what_the_closest_one_has() {
        let past = Past {
            all: 0.0,
            before: 0.0,
            after: vec![(1, 0.2, 0.0), (2, 0.3, 0.1), (3, 0.1, 9.0), (4, 0.4, 9.1)],
        };
        let held = |known: &[(i64, f64)]| {
            let light = |id| known.iter().find(|(k, _)| *k == id).map(|(_, v)| [*v, 1.0]);
            let held = past.held(1.0, |id| Ok(light(id))).unwrap();
            held.map(|held| held.flux)
        };
        let all = held(&[(1, 100.0), (2, 100.0), (3, 200.0), (4, 200.0)]);
        assert!((all.unwrap() - 150.0).abs() < 1e-4);
        assert_eq!(held(&[(1, 100.0), (4, 200.0)]), all);
        assert_eq!(held(&[]), None);
    }

    #[test]
    fn what_is_absent_needs_more_than_one_reference() {
        let vanished = candidate(-10.0, 0.0, 4.0);
        assert_eq!(trust(&vanished), 0.0);
        let fainter = candidate(-10.0, 20.0, 1.0);
        let new = candidate(10.0, 10.0, 1.0);
        assert!(trust(&fainter) > 0.0 && trust(&new) > 0.0);
        let all = vec![
            candidate(-10.0, 0.0, 1.0),
            vanished,
            candidate(10.0, 0.0, 4.0),
            fainter,
            new,
        ];
        let shown = shown(Telescope::Roman, all, 0.02);
        let scores: Vec<f64> = shown.iter().map(|(_, one)| one.score.unwrap()).collect();
        assert_eq!(scores, [0.125, 0.5, 0.125, 0.5, 0.5]);
    }

    #[test]
    fn an_image_with_many_detections_is_trusted_less() {
        let score = |number| {
            let all = vec![candidate(10.0, 10.0, 4.0); number];
            let shown = shown(Telescope::Roman, all, 0.02);
            assert_eq!(shown.len(), number);
            shown[0].1.score.unwrap()
        };
        assert!((score(20) - 0.5).abs() < 1e-9);
        assert!((score(40) - 0.2).abs() < 1e-9);
        assert!(score(1000) < 0.001);
        // Changes of stars neither count nor suffer.
        let mut star = candidate(10.0, 100.0, 4.0);
        star.features[crate::FEATURES
            .iter()
            .position(|name| *name == "doubt")
            .unwrap()] = 0.8;
        let mut both = vec![star; 100];
        both.extend(vec![candidate(10.0, 10.0, 4.0); 40]);
        let shown = shown(Telescope::Roman, both, 0.02);
        assert_eq!(shown[0].1.score, Some(0.5));
        assert!((shown[100].1.score.unwrap() - 0.2).abs() < 1e-9);
    }

    #[test]
    fn flashes_along_a_line_are_not_trusted() {
        let at = |x: f64, y: f64| {
            let mut one = candidate(10.0, 10.0, 4.0);
            one.at = [x, y];
            one
        };
        let scores = |telescope, flashes: usize| {
            let along = (0..flashes).map(|i| 311.0 * i as f64 + 40.0);
            let mut all: Vec<Candidate> = along.map(|x| at(x, 0.7 * x + 100.0)).collect();
            all.extend([at(900.0, 100.0), at(200.0, 1700.0), at(1500.0, 900.0)]);
            // A star that faded on the same line.
            let mut faded = at(500.0, 450.0);
            faded.flux = -10.0;
            all.push(faded);
            let shown = shown(telescope, all, 0.02);
            shown.iter().map(|(_, one)| one.score.unwrap()).collect()
        };
        let all: Vec<f64> = scores(Telescope::Ztf, 6);
        assert_eq!(all[..6], [0.125; 6]);
        assert_eq!(all[6..], [0.5; 4]);
        assert_eq!(scores(Telescope::Ztf, 5), [0.5; 9]);
        assert_eq!(scores(Telescope::Roman, 6), [0.5; 10]);
    }

    #[test]
    fn two_satellites_make_two_lines_and_chance_makes_none() {
        // Places without order, from a generator of random numbers.
        let mut state = 7_u64;
        let mut random = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as f64 / (1_u64 << 31) as f64 * 3072.0
        };
        for number in [20, 60, 200] {
            let places: Vec<[f64; 2]> = (0..number).map(|_| [random(), random()]).collect();
            assert!(line(&places).is_none(), "{number}");
        }
        let mut places: Vec<[f64; 2]> = (0..8).map(|i| [300.0 * i as f64, 50.0]).collect();
        places.extend((0..7).map(|i| [1000.0, 400.0 * i as f64 + 90.0]));
        let first = line(&places).unwrap();
        places.retain(|at| !first.holds(*at));
        assert_eq!(places.len(), 7);
        assert!(line(&places).unwrap().holds([1000.0, 3000.0]));
    }

    #[test]
    fn exposures_of_the_same_night_tell_what_is_real() {
        assert!(evidence_with(480.0, 1.0) > 3.0);
        assert!(evidence_with(10.0, 1.0) < -4.0);
        // A galaxy leaves the same in every difference.
        assert!(evidence_with(480.0, 0.001).abs() < 0.01);
        assert!(evidence_with(10.0, 0.001) < -4.0);
    }

    #[test]
    fn what_moves_along_a_line_is_found() {
        let new = source(1, 100.0, [0.0; 2], 0.9, 1.0);
        // In arcseconds, at 1.4 per hour.
        let near =
            |id, minutes: f64, step, score| source(id, 100.0 + minutes / 1440.0, step, score, 1.0);
        let line = [
            near(2, 6.0, [0.05, -0.13], 0.8),
            near(3, 12.0, [0.1, -0.26], 0.8),
        ];
        let saw = |minutes: &[f64]| {
            let times = minutes.iter().map(|m| 100.0 + m / 1440.0);
            (2..).zip(times).collect::<BTreeMap<_, _>>()
        };
        let (support, [north, east]) = motion(&new, &line, saw(&[6.0, 12.0]));
        assert!(support > 8.0, "{support}");
        assert!((north * 150.0 - 0.5).abs() < 0.05, "{north}");
        assert!((east * 150.0 + 1.3).abs() < 0.05, "{east}");
        // Something unlikely next to it says little, and something far away nothing.
        let next = |step, score| [near(2, 6.0, step, score)];
        let pair = next([0.05, -0.13], 0.8);
        assert!(motion(&new, &next([0.05, -0.13], 0.02), saw(&[6.0])).0 < 2.0);
        assert_eq!(motion(&new, &next([2.0, 0.0], 0.9), saw(&[6.0])).0, 0.0);
        // A pair says less if other exposures do not go on with it.
        let alone = motion(&new, &pair, saw(&[6.0])).0;
        assert!(alone > 2.0, "{alone}");
        assert_eq!(motion(&new, &pair, saw(&[6.0, 12.0, 18.0, 24.0])).0, 0.0);
        // Two steady sources next to each other are no moving one.
        let mut pair = vec![
            near(2, 6.0, [0.05, -0.3], 0.9),
            near(2, 6.0, [0.01, 0.0], 0.9),
        ];
        pair[1].id = 3;
        assert_eq!(motion(&new, &pair, saw(&[6.0])).0, 0.0);
    }

    #[test]
    fn areas_next_to_each_other_share_no_place() {
        let west = Area {
            ra: [359.8, 0.1],
            dec: [60.0, 60.2],
        };
        let east = Area {
            ra: [0.1, 0.4],
            ..west
        };
        assert!(west.holds([359.9, 60.1], 0.0) && !east.holds([359.9, 60.1], 0.0));
        assert!(east.holds([0.1001, 60.0], 0.0) && !west.holds([0.1001, 60.0], 0.0));
        assert!(!west.holds([0.0, 60.2], 0.0) && west.holds([0.0, 60.2], 0.01));
        // A degree of right ascension is half of one here.
        assert!(east.holds([0.415, 60.1], 0.01) && !east.holds([0.425, 60.1], 0.01));
    }

    #[test]
    fn positions_move_and_part_across_zero() {
        let at = moved([359.9999, 60.0], [0.0, 1e-4]);
        assert!((separation(at, [359.9999, 60.0]) - 1e-4).abs() < 1e-9);
        assert!(at[0] < 1.0);
    }

    /// A store with objects at these distances east, in arcseconds, seen once each.
    fn stored_objects(part: u16, places: &[f64]) -> Store {
        let store = Store::with(Connection::open_in_memory().unwrap()).unwrap();
        store.part(part).unwrap();
        let image = "INSERT INTO images VALUES (1, 'a', 'F158', 1, 0, 0, 0, 0, 0, 0, '', NULL)";
        store.db.execute(image, []).unwrap();
        for (i, east) in places.iter().enumerate() {
            let [id, seen] = ["objects", "sources"].map(|t| next(&store.db, t).unwrap());
            let sql = "INSERT INTO objects VALUES (?1, 0, ?2, 0, ?2, 0, 1e4)";
            let at = 150.0 + east / 3600.0;
            store.db.execute(sql, params![id, at]).unwrap();
            let sql = "INSERT INTO sources VALUES
                       (?1, ?2, 1, ?3, ?4, 0, ?4, 1, 1, 1, NULL, NULL, NULL, NULL, NULL)";
            let row = params![seen, id, i as i64, at];
            store.db.execute(sql, row).unwrap();
            let sql = "INSERT INTO forced VALUES (?1, 1, ?2, 1, NULL, NULL, NULL, NULL)";
            store.db.execute(sql, params![id, at]).unwrap();
        }
        store
    }

    /// The objects that detections are linked to, by image, arcseconds east and score.
    fn linked(detections: &[(i64, f64, f64)]) -> Vec<i64> {
        let mut store = stored_objects(0, &[]);
        let work = store.db.transaction().unwrap();
        let mut objects = Vec::new();
        for (i, (id, east, score)) in detections.iter().enumerate() {
            let image = image(*id, 0.0);
            let sql = "INSERT OR IGNORE INTO images VALUES (?1, ?1, 'F158', 1, 0, 0, 0, 0, 0, 0, '', NULL)";
            work.execute(sql, [id]).unwrap();
            let mut one = candidate(10.0, 10.0, 1.0);
            one.sky = moved(one.sky, [0.0, east / 3600.0]);
            one.score = Some(*score);
            let (_, object) = link((&work, &[]), &image, (i, &one), 0.11 / 3600.0).unwrap();
            objects.push(object - FIRST);
        }
        objects
    }

    #[test]
    fn a_new_object_has_its_number_in_another_store() {
        let mut store = stored_objects(1, &[]);
        store.others = vec![stored_objects(0, &[-0.4, 0.0, 0.1]).db];
        let work = store.db.transaction().unwrap();
        let mut numbers = Vec::new();
        for (i, east) in [0.01, 0.02, 5.0].into_iter().enumerate() {
            let mut one = candidate(10.0, 10.0, 1.0);
            one.sky = moved([150.0, 0.0], [0.0, east / 3600.0]);
            let found = (&work, &store.others[..]);
            let (_, object) = link(found, &image(1, 0.0), (i, &one), 0.11 / 3600.0).unwrap();
            numbers.push(object - FIRST);
        }
        // Two in one image are two objects, and the third is in neither store.
        assert_eq!(numbers, [2, 3, PART + 1]);
    }

    #[test]
    fn a_star_stays_one_object_after_an_outlier() {
        let star = [0.0, 0.02, 0.12, 0.07, 0.09];
        let star: Vec<_> = (1..).zip(star).map(|(i, east)| (i, east, 0.9)).collect();
        assert_eq!(linked(&star), [1; 5]);
        // What began apart: the better known one takes what is closer to the other.
        let two = [(1, 0.0, 0.9), (2, 0.01, 0.9), (3, 0.16, 0.9), (4, 0.1, 0.9)];
        assert_eq!(linked(&two), [1, 1, 2, 1]);
    }

    #[test]
    fn a_poor_detection_beside_a_star_neither_begins_an_object_nor_moves_it() {
        // The third would be too far away if the second had moved the star.
        let star = [(1, 0.0, 0.9), (2, 0.18, 0.1), (3, -0.13, 0.9)];
        assert_eq!(linked(&star), [1; 3]);
        assert_eq!(linked(&[(1, 0.0, 0.9), (2, 0.18, 0.9)]), [1, 2]);
        assert_eq!(linked(&[(1, 0.0, 0.9), (2, 0.25, 0.1)]), [1, 2]);
    }

    #[test]
    fn two_detections_in_an_image_are_two_objects() {
        let pair = [(1, 0.0, 0.9), (1, 0.12, 0.9), (2, 0.0, 0.9), (2, 0.12, 0.9)];
        assert_eq!(linked(&pair), [1, 2, 1, 2]);
    }

    #[test]
    fn uncertain_objects_are_the_same_further_away() {
        for (weight, kept) in [(1e4, 0), (800.0, 1)] {
            let [first, mut second] = [0.0, 0.12].map(|east| stored_objects(3, &[east]));
            for store in [&first, &second] {
                let sql = "UPDATE objects SET weight = ?1";
                store.db.execute(sql, [weight]).unwrap();
            }
            assert_eq!(second.follow(&first).unwrap(), kept);
        }
    }

    #[test]
    fn objects_keep_their_numbers_in_a_new_run() {
        let at = |part: i64, i: i64| FIRST + PART * part + i;
        let rows = |store: &Store, sql: &str| -> Vec<(i64, Option<i64>)> {
            let mut ask = store.db.prepare(sql).unwrap();
            let rows = ask.query_map([], |row| Ok((row.get(0)?, row.get(1)?)));
            rows.unwrap().collect::<Result<_, _>>().unwrap()
        };
        let first = stored_objects(3, &[0.0, 5.08, 5.0, 20.0]);
        let mut second = stored_objects(3, &[5.01, 9.0, 0.03]);
        assert_eq!(second.follow(&first).unwrap(), 2);
        // The rows are in the order of the detections, which have new numbers.
        let linked = "SELECT id, object FROM sources ORDER BY candidate";
        let sources = rows(&second, linked);
        let of = |i, o| (at(3, i), Some(at(3, o)));
        assert_eq!(sources, [of(5, 2), of(6, 5), of(7, 1)]);
        let moved = "SELECT o.id, s.object FROM objects o JOIN sources s ON s.object = o.id
                     JOIN forced f ON f.object = o.id WHERE o.ra = s.ra AND f.flux = s.ra";
        assert_eq!(rows(&second, moved).len(), 3);
        // Two objects became one with the first number, and nothing is left of another.
        let retired = "SELECT id, object FROM retired ORDER BY id";
        assert_eq!(rows(&second, retired), [of(3, 2), (at(3, 4), None)]);
        assert_eq!(next(&second.db, "objects").unwrap(), at(3, 6));

        // What was retired leads on, and no number is used again.
        let mut third = stored_objects(4, &[5.0, 30.0]);
        assert_eq!(third.follow(&second).unwrap(), 1);
        let sources = rows(&third, linked);
        assert_eq!(
            sources,
            [(at(4, 1), Some(at(3, 2))), (at(4, 2), Some(at(4, 2)))]
        );
        let gone = [1, 4, 5].map(|i| (at(3, i), None));
        assert_eq!(rows(&third, retired), [gone[0], of(3, 2), gone[1], gone[2]]);
        assert_eq!(next(&third.db, "objects").unwrap(), at(4, 3));
    }

    #[test]
    fn stacks_have_a_threshold_of_their_own() {
        let threshold = |name: &str| {
            let store = Store::open(Path::new(":memory:")).unwrap();
            let sql = "INSERT INTO images VALUES (1, ?1, 'zr', 1, 0, 0, 0, 0, 0, 0, '', NULL)";
            store.db.execute(sql, [name]).unwrap();
            store.threshold().unwrap()
        };
        for image in ["ztf_1", "c4d_1", "jw1", "r1"] {
            let telescope = Telescope::of(image);
            let stack = threshold(&format!("stack_{image}"));
            assert_eq!(stack, telescope.stack_threshold());
            let one = Model::of(telescope).unwrap().threshold;
            assert_eq!(threshold(image), one);
            assert_eq!(stack != one, telescope == Telescope::Ztf);
        }
    }
}
