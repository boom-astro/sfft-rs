/// How the pixels of an image are stored. Sums are done in 64 bits either way.
/// Single precision halves the memory and changes a difference by far less than
/// its noise.
pub trait Pixel: Copy + Send + Sync + 'static {
    fn value(self) -> f64;
    fn from_value(value: f64) -> Self;
}

impl Pixel for f64 {
    fn value(self) -> f64 {
        self
    }
    fn from_value(value: f64) -> f64 {
        value
    }
}

impl Pixel for f32 {
    fn value(self) -> f64 {
        f64::from(self)
    }
    fn from_value(value: f64) -> f32 {
        value as f32
    }
}
