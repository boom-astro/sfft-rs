#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    #[error("{what} has shape {found:?}, expected {expected:?}")]
    Shape {
        what: &'static str,
        found: (usize, usize),
        expected: (usize, usize),
    },
    #[error("{0} contains NaN or infinite pixels")]
    NotFinite(&'static str),
    #[error("weights must be finite, not negative and not all zero")]
    Weights,
    #[error("{0}")]
    Model(String),
    #[error("the FITS file: {0}")]
    Fits(String),
    #[error("the FITS header: {0}")]
    Header(String),
    #[error("the sky coordinates: {0}")]
    Wcs(String),
    #[error("the fitted pixels do not constrain the kernel, flux scale and background")]
    Singular,
    #[error(
        "the weighted fit did not converge in {iterations} iterations (residual {residual:.1e})"
    )]
    NotConverged { iterations: usize, residual: f64 },
    #[cfg(feature = "cuda")]
    #[error("the GPU: {0}")]
    Gpu(String),
}
