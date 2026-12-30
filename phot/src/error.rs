#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("the file cannot be read: {0}")]
    Io(#[from] std::io::Error),
    #[error("the ASDF file: {0}")]
    Asdf(String),
    #[error("the sky coordinates: {0}")]
    Wcs(String),
    #[error("the PSF: {0}")]
    Psf(String),
    #[error("{0}")]
    Input(String),
    #[error(transparent)]
    Subtraction(#[from] skydiff::Error),
}
