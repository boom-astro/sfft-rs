//! The compiled part of the Python package `sfft_rs`.

use std::sync::Mutex;

use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray2, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sfft::{
    Basis, Changes, Detection, Error, Header, Interpolation, Layer, Mapping, Model, PairDifference,
    Scaling, Selection, Wcs,
};

pyo3::import_exception!(sfft_rs.errors, FitError);
pyo3::import_exception!(sfft_rs.errors, GpuError);
pyo3::import_exception!(sfft_rs.errors, InputError);

fn to_python(error: Error) -> PyErr {
    let message = error.to_string();
    match error {
        Error::Gpu(_) => GpuError::new_err(message),
        Error::Weights | Error::Singular | Error::NotConverged { .. } => FitError::new_err(message),
        _ => InputError::new_err(message),
    }
}

/// The attributes of `sfft_rs.Exposure`, with arrays of these types.
#[derive(FromPyObject)]
struct Exposure<'py> {
    image: PyReadonlyArray2<'py, f32>,
    variance: PyReadonlyArray2<'py, f32>,
    psf: PyReadonlyArray2<'py, f64>,
    sky_sigma: f64,
    sources: PyReadonlyArray2<'py, bool>,
    header: Option<String>,
}

impl Exposure<'_> {
    fn view(&self) -> sfft::Exposure<'_, f32> {
        sfft::Exposure {
            image: self.image.as_array(),
            variance: self.variance.as_array(),
            psf: self.psf.as_array(),
            sky_sigma: self.sky_sigma,
            sources: self.sources.as_array(),
        }
    }

    fn wcs(&self) -> PyResult<Option<Wcs>> {
        let wcs = self
            .header
            .as_deref()
            .map(|h| Wcs::from_header(&Header::new(h)));
        wcs.transpose().map_err(to_python)
    }
}

#[pyclass(frozen)]
struct Gpu(Mutex<sfft::cuda::Gpu>);

#[pymethods]
impl Gpu {
    #[new]
    fn new(device: usize) -> PyResult<Self> {
        let gpu = sfft::cuda::Gpu::new(device).map_err(to_python)?;
        Ok(Gpu(Mutex::new(gpu)))
    }
}

#[pyfunction]
fn device_count() -> usize {
    sfft::cuda::device_count()
}

/// What is left of a science image after the subtraction of a reference.
#[pyclass(frozen)]
struct Difference {
    /// The difference, on the pixels and the flux scale of the science image,
    /// with noise that is independent from pixel to pixel. NaN has no value.
    #[pyo3(get)]
    image: Py<PyArray2<f32>>,
    #[pyo3(get)]
    variance: Py<PyArray2<f32>>,
    /// The science image filtered as the difference is.
    #[pyo3(get)]
    science: Py<PyArray2<f32>>,
    /// The number of pixels that the fit used.
    #[pyo3(get)]
    fitted: usize,
    /// The number that it left out as they changed.
    #[pyo3(get)]
    changed: usize,
    rest: PairDifference<f32>,
}

#[pymethods]
impl Difference {
    /// The PSF in the difference of a source with this PSF in the science image.
    fn psf<'py>(
        &self,
        py: Python<'py>,
        psf: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let psf = self.rest.psf(psf.as_array()).map_err(to_python)?;
        Ok(psf.into_pyarray(py))
    }

    /// The light that a pixel of a bright source keeps in the difference, as a
    /// share of what it had; `None` without bright sources. `sources` are those
    /// of the science image. It is below 0.1 in good subtractions of images from
    /// the ground, and about 0.2 or more when they are three pixels apart.
    fn residual(&self, py: Python<'_>, sources: PyReadonlyArray2<bool>) -> PyResult<Option<f64>> {
        let [image, variance, science] =
            [&self.image, &self.variance, &self.science].map(|a| a.bind(py).readonly());
        let views = (image.as_array(), variance.as_array(), science.as_array());
        sfft::residual(views.0, views.1, views.2, sources.as_array()).map_err(to_python)
    }

    /// ``residual`` in each part of the image, cut into rows and columns of so many
    /// ``parts``: NaN where bright sources have too few pixels to tell. Where the
    /// subtraction failed in one part, that one is above 0.2 while the ``residual``
    /// of the whole image may be low.
    #[pyo3(signature = (sources, parts=4))]
    fn residuals<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray2<bool>,
        parts: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let [image, variance, science] =
            [&self.image, &self.variance, &self.science].map(|a| a.bind(py).readonly());
        let views = (image.as_array(), variance.as_array(), science.as_array());
        let shares = sfft::residuals(views.0, views.1, views.2, sources.as_array(), parts);
        Ok(shares.map_err(to_python)?.into_pyarray(py))
    }

    /// How much of the variance of a flux in the difference comes from the noise
    /// of the reference, for a source with this PSF in the science image.
    fn reference_share(&self, psf: PyReadonlyArray2<f64>) -> PyResult<f64> {
        let psf = self.rest.psf(psf.as_array()).map_err(to_python)?;
        self.rest.reference_share(psf.view()).map_err(to_python)
    }

    /// Science counts per reference count at a pixel.
    fn scale_at(&self, y: f64, x: f64) -> f64 {
        self.rest.solution.scale_at([y, x])
    }

    /// The fitted background difference at a pixel.
    fn background_at(&self, y: f64, x: f64) -> f64 {
        self.rest.solution.background_at([y, x])
    }

    /// The fitted kernel at a pixel.
    fn kernel_at<'py>(&self, py: Python<'py>, y: f64, x: f64) -> Bound<'py, PyArray2<f64>> {
        self.rest.solution.kernel_at([y, x]).into_pyarray(py)
    }
}

/// The sky coordinates of both images, or `None` if they have the same pixels.
fn both_wcs(science: &Exposure, reference: &Exposure) -> PyResult<Option<(Wcs, Wcs)>> {
    match (science.wcs()?, reference.wcs()?) {
        (Some(from), Some(to)) => Ok(Some((from, to))),
        (None, None) => Ok(None),
        _ => Err(PyValueError::new_err(
            "give the headers of both images, or of neither if they have the same pixels",
        )),
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn subtract(
    py: Python<'_>,
    science: Exposure<'_>,
    reference: Exposure<'_>,
    half_width: usize,
    kernel_degree: usize,
    scale_degree: usize,
    background_degree: Option<usize>,
    lanczos: bool,
    changes: Option<(f64, f64)>,
    gpu: Option<&Gpu>,
) -> PyResult<Difference> {
    let polynomial = |degree| Basis::Polynomial { degree };
    let model = Model {
        half_width,
        kernel: polynomial(kernel_degree),
        scaling: Scaling::Varying(polynomial(scale_degree)),
        background: background_degree.map(polynomial),
        regularization: None,
    };
    let interpolation = if lanczos {
        Interpolation::Lanczos3
    } else {
        Interpolation::Bilinear
    };
    let mapping = both_wcs(&science, &reference)?;
    let changes = changes.map(|(sigma, share)| Changes { sigma, share });
    let (a, b) = (science.view(), reference.view());
    let shape = a.image.dim();
    // Other Python threads go on meanwhile.
    let result = py.detach(|| {
        let map = mapping.map(|(from, to)| Mapping::between(&from, &to, shape));
        let (map, changes) = (map.as_ref(), changes.as_ref());
        match gpu {
            Some(gpu) => {
                let mut gpu = gpu.0.lock().unwrap_or_else(|broken| broken.into_inner());
                gpu.subtract_pair(&model, &a, &b, map, interpolation, changes)
            }
            None => sfft::subtract_pair(&model, &a, &b, map, interpolation, changes),
        }
    });
    let mut rest = result.map_err(to_python)?;
    let mut take = |image: fn(&mut PairDifference<f32>) -> &mut Array2<f32>| -> Py<PyArray2<f32>> {
        std::mem::take(image(&mut rest)).into_pyarray(py).unbind()
    };
    Ok(Difference {
        image: take(|d| &mut d.image),
        variance: take(|d| &mut d.variance),
        science: take(|d| &mut d.science),
        fitted: rest.fitted,
        changed: rest.changed,
        rest,
    })
}

#[pyfunction]
fn find_sources<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f32>,
    sky_sigma: f64,
    psf: PyReadonlyArray2<'py, f64>,
    threshold: f64,
    saturation: Option<f64>,
    exclude: Vec<[f64; 2]>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let (image, psf) = (image.as_array(), psf.as_array());
    let selection = Selection {
        threshold,
        saturation,
        exclude: &exclude,
    };
    let sources = py.detach(|| sfft::find_sources(image, sky_sigma, psf, &selection));
    Ok(sources.map_err(to_python)?.into_pyarray(py))
}

/// The attributes of a layer of `sfft_rs.Stack`, with arrays of these types.
#[derive(FromPyObject)]
struct StackLayer<'py> {
    image: PyReadonlyArray2<'py, f32>,
    variance: PyReadonlyArray2<'py, f32>,
    psf: PyReadonlyArray2<'py, f64>,
    scale: f64,
    shared: f64,
    header: Option<String>,
}

/// Runs `work` on layers whose pixels are found through the sky.
fn with_layers<T: Send>(
    py: Python<'_>,
    layers: &[StackLayer<'_>],
    header: Option<&str>,
    shape: (usize, usize),
    work: impl FnOnce(&[Layer<f32>]) -> Result<T, Error> + Send,
) -> PyResult<T> {
    let read = |header: &str| Wcs::from_header(&Header::new(header)).map_err(to_python);
    let stack = header.map(read).transpose()?;
    let mappings = layers.iter().map(|layer| {
        Ok(match (&stack, &layer.header) {
            (Some(stack), Some(header)) => Some(Mapping::between(stack, &read(header)?, shape)),
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "give a header for every layer, or for none if they have the same pixels",
                ));
            }
        })
    });
    let mappings = mappings.collect::<PyResult<Vec<Option<Mapping>>>>()?;
    let layers: Vec<Layer<f32>> = layers
        .iter()
        .zip(&mappings)
        .map(|(layer, mapping)| Layer {
            image: layer.image.as_array(),
            variance: layer.variance.as_array(),
            psf: layer.psf.as_array(),
            scale: layer.scale,
            from_stack: mapping.as_ref(),
            shared: layer.shared,
        })
        .collect();
    py.detach(|| work(&layers)).map_err(to_python)
}

#[pyclass(frozen)]
struct Stack(sfft::Stack);

type Found = (f64, f64, f64, f64, f64, bool);

#[pymethods]
impl Stack {
    #[new]
    fn new(
        py: Python<'_>,
        layers: Vec<StackLayer<'_>>,
        header: Option<&str>,
        shape: (usize, usize),
        clip: Option<f64>,
    ) -> PyResult<Self> {
        let stack = |layers: &[Layer<f32>]| sfft::Stack::new(shape, layers, clip);
        with_layers(py, &layers, header, shape, stack).map(Stack)
    }

    /// Copies of the flux, its error and the number of layers used.
    #[allow(clippy::type_complexity)]
    fn images<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<u16>>,
    ) {
        (
            self.0.flux.to_pyarray(py),
            self.0.error.to_pyarray(py),
            self.0.used.to_pyarray(py),
        )
    }

    fn find_transients(
        &self,
        py: Python<'_>,
        layers: Vec<StackLayer<'_>>,
        header: Option<&str>,
        threshold: f64,
    ) -> PyResult<Vec<Found>> {
        let find = |layers: &[Layer<f32>]| self.0.find_transients(layers, threshold);
        let found = with_layers(py, &layers, header, self.0.flux.dim(), find)?;
        let row = |d: &Detection| {
            let [y, x] = d.position;
            let star = d.is_like_a_star();
            (y, x, d.flux, d.error, d.misfit, star)
        };
        Ok(found.iter().map(row).collect())
    }
}

#[pyfunction]
fn check_transients(
    py: Python<'_>,
    found: Vec<Found>,
    science: Exposure<'_>,
    reference: Exposure<'_>,
) -> PyResult<Vec<(bool, bool)>> {
    let mapping = both_wcs(&science, &reference)?;
    let detections = found
        .into_iter()
        .map(|(y, x, flux, error, misfit, _)| Detection {
            position: [y, x],
            flux,
            error,
            misfit,
        });
    let detections: Vec<Detection> = detections.collect();
    let (a, b) = (science.view(), reference.view());
    let shape = a.image.dim();
    let doubts = py.detach(|| {
        let map = mapping.map(|(from, to)| Mapping::between(&from, &to, shape));
        sfft::check_transients(&detections, &a, &b, map.as_ref())
    });
    let doubts = doubts.map_err(to_python)?;
    Ok(doubts.iter().map(|d| (d.hole, d.cosmic_ray)).collect())
}

#[pyfunction]
fn find_cosmic_rays<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f32>,
    variance: PyReadonlyArray2<'py, f32>,
    psf: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let views = (image.as_array(), variance.as_array(), psf.as_array());
    let hits = py.detach(|| sfft::find_cosmic_rays(views.0, views.1, views.2));
    Ok(hits.map_err(to_python)?.into_pyarray(py))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Gpu>()?;
    m.add_class::<Difference>()?;
    m.add_class::<Stack>()?;
    m.add_function(wrap_pyfunction!(device_count, m)?)?;
    m.add_function(wrap_pyfunction!(check_transients, m)?)?;
    m.add_function(wrap_pyfunction!(find_cosmic_rays, m)?)?;
    m.add_function(wrap_pyfunction!(find_sources, m)?)?;
    m.add_function(wrap_pyfunction!(subtract, m)?)
}
