use pyo3::{prelude::*, types::PyList};
use rand::{rngs::StdRng, SeedableRng};

use core::f64;
use std::fs;
use std::ops::{Deref, DerefMut};

use numpy::{PyArray1, ToPyArray};

use tsl_onetensor::{
    family::{
        params::{CombinationStrategyParams, ScalingStrategy},
        TreeGridFamily,
    },
    forest::{fit_boosted, params::TSLOneTensorBoostedParamsBuilder, TSLOneTensor},
    grid::{
        self,
        params::{
            ConstraintParamsBuilder, IdentificationStrategyParams, RefinementStrategyParamsBuilder,
            SplitStrategyParamsBuilder,
        },
        FittedTreeGrid, TreeGridParamsBuilder,
    },
    FitResult, FittedModel,
};

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::types::PyType;

#[derive(Debug)]
#[pyclass(name = "TreeGrid")]
pub struct TreeGridPy(FittedTreeGrid);

impl From<FittedTreeGrid> for TreeGridPy {
    fn from(tg: FittedTreeGrid) -> Self {
        TreeGridPy(tg)
    }
}

impl Deref for TreeGridPy {
    type Target = FittedTreeGrid;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for TreeGridPy {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[derive(Debug)]
#[pyclass(name = "FitResult")]
pub struct FitResultPy {
    #[pyo3(get)]
    err: f64,
    #[pyo3(get)]
    residuals: Py<PyArray1<f64>>,
    #[pyo3(get)]
    y_hat: Py<PyArray1<f64>>,
}

impl From<FitResult> for FitResultPy {
    fn from(fit_result: FitResult) -> Self {
        Python::with_gil(|py| FitResultPy {
            err: fit_result.err,
            residuals: fit_result.residuals.to_pyarray(py).unbind(),
            y_hat: fit_result.y_hat.to_pyarray(py).unbind(),
        })
    }
}

#[derive(Debug)]
#[pyclass(name = "TreeGridFamily")]
pub struct TreeGridFamilyPy(TreeGridFamily);

#[pymethods]
impl TreeGridFamilyPy {
    #[getter]
    pub fn get_tree_grids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let tree_grids_py: Vec<TreeGridPy> = self
            .0
            .get_tree_grids()
            .iter()
            .map(|tg| TreeGridPy::from(tg.clone()))
            .collect();

        PyList::new(py, tree_grids_py)
    }

    #[getter]
    pub fn get_combined_tree_grid(&self) -> PyResult<TreeGridPy> {
        Ok(TreeGridPy::from(self.0.get_primary_tree_grid().clone()))
    }

    #[getter]
    pub fn get_candidate_indices(&self) -> PyResult<Vec<usize>> {
        Ok(self.0.get_candidate_indices().unwrap_or_default().to_vec())
    }

    #[pyo3(name = "predict")]
    pub fn _predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array();
        let y_hat = self.0.predict(x);
        Ok(y_hat.to_pyarray(py))
    }
}

#[derive(Debug)]
#[pyclass(name = "TSLOneTensor")]
pub struct TSLOneTensorPy(TSLOneTensor);

impl From<TSLOneTensor> for TSLOneTensorPy {
    fn from(model: TSLOneTensor) -> Self {
        TSLOneTensorPy(model)
    }
}

#[pymethods]
impl TSLOneTensorPy {
    #[getter]
    pub fn get_tree_grid_families<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let tree_grid_families_py: Vec<TreeGridFamilyPy> = self
            .0
            .get_tree_grid_families()
            .iter()
            .map(|tgf: &TreeGridFamily| TreeGridFamilyPy(tgf.clone()))
            .collect();

        PyList::new(py, tree_grid_families_py)
    }

    #[pyo3(name = "predict")]
    pub fn _predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array();
        let y_hat = self.0.predict(x);
        Ok(y_hat.to_pyarray(py))
    }

    /// Save the TSLOneTensor model to a JSON file (human-readable, but may have floating point precision loss)
    #[pyo3(name = "save_json")]
    pub fn save_json(&self, path: &str) -> PyResult<()> {
        let json_string = serde_json::to_string_pretty(&self.0).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Failed to serialize TSLOneTensor model: {}",
                e
            ))
        })?;
        fs::write(path, json_string).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyIOError, _>(format!(
                "Failed to write to file {}: {}",
                path, e
            ))
        })?;
        Ok(())
    }

    /// Load a TSLOneTensor model from a JSON file
    #[classmethod]
    #[pyo3(name = "load_json")]
    pub fn load_json(_cls: &Bound<'_, PyType>, path: &str) -> PyResult<TSLOneTensorPy> {
        let json_string = fs::read_to_string(path).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyIOError, _>(format!(
                "Failed to read from file {}: {}",
                path, e
            ))
        })?;
        let model: TSLOneTensor = serde_json::from_str(&json_string).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Failed to deserialize TSLOneTensor model: {}",
                e
            ))
        })?;
        Ok(TSLOneTensorPy(model))
    }

    /// Save the TSLOneTensor model to a binary file (preserves exact floating point values)
    #[pyo3(name = "save")]
    pub fn save(&self, path: &str) -> PyResult<()> {
        let bytes = bincode::serialize(&self.0).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Failed to serialize TSLOneTensor model: {}",
                e
            ))
        })?;
        fs::write(path, bytes).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyIOError, _>(format!(
                "Failed to write to file {}: {}",
                path, e
            ))
        })?;
        Ok(())
    }

    /// Load a TSLOneTensor model from a binary file
    #[classmethod]
    #[pyo3(name = "load")]
    pub fn load(_cls: &Bound<'_, PyType>, path: &str) -> PyResult<TSLOneTensorPy> {
        let bytes = fs::read(path).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyIOError, _>(format!(
                "Failed to read from file {}: {}",
                path, e
            ))
        })?;
        let model: TSLOneTensor = bincode::deserialize(&bytes).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Failed to deserialize TSLOneTensor model: {}",
                e
            ))
        })?;
        Ok(TSLOneTensorPy(model))
    }

    #[classmethod]
    #[pyo3(name = "fit")]
    #[pyo3(signature = (
        x, y, epochs, decay, n_trees, n_iter, split_try, colsample_bytree,
        alpha, complexity_penalty, min_split_loss, min_interval_samples, refinement_strategy,
        prior_sample_size, update_clamp, split_strategy, constraint_strategy, top_k, must_fill_all_k, identification_strategy,
        combination_strategy, use_mean_tree_grid_preds, reproject_grid_values, scaling_strategy,
        similarity_threshold, bagged, seed, verbosity, visualdb=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn _fit<'py>(
        _cls: &Bound<'_, PyType>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        epochs: usize,
        decay: f64,
        n_trees: usize,
        n_iter: usize,
        split_try: usize,
        colsample_bytree: f64,
        alpha: f64,
        complexity_penalty: f64,
        min_split_loss: f64,
        min_interval_samples: usize,
        refinement_strategy: u8,
        prior_sample_size: f64,
        update_clamp: f64,
        split_strategy: u8,
        constraint_strategy: u8,
        top_k: usize,
        must_fill_all_k: bool,
        identification_strategy: u8,
        combination_strategy: u8,
        use_mean_tree_grid_preds: bool,
        reproject_grid_values: bool,
        scaling_strategy: u8,
        similarity_threshold: f64,
        bagged: bool,
        seed: u64,
        verbosity: u8,
        visualdb: Option<String>,
    ) -> PyResult<(TSLOneTensorPy, FitResultPy)> {
        let x = x.as_array();
        let y = y.as_array();

        // Use the builder pattern
        let params = TSLOneTensorBoostedParamsBuilder::new()
            .epochs(epochs)
            .decay(decay)
            .n_trees(n_trees)
            .n_iter(n_iter)
            .split_strategy(match split_strategy {
                1 => SplitStrategyParamsBuilder::new()
                    .random_split()
                    .split_try(split_try)
                    .colsample_bytree(colsample_bytree)
                    .min_interval_samples(min_interval_samples)
                    .min_split_loss(min_split_loss)
                    .complexity_penalty(complexity_penalty)
                    .build(),
                2 => SplitStrategyParamsBuilder::new()
                    .best_split()
                    .min_interval_samples(min_interval_samples)
                    .min_split_loss(min_split_loss)
                    .complexity_penalty(complexity_penalty)
                    .build(),
                3 => SplitStrategyParamsBuilder::new()
                    .top_k_splits()
                    .top_k(top_k)
                    .must_fill_all_k(must_fill_all_k)
                    .min_interval_samples(min_interval_samples)
                    .min_split_loss(min_split_loss)
                    .complexity_penalty(complexity_penalty)
                    .build(),
                _ => SplitStrategyParamsBuilder::new()
                    .random_split()
                    .split_try(split_try)
                    .colsample_bytree(colsample_bytree)
                    .min_interval_samples(1)
                    .min_split_loss(min_split_loss)
                    .complexity_penalty(complexity_penalty)
                    .build(),
            })
            .constraint(match constraint_strategy {
                1 => ConstraintParamsBuilder::new().one_sign().build(),
                2 => ConstraintParamsBuilder::new().all_positive().build(),
                _ => ConstraintParamsBuilder::new().none().build(),
            })
            .refinement_strategy(match refinement_strategy {
                1 => RefinementStrategyParamsBuilder::new()
                    .l2()
                    .alpha(alpha)
                    .prior_sample_size(prior_sample_size)
                    .update_clamp(update_clamp)
                    .build(),
                2 => RefinementStrategyParamsBuilder::new()
                    .huber()
                    .alpha(alpha)
                    .prior_sample_size(prior_sample_size)
                    .update_clamp(update_clamp)
                    .build(),
                3 => RefinementStrategyParamsBuilder::new()
                    .l2_honest()
                    .alpha(alpha)
                    .prior_sample_size(prior_sample_size)
                    .update_clamp(update_clamp)
                    .build(),
                4 => RefinementStrategyParamsBuilder::new()
                    .huber_honest()
                    .alpha(alpha)
                    .prior_sample_size(prior_sample_size)
                    .update_clamp(update_clamp)
                    .build(),
                _ => RefinementStrategyParamsBuilder::new()
                    .l2()
                    .alpha(alpha)
                    .prior_sample_size(prior_sample_size)
                    .update_clamp(update_clamp)
                    .build(),
            })
            .use_mean_tree_grid_preds(use_mean_tree_grid_preds)
            .reproject_grid_values(reproject_grid_values)
            .scaling_strategy(match scaling_strategy {
                1 => ScalingStrategy::PureGreedy,
                2 => ScalingStrategy::OrthogonalGreedy,
                _ => ScalingStrategy::Off,
            })
            .combination_strategy(match combination_strategy {
                1 => CombinationStrategyParams::ArithMean,
                2 => CombinationStrategyParams::Median,
                3 => CombinationStrategyParams::ArithmeticGeometricMean,
                4 => CombinationStrategyParams::GeometricMean,
                _ => CombinationStrategyParams::ArithmeticGeometricMean,
            })
            .similarity_threshold(similarity_threshold)
            .identification_strategy(match identification_strategy {
                1 => IdentificationStrategyParams::L2,
                _ => IdentificationStrategyParams::None,
            })
            .bagged(bagged)
            .seed(seed)
            .log_level(match verbosity {
                0 => "off",
                1 => "info",
                2 => "debug",
                3 => "trace",
                _ => "info",
            })
            .visualdb_path(visualdb)
            .build();

        let (fit_result, model) = fit_boosted(x, y, &params);
        Ok((model.into(), FitResultPy::from(fit_result)))
    }
}

#[pymethods]
impl TreeGridPy {
    #[getter]
    pub fn get_scaling(&self) -> f64 {
        self.scaling
    }

    #[getter]
    pub fn get_splits<'py>(&'py self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        // Convert the reference to a PyList
        PyList::new(py, &self.0.splits)
    }

    #[getter]
    pub fn get_intervals<'py>(&'py self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        // Convert the reference to a PyList
        PyList::new(py, &self.0.intervals)
    }

    #[getter]
    pub fn get_grid_values<'py>(&'py self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        // Convert the reference to a PyList
        PyList::new(py, &self.grid_values)
    }

    #[pyo3(name = "predict")]
    pub fn _predict<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array();
        let y_hat = self.predict(x);
        Ok(y_hat.to_pyarray(py))
    }

    #[classmethod]
    #[pyo3(name = "fit")]
    pub fn _fit<'py>(
        _cls: &Bound<'_, PyType>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        n_iter: usize,
        split_try: usize,
        colsample_bytree: f64,
        complexity_penalty: f64,
        identification_strategy: usize,
        seed: u64,
    ) -> PyResult<(TreeGridPy, FitResultPy)> {
        let x = x.as_array();
        let y = y.as_array();
        let params = TreeGridParamsBuilder::new()
            .n_iter(n_iter)
            .split_strategy(
                SplitStrategyParamsBuilder::new()
                    .random_split()
                    .split_try(split_try)
                    .colsample_bytree(colsample_bytree)
                    .min_interval_samples(1)
                    .complexity_penalty(complexity_penalty)
                    .build(),
            )
            .identification_strategy(match identification_strategy {
                1 => IdentificationStrategyParams::L2,
                _ => IdentificationStrategyParams::None,
            })
            .build();
        let mut rng = StdRng::seed_from_u64(seed);
        let (fit_result, tg) = grid::fit(x.view(), y.view(), &params, &mut rng);
        Ok((tg.into(), FitResultPy::from(fit_result)))
    }
}

#[pymethods]
impl FitResultPy {
    fn __repr__(&self) -> String {
        format!(
            "FitResult(error={}, residuals={}, y_hat={})",
            self.err, self.residuals, self.y_hat
        )
    }
}

#[pymodule]
fn _tsl_onetensor(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TreeGridPy>()?;
    m.add_class::<FitResultPy>()?;
    m.add_class::<TSLOneTensorPy>()?;
    Ok(())
}
