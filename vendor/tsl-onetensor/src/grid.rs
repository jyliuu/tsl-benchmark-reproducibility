use ndarray::{Array1, ArrayView2, Axis};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
pub mod action;
pub mod constraint;
pub mod fit;
pub mod identification;
mod reproject;

#[cfg(feature = "evo-logging")]
mod logging_helpers;
pub mod params;
pub mod reducer;
pub mod refinement;
pub mod splitting;
pub mod state;
use crate::FittedModel;

// Re-export TreeGridParams and related types
pub use fit::fit;
#[cfg(feature = "evo-logging")]
pub use fit::fit_with_logging;
#[cfg(feature = "evo-logging")]
pub use logging_helpers::{wrap_raw_events_with_context, RawLoggingEvent};
pub use params::{TreeGridParams, TreeGridParamsBuilder};

// Helper type for serializing interval tuples with null handling
type IntervalSerialized = Vec<Vec<Vec<Option<f64>>>>;

// Custom serialization for intervals that handles infinity as null
fn serialize_intervals<S>(
    intervals: &Vec<Vec<(f64, f64)>>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    let serialized: IntervalSerialized = intervals
        .iter()
        .map(|axis_intervals| {
            axis_intervals
                .iter()
                .map(|(left, right)| {
                    vec![
                        if *left == f64::NEG_INFINITY {
                            None
                        } else {
                            Some(*left)
                        },
                        if *right == f64::INFINITY {
                            None
                        } else {
                            Some(*right)
                        },
                    ]
                })
                .collect()
        })
        .collect();
    serialized.serialize(serializer)
}

// Custom deserialization for intervals that handles null as infinity
fn deserialize_intervals<'de, D>(deserializer: D) -> Result<Vec<Vec<(f64, f64)>>, D::Error>
where
    D: Deserializer<'de>,
{
    let serialized: IntervalSerialized = Deserialize::deserialize(deserializer)?;
    Ok(serialized
        .into_iter()
        .map(|axis_intervals| {
            axis_intervals
                .into_iter()
                .map(|pair| {
                    (
                        pair[0].unwrap_or(f64::NEG_INFINITY),
                        pair[1].unwrap_or(f64::INFINITY),
                    )
                })
                .collect()
        })
        .collect())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedTreeGrid {
    pub grid_values: Vec<Vec<f64>>,
    pub splits: Vec<Vec<f64>>,
    pub observation_counts: Vec<Vec<usize>>,
    #[serde(
        serialize_with = "serialize_intervals",
        deserialize_with = "deserialize_intervals"
    )]
    pub intervals: Vec<Vec<(f64, f64)>>,
    pub scaling: f64,
    pub signed_axis: Option<u8>,
}

impl FittedTreeGrid {
    pub fn new(
        grid_values: Vec<Vec<f64>>,
        splits: Vec<Vec<f64>>,
        observation_counts: Vec<Vec<usize>>,
        intervals: Vec<Vec<(f64, f64)>>,
        scaling: f64,
        signed_axis: Option<u8>,
    ) -> Self {
        Self {
            grid_values,
            splits,
            observation_counts,
            intervals,
            scaling,
            signed_axis,
        }
    }

    /// Optimized prediction for a single sample
    #[inline]
    pub fn predict_single_unscaled(&self, x: &[f64]) -> f64 {
        debug_assert_eq!(
            x.len(),
            self.splits.len(),
            "Input dimension must match tree grid dimension"
        );

        let mut product = 1.0;

        // Use dimension grid for faster lookups
        for (i, val) in x.iter().enumerate() {
            let col_idx = self.splits[i].partition_point(|&split| split <= *val);
            product *= self.grid_values[i][col_idx];
        }

        product
    }

    #[inline]
    pub fn predict_single(&self, x: &[f64]) -> f64 {
        self.scaling * self.predict_single_unscaled(x)
    }

    #[inline]
    pub fn predict_unscaled(&self, x: ArrayView2<f64>) -> Array1<f64> {
        let n_rows = x.nrows();
        let mut y_hat = Array1::zeros(n_rows);

        for (i, row) in x.axis_iter(Axis(0)).enumerate() {
            let row_slice = row.as_slice().unwrap();
            y_hat[i] = self.predict_single_unscaled(row_slice);
        }
        y_hat
    }

    /// Gets the grid value for a specific axis at a given coordinate value.
    /// This is used for projecting a tree grid onto a reference grid.
    ///
    /// # Arguments
    /// * `axis_idx` - The axis (dimension) index
    /// * `value` - The coordinate value to query
    ///
    /// # Returns
    /// The grid value for the interval containing `value` on the specified axis.
    pub fn get_value_at(&self, axis_idx: usize, value: f64) -> f64 {
        debug_assert!(axis_idx < self.splits.len(), "Axis index out of bounds");

        // Use binary search to find the interval containing value
        let col_idx = self.splits[axis_idx].partition_point(|&split| split <= value);

        // Ensure we don't go out of bounds
        let col_idx = col_idx.min(self.grid_values[axis_idx].len().saturating_sub(1));

        self.grid_values[axis_idx][col_idx]
    }
}

impl FittedModel for FittedTreeGrid {
    fn predict(&self, x: ArrayView2<f64>) -> Array1<f64> {
        self.scaling * self.predict_unscaled(x)
    }
}
