use ndarray::ArrayView2;

use crate::grid::identification::l2_identify;
use crate::grid::FittedTreeGrid;

pub(super) fn arithmetic_mean_combiner(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

pub(super) fn median_combiner(values: &[f64]) -> f64 {
    let len = values.len();
    if len == 0 {
        return 0.0; // Handle empty array case
    }

    if len == 1 {
        return values[0]; // Single value case
    }

    // For small arrays, use partial sort which is more efficient
    if len <= 10 {
        let mut partial = values.to_vec();
        let mid = len / 2;

        // Use partial_sort which is O(n) instead of O(n log n)
        partial.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());

        if len.is_multiple_of(2) {
            // Even length - need to find the other middle element
            let max_of_lower = partial[..mid]
                .iter()
                .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            (max_of_lower + partial[mid]) / 2.0
        } else {
            partial[mid]
        }
    } else {
        // For larger arrays, use a more efficient selection algorithm
        // that doesn't need to allocate a new vector
        let mid = len / 2;

        // Clone only if necessary
        let mut v: Vec<f64> = values.to_vec();

        // Find the median using quickselect algorithm (O(n) average case)
        let (_, median_val, _) = v.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap());

        // large arrays precision not so important
        *median_val
    }
}

pub(super) fn arithmetic_geometric_mean_combiner(values: &[f64]) -> f64 {
    // Collect positive and negative values into vectors.
    let positive: Vec<f64> = values.iter().copied().filter(|v| *v >= 0.0).collect();
    let negative: Vec<f64> = values
        .iter()
        .copied()
        .filter(|v| *v < 0.0)
        .map(|v| -v)
        .collect();

    let positive_count = positive.len() as f64;
    let negative_count = negative.len() as f64;

    // Compute positive geometric mean stably via logs
    let positive_geom_mean = if positive_count > 0.0 {
        let log_sum_pos = positive.iter().map(|v| v.ln()).sum::<f64>();
        (log_sum_pos / positive_count).exp()
    } else {
        0.0
    };

    // Compute negative geometric mean stably via logs
    let negative_geom_mean = if negative_count > 0.0 {
        let log_sum_neg = negative.iter().map(|v| v.ln()).sum::<f64>();
        (log_sum_neg / negative_count).exp()
    } else {
        0.0
    };

    let total_count = positive_count + negative_count;
    if total_count == 0.0 {
        0.0 // Avoid division by zero if input is empty
    } else {
        (positive_count * positive_geom_mean - negative_count * negative_geom_mean) / total_count
    }
}

pub(super) fn geometric_mean_combiner(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let sign = values.iter().map(|v| v.signum()).sum::<f64>().signum();
    let log_sum = values.iter().map(|v| v.abs().ln()).sum::<f64>();
    let geom_mean = (log_sum / values.len() as f64).exp();
    sign * geom_mean
}

// --- Combination Logic ---

pub fn combine_into_single_tree_grid(
    grids: &[FittedTreeGrid],
    points: ArrayView2<f64>,
    aligned_signs: Vec<Option<Vec<f64>>>,
    combine_fn: fn(values: &[f64]) -> f64,
) -> (Vec<usize>, FittedTreeGrid) {
    log::debug!(
        "Combining grids with aligned signs, None's: {}/{}",
        aligned_signs.iter().filter(|s| s.is_none()).count(),
        aligned_signs.len()
    );
    let (candidate_grids, aligned_signs): (Vec<usize>, Vec<Vec<f64>>) = aligned_signs
        .into_iter()
        .enumerate()
        .filter(|(_, aligned_signs)| aligned_signs.is_some())
        .map(|(grid_id, aligned_signs)| (grid_id, aligned_signs.unwrap()))
        .collect::<(Vec<usize>, Vec<Vec<f64>>)>();

    let num_axes = grids[0].intervals.len();
    let mut combined_splits: Vec<Vec<f64>> = Vec::with_capacity(num_axes);
    let mut combined_intervals: Vec<Vec<(f64, f64)>> = Vec::with_capacity(num_axes);
    let mut combined_grid_values: Vec<Vec<f64>> = Vec::with_capacity(num_axes);
    let mut combined_observation_counts: Vec<Vec<usize>> = Vec::with_capacity(num_axes);

    for axis in 0..num_axes {
        // Collect and deduplicate splits
        let mut splits: Vec<f64> = candidate_grids
            .iter()
            .flat_map(|grid_id| grids[*grid_id].splits[axis].iter().copied()) // Avoid cloning, just copy f64
            .collect();

        splits.sort_by(|a, b| a.partial_cmp(b).unwrap());
        splits.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

        // Create new intervals
        let mut new_intervals: Vec<(f64, f64)> = Vec::new();
        if splits.is_empty() {
            new_intervals.push((f64::NEG_INFINITY, f64::INFINITY));
        } else {
            new_intervals.push((f64::NEG_INFINITY, splits[0]));
            for i in 0..splits.len() - 1 {
                new_intervals.push((splits[i], splits[i + 1]));
            }
            new_intervals.push((splits[splits.len() - 1], f64::INFINITY));
        }
        combined_intervals.push(new_intervals.clone()); // Store intervals for later use

        // Prepare to collect combined grid values for this axis
        let mut new_grid_values: Vec<f64> = Vec::with_capacity(new_intervals.len());

        // For each new interval, combine grid values from all treegrids
        for &(a, b) in &new_intervals {
            let mut values: Vec<f64> = Vec::with_capacity(candidate_grids.len());
            for (grid_id, aligned_signs) in candidate_grids.iter().zip(&aligned_signs) {
                let grid = &grids[*grid_id];
                // Efficiently find the grid value for the interval [a, b)
                for (interval_index, &(ia, ib)) in grid.intervals[axis].iter().enumerate() {
                    if a >= ia && b <= ib {
                        values.push(aligned_signs[axis] * grid.grid_values[axis][interval_index]);
                        break; // Move to the next grid after finding a value
                    }
                }
            }
            // Combine values by taking simple average (handle empty values case)
            let combined_val = if values.is_empty() {
                0.0 // Or handle as NaN, or based on domain knowledge
            } else {
                combine_fn(&values)
            };
            new_grid_values.push(combined_val);
        }
        combined_grid_values.push(new_grid_values);
        combined_splits.push(splits.clone());

        // Compute observation counts for the new intervals on this axis using a
        // sort-once + two-pointer sweep. Complexity: O(n log n + n + B).
        let mut counts: Vec<usize> = vec![0; new_intervals.len()];
        // Collect and sort the column's values once.
        let mut vals: Vec<f64> = points.column(axis).iter().copied().collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // Walk through sorted values and "advance" the split pointer. This produces
        // the same bin index as `partition_point(|&s| s <= v)` used in predict_single.
        let mut s_idx: usize = 0;
        let b_len = splits.len();
        for v in vals {
            while s_idx < b_len && v >= splits[s_idx] {
                s_idx += 1;
            }
            counts[s_idx] += 1;
        }
        combined_observation_counts.push(counts);
    }

    let scalings = candidate_grids
        .iter()
        .zip(aligned_signs)
        .map(|(grid_id, aligned_signs)| {
            grids[*grid_id].scaling * aligned_signs.iter().product::<f64>()
        })
        .collect::<Vec<f64>>();

    let mut combined_scaling = combine_fn(&scalings);
    let min_scaling = scalings
        .iter()
        .min_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap();
    let max_scaling = scalings
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap();
    log::info!("Scalings min: {}, max: {}", min_scaling, max_scaling);

    // Normalize the combined grid_values to have unit weighted L2 norm per dimension
    // This ensures that unscaled predictions have reasonable magnitude (close to 1)
    l2_identify(
        &mut combined_grid_values,
        &combined_observation_counts,
        &mut combined_scaling,
    );

    let combined_grid = FittedTreeGrid::new(
        combined_grid_values,
        combined_splits,
        combined_observation_counts,
        combined_intervals,
        combined_scaling,
        None, // TODO: Implement proper signed_axis handling for combined grids
    );
    (candidate_grids, combined_grid)
}
