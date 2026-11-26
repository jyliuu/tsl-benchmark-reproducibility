use crate::grid::FittedTreeGrid;

pub fn align_signs_best_reference(
    grids: &[FittedTreeGrid],
    similarity_threshold: f64,
) -> (usize, Vec<Option<Vec<f64>>>) {
    let n_grids = grids.len();
    if n_grids == 0 {
        return (0, Vec::new());
    }

    let pairwise_ips = get_all_pairwise_inner_products(grids);

    let keep_count = ((1.0 - similarity_threshold) * n_grids as f64) as usize;
    let keep_count = keep_count.max(1).min(n_grids);
    let (reference_idx, threshold) = match choose_reference_index(&pairwise_ips, keep_count) {
        Some(rt) => rt,
        None => return (0, vec![None; n_grids]),
    };
    log::debug!("Reference index: {}", reference_idx);
    log::debug!("Threshold: {}", threshold);

    // Filter to top candidates and produce per-axis signs
    let inner_products_ref = &pairwise_ips[reference_idx];
    let candidate_indices = top_candidate_indices(inner_products_ref, keep_count);

    (
        reference_idx,
        build_aligned_signs(n_grids, inner_products_ref, &candidate_indices),
    )
}

fn choose_reference_index(
    pairwise_ips: &[Vec<Vec<f64>>],
    keep_count: usize,
) -> Option<(usize, f64)> {
    if pairwise_ips.is_empty() {
        return None;
    }

    let mut best: Option<(usize, f64)> = None;
    for (i, ips) in pairwise_ips.iter().enumerate() {
        // For each counterpart, take the worst-axis absolute similarity
        let worst_axis_mins: Vec<f64> = ips
            .iter()
            .map(|per_axis| {
                per_axis
                    .iter()
                    .map(|ip| ip.abs())
                    .min_by(|a, b| a.total_cmp(b))
                    .unwrap_or(0.0)
            })
            .collect();

        // we want to exclude the grids that have a really bad alignment by using keep_count
        let score = average_top_fraction(&worst_axis_mins, keep_count);
        match best {
            None => best = Some((i, score)),
            Some((_, best_score)) => {
                if score.total_cmp(&best_score).is_gt() {
                    best = Some((i, score));
                }
            }
        }
    }
    best
}

fn average_top_fraction(values: &[f64], keep_count: usize) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let sum: f64 = sorted.into_iter().take(keep_count).sum();
    sum / keep_count as f64
}

fn top_candidate_indices(inner_products_ref: &[Vec<f64>], keep_count: usize) -> Vec<usize> {
    let mut scored: Vec<(usize, f64)> = inner_products_ref
        .iter()
        .enumerate()
        .map(|(i, ips)| {
            let worst = ips
                .iter()
                .map(|v| v.abs())
                .min_by(|a, b| a.total_cmp(b))
                .unwrap_or(0.0);
            (i, worst)
        })
        .collect();

    scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    scored
        .into_iter()
        .take(keep_count)
        .map(|(i, _)| i)
        .collect()
}

fn build_aligned_signs(
    n_grids: usize,
    inner_products_ref: &[Vec<f64>],
    candidate_indices: &[usize],
) -> Vec<Option<Vec<f64>>> {
    use std::collections::HashSet;
    let keep_set: HashSet<usize> = candidate_indices.iter().copied().collect();
    (0..n_grids)
        .map(|i| {
            if keep_set.contains(&i) {
                Some(inner_products_ref[i].iter().map(|ip| ip.signum()).collect())
            } else {
                None
            }
        })
        .collect()
}

// Coordinate-ascent alignment removed. Best-reference alignment is the only strategy.

pub fn compute_inner_product_2_pointers(
    first_obs_count: &[usize],
    second_obs_count: &[usize],
    first_values: &[f64],
    second_values: &[f64],
) -> f64 {
    let mut inner_product = 0.0;
    let mut i = 0;
    let mut j = 0;

    // Track cumulative counts for both grids
    let mut cum_a = 0;
    let mut cum_b = 0;

    // Current interval boundaries
    let mut current_a = if !first_obs_count.is_empty() {
        first_obs_count[0]
    } else {
        0
    };
    let mut current_b = if !second_obs_count.is_empty() {
        second_obs_count[0]
    } else {
        0
    };

    while i < first_obs_count.len() && j < second_obs_count.len() {
        let overlap_start = cum_a.max(cum_b);
        let overlap_end = current_a.min(current_b);

        if overlap_end > overlap_start {
            let n_eff = overlap_end - overlap_start;
            inner_product += n_eff as f64 * first_values[i] * second_values[j];
        }

        // Move the pointer with the smaller current endpoint
        if current_a < current_b {
            i += 1;
            cum_a = current_a;
            current_a += first_obs_count.get(i).copied().unwrap_or(0);
        } else {
            j += 1;
            cum_b = current_b;
            current_b += second_obs_count.get(j).copied().unwrap_or(0);
        }
    }

    inner_product / first_obs_count.iter().sum::<usize>() as f64
}

pub fn get_all_pairwise_inner_products(tree_grids: &[FittedTreeGrid]) -> Vec<Vec<Vec<f64>>> {
    let n = tree_grids.len();
    if n == 0 {
        return Vec::new();
    }

    let num_axes = tree_grids[0].grid_values.len();
    let mut results = vec![vec![vec![0.0; num_axes]; n]; n];

    // Parallel iteration over upper triangle only
    tree_grids.iter().enumerate().for_each(|(i, grid_i)| {
        // Diagonal elements (self inner products)
        for axis in 0..num_axes {
            results[i][i][axis] = 1.0;
        }

        // Upper triangle elements
        tree_grids[i + 1..]
            .iter()
            .enumerate()
            .for_each(|(j_offset, grid_j)| {
                let j = i + 1 + j_offset;
                let ips: Vec<f64> = (0..num_axes)
                    .map(|axis| {
                        compute_inner_product_2_pointers(
                            &grid_i.observation_counts[axis],
                            &grid_j.observation_counts[axis],
                            &grid_i.grid_values[axis],
                            &grid_j.grid_values[axis],
                        )
                    })
                    .collect();

                // Mirror results
                results[i][j] = ips.clone();
                results[j][i] = ips;
            });
    });

    results
}
