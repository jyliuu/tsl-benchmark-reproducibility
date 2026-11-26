use ndarray::{ArrayView1, ArrayViewMut1};

const MAX_PROJECTION_ITER: usize = 10000;

pub fn reproject_grid_values_exact(
    labels: ArrayView1<f64>,
    mut y_hat: ArrayViewMut1<f64>,
    mut residuals: ArrayViewMut1<f64>,
    grid_values: &mut [Vec<f64>],
    boundaries: &[Vec<usize>],
    sorted_indices: &[Vec<usize>],
) -> f64 {
    let mut err = residuals.pow2().mean().unwrap();
    for _ in 0..MAX_PROJECTION_ITER {
        // TODO: make this faster using sbb and srb
        for (dim, curr_grid_values) in grid_values.iter_mut().enumerate() {
            let bounds = &boundaries[dim];
            let n = sorted_indices[dim].len();
            debug_assert_eq!(curr_grid_values.len(), bounds.len() + 1);

            let mut prev = 0usize;
            let mut gv_iter = curr_grid_values.iter_mut();

            for &b in bounds {
                let gv = gv_iter
                    .next()
                    .expect("grid value count must match intervals");
                let start = prev;
                let end = b;
                let mut numerator = 0.0;
                let mut denominator = 0.0;
                for i in start..end {
                    let idx = sorted_indices[dim][i];
                    numerator += residuals[idx] * y_hat[idx];
                    denominator += y_hat[idx] * y_hat[idx];
                }
                let v_hat = if denominator > 0.0 {
                    numerator / denominator + 1.0
                } else {
                    1.0
                };
                *gv *= v_hat;
                for i in start..end {
                    let idx = sorted_indices[dim][i];
                    y_hat[idx] *= v_hat;
                    residuals[idx] = labels[idx] - y_hat[idx];
                }
                prev = b;
            }

            // final interval: prev..n
            let gv = gv_iter
                .next()
                .expect("grid value count must match intervals");
            let start = prev;
            let end = n;
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for i in start..end {
                let idx = sorted_indices[dim][i];
                numerator += residuals[idx] * y_hat[idx];
                denominator += y_hat[idx] * y_hat[idx];
            }
            let v_hat = if denominator > 0.0 {
                numerator / denominator + 1.0
            } else {
                1.0
            };
            *gv *= v_hat;
            for i in start..end {
                let idx = sorted_indices[dim][i];
                y_hat[idx] *= v_hat;
                residuals[idx] = labels[idx] - y_hat[idx];
            }
        }

        let new_err = residuals.pow2().mean().unwrap();
        let diff = (new_err - err).abs();
        if diff < 1e-6 {
            break;
        }
        err = new_err;
    }
    err
}
