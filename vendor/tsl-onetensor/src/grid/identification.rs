pub fn l2_identify(
    grid_values: &mut [Vec<f64>],
    observation_counts: &[Vec<usize>],
    scaling: &mut f64,
) {
    const EPS: f64 = 1e-12;

    for dim in 0..grid_values.len() {
        let curr_weights = &observation_counts[dim];
        let curr_grid_values = &mut grid_values[dim];

        let weights_sum: f64 = curr_weights.iter().sum::<usize>() as f64;

        let l2_weighted_norm = curr_grid_values
            .iter()
            .zip(curr_weights.iter())
            .map(|(&x, &w)| x.powi(2) * w as f64)
            .sum::<f64>();

        if l2_weighted_norm <= EPS || weights_sum <= EPS {
            continue;
        }

        let scale = (l2_weighted_norm / weights_sum).sqrt();

        curr_grid_values.iter_mut().for_each(|x| *x /= scale);
        *scaling *= scale;
    }
}
