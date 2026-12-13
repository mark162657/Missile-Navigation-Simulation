use crate::astar;

pub fn cfa_search(
    fine_dem_slice: &[f32],
    fine_rows: usize,
    fine_cols: usize,
    coarse_dem_slice: &[f32],
    coarse_rows: usize,
    coarse_cols: usize,
    k: usize,
    mx_slice: &[f64],
    my_slice: &[f64],
    start: (usize, usize),
    end: (usize, usize),
    heuristic_weight: f32
) -> Vec<(usize, usize)> {

    // scale mx / my and start / end to coarse grid
    let coarse_mx: Vec<f64> = (0..coarse_rows)
        .map(|br| mx_slice[(br * k).min(fine_rows - 1)] * (k as f64))
        .collect();
    let coarse_my: Vec<f64> = (0..coarse_rows)
        .map(|br| my_slice[(br * k).min(fine_rows - 1)] * (k as f64))
        .collect();

    let coarse_start = (start.0 / k, start.1 / k);
    let coarse_end = (end.0 / k, end.1 / k);
    let rough_path = astar::search(coarse_dem_slice, coarse_rows, coarse_cols,
                                   &coarse_mx, &coarse_my, coarse_start, coarse_end,heuristic_weight);

    if rough_path.is_empty() {
        return Vec::new();
    }

    // record which block is allowed, so we can request from npy
    let mut allowed_block = vec![false; coarse_rows * coarse_cols];

    for &(br, bc) in &rough_path {
        allowed_block[br * coarse_cols + bc] = true;
    }

    for pair in rough_path.windows(2) {
        let (r1, c1) = pair[0];
        let (r2, c2) = pair[1];

        if r1 != r2 && c1 != c2 {
            allowed_block[r1 * coarse_cols + c2] = true;
            allowed_block[r2 * coarse_cols + c1] = true;
        }
    }

    // Stage 3: Fine A* restricted to the augmented coarse corridor
    astar::search_with_mask(
        fine_dem_slice,
        fine_rows,
        fine_cols,
        mx_slice,
        my_slice,
        start,
        end,
        heuristic_weight,
        Some((&allowed_block, coarse_cols, k)),
    )
}
