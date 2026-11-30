use crate::astar;
use crate::cfa;
use memmap2::Mmap;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};

pub fn cfa_search (
    fine_dem_slice: &[f32],
    fine_rows: usize,
    fine_cols: usize,
    coarse_dem_slice: &[f32],
    coarse_rows: usize,
    coarse_cols: usize,
    start: (usize, usize),
    end: (usize, usize),
    heuristic_weight: f32
) -> Vec<(usize, usize)> {
    
}