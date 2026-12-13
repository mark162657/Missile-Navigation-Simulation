mod astar;
mod cfa;
mod hybrid_cfa;

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

#[pyfunction]
#[pyo3(signature = (dem, meters_per_x, meters_per_y, start, end, heuristic_weight=1.1))]
fn rs_pathfinder(
    dem: PyReadonlyArray2<'_, f32>,
    meters_per_x: PyReadonlyArray1<'_, f64>,
    meters_per_y: PyReadonlyArray1<'_, f64>,
    start: (usize, usize),
    end: (usize, usize),
    heuristic_weight: f32,
) -> PyResult<Vec<(usize, usize)>> {

    let view = dem.as_array();
    let (rows, cols) = view.dim();
    if start.0 >= rows || start.1 >= cols {
        return Err(pyo3::exceptions::PyValueError::new_err("start out of bounds"));
    }

    // turn dem, meters_per_x and meters_per_y into slices
    let dem_slice: &[f32] = dem
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("dem is not contiguous"))?;

    let mx_slice: &[f64] = meters_per_x
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("meters_per_x is not contiguous"))?;

    let my_slice: &[f64] = meters_per_y
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("meters_per_y is not contiguous"))?;

    Ok(astar::search(dem_slice, rows, cols, mx_slice, my_slice, start, end, heuristic_weight))
}

#[pyfunction]
#[pyo3(signature = (fine_dem, coarse_dem, k, meters_per_x, meters_per_y, start, end, heuristic_weight=1.1))]
fn rs_cfa_pathfinder(
    fine_dem: PyReadonlyArray2<'_, f32>,
    coarse_dem: PyReadonlyArray2<'_, f32>,
    k: usize,
    meters_per_x: PyReadonlyArray1<'_, f64>,
    meters_per_y: PyReadonlyArray1<'_, f64>,
    start: (usize, usize),
    end: (usize, usize),
    heuristic_weight: f32,
) -> PyResult<Vec<(usize, usize)>> {
    let (fine_rows, fine_cols) = fine_dem.as_array().dim();
    let (coarse_rows, coarse_cols) = coarse_dem.as_array().dim();

    if k == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("k must be >= 1"));
    }
    if start.0 >= fine_rows || start.1 >= fine_cols {
        return Err(pyo3::exceptions::PyValueError::new_err("start out of bounds"));
    }
    if end.0 >= fine_rows || end.1 >= fine_cols {
        return Err(pyo3::exceptions::PyValueError::new_err("end out of bounds"));
    }

    let fine_slice: &[f32] = fine_dem
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("fine_dem is not contiguous"))?;

    let coarse_slice: &[f32] = coarse_dem
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("coarse_dem is not contiguous"))?;

    let mx_slice: &[f64] = meters_per_x
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("meters_per_x is not contiguous"))?;

    let my_slice: &[f64] = meters_per_y
        .as_slice()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("meters_per_y is not contiguous"))?;

    Ok(cfa::cfa_search(
        fine_slice,
        fine_rows,
        fine_cols,
        coarse_slice,
        coarse_rows,
        coarse_cols,
        k,
        mx_slice,
        my_slice,
        start,
        end,
        heuristic_weight,
    ))
}

#[pymodule]
fn pathfinder(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rs_pathfinder, m)?)?;
    m.add_function(wrap_pyfunction!(rs_cfa_pathfinder, m)?)?;
    Ok(())
}