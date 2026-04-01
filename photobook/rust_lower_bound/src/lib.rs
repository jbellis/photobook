use binpack2d::maxrects::{Heuristic, MaxRectsBin};
use binpack2d::Dimension;
use pyo3::prelude::*;

#[pyfunction]
fn pack_no_overlap(
    page_w: i32,
    page_h: i32,
    photos: Vec<(i32, i32, i32)>,
) -> PyResult<Vec<(i32, i32, i32, i32, i32)>> {
    if page_w <= 0 || page_h <= 0 {
        return Ok(Vec::new());
    }

    let mut bin = MaxRectsBin::with_capacity(page_w, page_h, photos.len());
    let dims: Vec<Dimension> = photos
        .iter()
        .filter_map(|(photo_id, width, height)| {
            if *width <= 0 || *height <= 0 || *width > page_w || *height > page_h {
                return None;
            }
            Some(Dimension::with_id(*photo_id as isize, *width, *height, 0))
        })
        .collect();

    let (inserted, _) = bin.insert_list(&dims, Heuristic::BottomLeftRule);
    let mut placements: Vec<(i32, i32, i32, i32, i32)> = inserted
        .into_iter()
        .map(|rect| {
            (
                rect.id() as i32,
                rect.x(),
                rect.y(),
                rect.width(),
                rect.height(),
            )
        })
        .collect();
    placements.sort_by(|a, b| a.2.cmp(&b.2).then(a.1.cmp(&b.1)).then(a.0.cmp(&b.0)));

    Ok(placements)
}

#[pymodule]
fn photobook_lower_bound(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pack_no_overlap, m)?)?;
    Ok(())
}
