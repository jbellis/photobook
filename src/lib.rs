use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use std::cmp::{max, min};
use std::sync::{
    atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Rect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl Rect {
    fn x2(self) -> i32 {
        self.x + self.w
    }

    fn y2(self) -> i32 {
        self.y + self.h
    }

    fn contained_in(self, other: Rect) -> bool {
        self.x >= other.x
            && self.y >= other.y
            && self.x2() <= other.x2()
            && self.y2() <= other.y2()
    }

    fn intersects(self, other: Rect) -> bool {
        self.x < other.x2() && other.x < self.x2() && self.y < other.y2() && other.y < self.y2()
    }
}

#[derive(Clone, FromPyObject)]
#[pyo3(from_item_all)]
struct PyRect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl From<PyRect> for Rect {
    fn from(value: PyRect) -> Self {
        Self {
            x: value.x,
            y: value.y,
            w: value.w,
            h: value.h,
        }
    }
}

#[derive(Clone, FromPyObject)]
#[pyo3(from_item_all)]
struct PyConfig {
    page_w_grid: i32,
    page_h_grid: i32,
    page_margin_grid: i32,
    off_page_margin_grid: i32,
    crop_fraction: f64,
    page_time: f64,
}

#[derive(Clone, FromPyObject)]
#[pyo3(from_item_all)]
struct PyPhoto {
    photo_id: i32,
    inner_w_grid: i32,
    inner_h_grid: i32,
    outer_w_grid: i32,
    outer_h_grid: i32,
    protected_rects_grid: Vec<PyRect>,
}

#[derive(Clone)]
struct PhotoData {
    photo_id: i32,
    inner_w: i32,
    inner_h: i32,
    outer_w: i32,
    outer_h: i32,
    protected_rects: Vec<Rect>,
    protected_bounds: Rect,
}

impl From<PyPhoto> for PhotoData {
    fn from(value: PyPhoto) -> Self {
        let protected_rects: Vec<Rect> = value
            .protected_rects_grid
            .into_iter()
            .map(Rect::from)
            .collect();
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for rect in &protected_rects {
            min_x = min(min_x, rect.x);
            min_y = min(min_y, rect.y);
            max_x = max(max_x, rect.x2());
            max_y = max(max_y, rect.y2());
        }
        let protected_bounds = Rect {
            x: min_x,
            y: min_y,
            w: max(1, max_x - min_x),
            h: max(1, max_y - min_y),
        };
        Self {
            photo_id: value.photo_id,
            inner_w: value.inner_w_grid,
            inner_h: value.inner_h_grid,
            outer_w: value.outer_w_grid,
            outer_h: value.outer_h_grid,
            protected_rects,
            protected_bounds,
        }
    }
}

#[derive(Clone)]
struct Placement {
    photo_idx: usize,
    photo_id: i32,
    x: i32,
    y: i32,
    inner: Rect,
}

#[derive(Clone)]
struct SearchState {
    placements: Vec<Placement>,
    coverage_rows: Vec<u64>,
    protected_rows: Vec<u64>,
    coverage_count: i32,
    contact_score: i32,
}

impl SearchState {
    fn new(cfg: &PyConfig) -> Self {
        Self {
            placements: Vec::new(),
            coverage_rows: vec![0; cfg.page_h_grid as usize],
            protected_rows: vec![0; cfg.page_h_grid as usize],
            coverage_count: 0,
            contact_score: 0,
        }
    }
}

#[derive(Clone)]
struct FinalNode {
    state: SearchState,
    remaining: Vec<usize>,
    depth: usize,
}

#[derive(Clone)]
struct PoolNode {
    state: SearchState,
    remaining: Vec<usize>,
    depth: usize,
}

#[derive(Clone)]
struct PlacementResult {
    photo_id: i32,
    x: i32,
    y: i32,
}

#[derive(Clone)]
struct FinalBest {
    score: i64,
    placements: Vec<PlacementResult>,
}

#[derive(Clone)]
struct PoolBest {
    count: usize,
    placements: Vec<PlacementResult>,
}

fn live_rect(cfg: &PyConfig) -> Rect {
    Rect {
        x: cfg.page_margin_grid,
        y: cfg.page_margin_grid,
        w: cfg.page_w_grid - 2 * cfg.page_margin_grid,
        h: cfg.page_h_grid - 2 * cfg.page_margin_grid,
    }
}

fn row_mask(x0: i32, x1: i32) -> u64 {
    if x1 <= x0 {
        return 0;
    }
    let width = (x1 - x0) as u32;
    if width >= 64 {
        u64::MAX
    } else {
        ((1_u64 << width) - 1) << (x0 as u32)
    }
}

fn clipped_row_mask(rect: Rect, row: i32, width: i32) -> u64 {
    if row < rect.y || row >= rect.y2() {
        return 0;
    }
    let x0 = max(0, rect.x);
    let x1 = min(width, rect.x2());
    row_mask(x0, x1)
}

fn axis_overlap(a0: i32, a1: i32, b0: i32, b1: i32) -> i32 {
    max(0, min(a1, b1) - max(a0, b0))
}

fn edge_contact(inner: Rect, cfg: &PyConfig) -> i32 {
    let mut score = 0;
    if inner.x <= 0 && inner.x2() > 0 {
        score += axis_overlap(inner.y, inner.y2(), 0, cfg.page_h_grid);
    }
    if inner.x < cfg.page_w_grid && inner.x2() >= cfg.page_w_grid {
        score += axis_overlap(inner.y, inner.y2(), 0, cfg.page_h_grid);
    }
    if inner.y <= 0 && inner.y2() > 0 {
        score += axis_overlap(inner.x, inner.x2(), 0, cfg.page_w_grid);
    }
    if inner.y < cfg.page_h_grid && inner.y2() >= cfg.page_h_grid {
        score += axis_overlap(inner.x, inner.x2(), 0, cfg.page_w_grid);
    }
    score
}

fn pair_contact(a: Rect, b: Rect) -> i32 {
    let mut score = 0;
    if a.x == b.x2() {
        score += axis_overlap(a.y, a.y2(), b.y, b.y2());
    }
    if a.x2() == b.x {
        score += axis_overlap(a.y, a.y2(), b.y, b.y2());
    }
    if a.y == b.y2() {
        score += axis_overlap(a.x, a.x2(), b.x, b.x2());
    }
    if a.y2() == b.y {
        score += axis_overlap(a.x, a.x2(), b.x, b.x2());
    }
    score
}

fn valid_positions(photo: &PhotoData, cfg: &PyConfig) -> Vec<(i32, i32)> {
    let live = live_rect(cfg);
    let x_min = live.x - photo.protected_bounds.x;
    let x_max = live.x2() - photo.protected_bounds.x2();
    let y_min = live.y - photo.protected_bounds.y;
    let y_max = live.y2() - photo.protected_bounds.y2();

    let hard_x_min = -cfg.off_page_margin_grid;
    let hard_x_max = cfg.page_w_grid + cfg.off_page_margin_grid;
    let hard_y_min = -cfg.off_page_margin_grid;
    let hard_y_max = cfg.page_h_grid + cfg.off_page_margin_grid;

    let x0 = max(x_min, hard_x_min);
    let x1 = min(x_max, hard_x_max);
    let y0 = max(y_min, hard_y_min);
    let y1 = min(y_max, hard_y_max);

    let mut out = Vec::new();
    for y in y0..=y1 {
        for x in x0..=x1 {
            out.push((x, y));
        }
    }
    out
}

fn try_place(photo_idx: usize, photo: &PhotoData, state: &SearchState, cfg: &PyConfig, x: i32, y: i32) -> Option<SearchState> {
    let inner = Rect {
        x,
        y,
        w: photo.inner_w,
        h: photo.inner_h,
    };
    let live = live_rect(cfg);
    if !inner.intersects(live) {
        return None;
    }

    for rect in &photo.protected_rects {
        let shifted = Rect {
            x: inner.x + rect.x,
            y: inner.y + rect.y,
            w: rect.w,
            h: rect.h,
        };
        if !shifted.contained_in(live) {
            return None;
        }
    }

    for row in 0..cfg.page_h_grid {
        let mask = clipped_row_mask(inner, row, cfg.page_w_grid);
        if mask & state.protected_rows[row as usize] != 0 {
            return None;
        }
    }

    let mut next = state.clone();
    let placement = Placement {
        photo_idx,
        photo_id: photo.photo_id,
        x,
        y,
        inner,
    };
    let mut added_coverage = 0;
    for row in live.y..live.y2() {
        let mask = clipped_row_mask(inner, row, cfg.page_w_grid) & row_mask(live.x, live.x2());
        if mask == 0 {
            continue;
        }
        let existing = next.coverage_rows[row as usize];
        let delta = mask & !existing;
        added_coverage += delta.count_ones() as i32;
        next.coverage_rows[row as usize] = existing | mask;
    }
    next.coverage_count += added_coverage;

    for rect in &photo.protected_rects {
        let shifted = Rect {
            x: inner.x + rect.x,
            y: inner.y + rect.y,
            w: rect.w,
            h: rect.h,
        };
        for row in shifted.y..shifted.y2() {
            let mask = clipped_row_mask(shifted, row, cfg.page_w_grid);
            next.protected_rows[row as usize] |= mask;
        }
    }

    let mut contact = edge_contact(inner, cfg);
    for existing in &next.placements {
        contact += pair_contact(inner, existing.inner);
    }
    next.contact_score += contact;
    next.placements.push(placement);
    Some(next)
}

fn placement_results(state: &SearchState) -> Vec<PlacementResult> {
    state
        .placements
        .iter()
        .map(|placement| PlacementResult {
            photo_id: placement.photo_id,
            x: placement.x,
            y: placement.y,
        })
        .collect()
}

fn lex_better(lhs: &[PlacementResult], rhs: &[PlacementResult]) -> bool {
    for (a, b) in lhs.iter().zip(rhs.iter()) {
        let a_key = (a.photo_id, a.x, a.y);
        let b_key = (b.photo_id, b.x, b.y);
        if a_key != b_key {
            return a_key < b_key;
        }
    }
    lhs.len() < rhs.len()
}

fn update_final_best(best_score: &AtomicI64, best: &Mutex<Option<FinalBest>>, candidate_score: i64, state: &SearchState) {
    let should_consider = candidate_score >= best_score.load(Ordering::Relaxed);
    if !should_consider {
        return;
    }
    let placements = placement_results(state);
    let mut guard = best.lock().unwrap();
    let replace = match guard.as_ref() {
        None => true,
        Some(existing) if candidate_score > existing.score => true,
        Some(existing) if candidate_score == existing.score => lex_better(&placements, &existing.placements),
        _ => false,
    };
    if replace {
        best_score.store(candidate_score, Ordering::Relaxed);
        *guard = Some(FinalBest {
            score: candidate_score,
            placements,
        });
    }
}

fn update_pool_best(best_count: &AtomicUsize, best: &Mutex<Option<PoolBest>>, state: &SearchState) {
    let count = state.placements.len();
    if count < best_count.load(Ordering::Relaxed) {
        return;
    }
    let placements = placement_results(state);
    let mut guard = best.lock().unwrap();
    let replace = match guard.as_ref() {
        None => true,
        Some(existing) if count > existing.count => true,
        Some(existing) if count == existing.count => lex_better(&placements, &existing.placements),
        _ => false,
    };
    if replace {
        best_count.store(count, Ordering::Relaxed);
        *guard = Some(PoolBest { count, placements });
    }
}

fn deadline(cfg: &PyConfig) -> Option<Instant> {
    if cfg.page_time > 0.0 {
        Some(Instant::now() + Duration::from_secs_f64(cfg.page_time))
    } else {
        None
    }
}

fn time_exceeded(deadline: Option<Instant>) -> bool {
    match deadline {
        Some(limit) => Instant::now() >= limit,
        None => false,
    }
}

fn final_upper_bound(state: &SearchState, cfg: &PyConfig, remaining: usize) -> i64 {
    let live = live_rect(cfg);
    let live_area = (live.w * live.h) as i64;
    let max_contact = state.contact_score as i64 + (remaining as i64) * (4 * (cfg.page_w_grid + cfg.page_h_grid) as i64);
    live_area * 1000 + max_contact
}

fn final_dfs(
    photos: &[PhotoData],
    cfg: &PyConfig,
    node: FinalNode,
    deadline: Option<Instant>,
    best_score: &AtomicI64,
    best: &Mutex<Option<FinalBest>>,
) {
    if time_exceeded(deadline) {
        return;
    }
    if node.remaining.is_empty() {
        let score = (node.state.coverage_count as i64) * 1000 + (node.state.contact_score as i64);
        update_final_best(best_score, best, score, &node.state);
        return;
    }
    if final_upper_bound(&node.state, cfg, node.remaining.len()) < best_score.load(Ordering::Relaxed) {
        return;
    }

    for (branch_idx, photo_idx) in node.remaining.iter().enumerate() {
        let photo = &photos[*photo_idx];
        let mut next_remaining = node.remaining.clone();
        next_remaining.remove(branch_idx);
        for (x, y) in valid_positions(photo, cfg) {
            if let Some(next_state) = try_place(*photo_idx, photo, &node.state, cfg, x, y) {
                final_dfs(
                    photos,
                    cfg,
                    FinalNode {
                        state: next_state,
                        remaining: next_remaining.clone(),
                        depth: node.depth + 1,
                    },
                    deadline,
                    best_score,
                    best,
                );
            }
        }
    }
}

fn pool_dfs(
    photos: &[PhotoData],
    cfg: &PyConfig,
    node: PoolNode,
    required_ids: &[i32],
    deadline: Option<Instant>,
    best_count: &AtomicUsize,
    best: &Mutex<Option<PoolBest>>,
    cancel: &AtomicBool,
) {
    if cancel.load(Ordering::Relaxed) || time_exceeded(deadline) {
        return;
    }
    let current_ids: Vec<i32> = node.state.placements.iter().map(|placement| placement.photo_id).collect();
    let required_ok = required_ids.iter().all(|required| current_ids.contains(required));
    if required_ok {
        update_pool_best(best_count, best, &node.state);
        if node.state.placements.len() == photos.len() {
            cancel.store(true, Ordering::Relaxed);
            return;
        }
    }
    if node.state.placements.len() + node.remaining.len() < best_count.load(Ordering::Relaxed) {
        return;
    }

    for (branch_idx, photo_idx) in node.remaining.iter().enumerate() {
        let photo = &photos[*photo_idx];
        let mut next_remaining = node.remaining.clone();
        next_remaining.remove(branch_idx);
        for (x, y) in valid_positions(photo, cfg) {
            if let Some(next_state) = try_place(*photo_idx, photo, &node.state, cfg, x, y) {
                pool_dfs(
                    photos,
                    cfg,
                    PoolNode {
                        state: next_state,
                        remaining: next_remaining.clone(),
                        depth: node.depth + 1,
                    },
                    required_ids,
                    deadline,
                    best_count,
                    best,
                    cancel,
                );
            }
        }
    }
}

fn final_children(photos: &[PhotoData], cfg: &PyConfig, node: &FinalNode) -> Vec<FinalNode> {
    let mut children = Vec::new();
    for (branch_idx, photo_idx) in node.remaining.iter().enumerate() {
        let photo = &photos[*photo_idx];
        let mut next_remaining = node.remaining.clone();
        next_remaining.remove(branch_idx);
        for (x, y) in valid_positions(photo, cfg) {
            if let Some(next_state) = try_place(*photo_idx, photo, &node.state, cfg, x, y) {
                children.push(FinalNode {
                    state: next_state,
                    remaining: next_remaining.clone(),
                    depth: node.depth + 1,
                });
            }
        }
    }
    children
}

fn pool_children(photos: &[PhotoData], cfg: &PyConfig, node: &PoolNode) -> Vec<PoolNode> {
    let mut children = Vec::new();
    for (branch_idx, photo_idx) in node.remaining.iter().enumerate() {
        let photo = &photos[*photo_idx];
        let mut next_remaining = node.remaining.clone();
        next_remaining.remove(branch_idx);
        for (x, y) in valid_positions(photo, cfg) {
            if let Some(next_state) = try_place(*photo_idx, photo, &node.state, cfg, x, y) {
                children.push(PoolNode {
                    state: next_state,
                    remaining: next_remaining.clone(),
                    depth: node.depth + 1,
                });
            }
        }
    }
    children
}

fn target_frontier_tasks() -> usize {
    std::thread::available_parallelism()
        .map(|value| value.get() * 8)
        .unwrap_or(8)
}

fn build_final_frontier(photos: &[PhotoData], cfg: &PyConfig) -> Vec<FinalNode> {
    let mut frontier = vec![FinalNode {
        state: SearchState::new(cfg),
        remaining: (0..photos.len()).collect(),
        depth: 0,
    }];
    let target = target_frontier_tasks();
    while frontier.len() < target {
        let Some((idx, node)) = frontier
            .iter()
            .enumerate()
            .find(|(_, node)| !node.remaining.is_empty() && node.depth < 2)
            .map(|(idx, node)| (idx, node.clone()))
        else {
            break;
        };
        let children = final_children(photos, cfg, &node);
        frontier.remove(idx);
        if children.is_empty() {
            continue;
        }
        frontier.extend(children);
    }
    frontier
}

fn build_pool_frontier(photos: &[PhotoData], cfg: &PyConfig) -> Vec<PoolNode> {
    let mut frontier = vec![PoolNode {
        state: SearchState::new(cfg),
        remaining: (0..photos.len()).collect(),
        depth: 0,
    }];
    let target = target_frontier_tasks();
    while frontier.len() < target {
        let Some((idx, node)) = frontier
            .iter()
            .enumerate()
            .find(|(_, node)| !node.remaining.is_empty() && node.depth < 2)
            .map(|(idx, node)| (idx, node.clone()))
        else {
            break;
        };
        let children = pool_children(photos, cfg, &node);
        frontier.remove(idx);
        if children.is_empty() {
            continue;
        }
        frontier.extend(children);
    }
    frontier
}

#[pyfunction]
fn solve_final_page(py: Python<'_>, cfg: PyConfig, photos: Vec<PyPhoto>) -> PyResult<PyObject> {
    let photos: Vec<PhotoData> = photos.into_iter().map(PhotoData::from).collect();
    let frontier = build_final_frontier(&photos, &cfg);
    let deadline = deadline(&cfg);
    let best_score = Arc::new(AtomicI64::new(i64::MIN));
    let best = Arc::new(Mutex::new(None::<FinalBest>));

    frontier.into_par_iter().for_each(|node| {
        final_dfs(&photos, &cfg, node, deadline, &best_score, &best);
    });

    let out = PyDict::new(py);
    let placements = PyList::empty(py);
    if let Some(best) = best.lock().unwrap().as_ref() {
        for placement in &best.placements {
            let obj = PyDict::new(py);
            obj.set_item("photo_id", placement.photo_id)?;
            obj.set_item("x", placement.x)?;
            obj.set_item("y", placement.y)?;
            placements.append(obj)?;
        }
        out.set_item("score", best.score)?;
    } else {
        out.set_item("score", 0_i64)?;
    }
    out.set_item("placements", placements)?;
    Ok(out.into())
}

#[pyfunction]
fn solve_pool_page(
    py: Python<'_>,
    cfg: PyConfig,
    photos: Vec<PyPhoto>,
    required_ids: Vec<i32>,
    _satisfy_ids: Vec<i32>,
) -> PyResult<PyObject> {
    let photos: Vec<PhotoData> = photos.into_iter().map(PhotoData::from).collect();
    let frontier = build_pool_frontier(&photos, &cfg);
    let deadline = deadline(&cfg);
    let best_count = Arc::new(AtomicUsize::new(0));
    let best = Arc::new(Mutex::new(None::<PoolBest>));
    let cancel = Arc::new(AtomicBool::new(false));

    frontier.into_par_iter().for_each(|node| {
        pool_dfs(
            &photos,
            &cfg,
            node,
            &required_ids,
            deadline,
            &best_count,
            &best,
            &cancel,
        );
    });

    let out = PyDict::new(py);
    let placements = PyList::empty(py);
    let selected_ids = PyList::empty(py);
    if let Some(best) = best.lock().unwrap().as_ref() {
        for placement in &best.placements {
            let obj = PyDict::new(py);
            obj.set_item("photo_id", placement.photo_id)?;
            obj.set_item("x", placement.x)?;
            obj.set_item("y", placement.y)?;
            placements.append(obj)?;
            selected_ids.append(placement.photo_id)?;
        }
        out.set_item("selected_count", best.count)?;
    } else {
        out.set_item("selected_count", 0_usize)?;
    }
    out.set_item("placements", placements)?;
    out.set_item("selected_photo_ids", selected_ids)?;
    Ok(out.into())
}

#[pymodule]
fn _rust_solver(_py: Python<'_>, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve_final_page, m)?)?;
    m.add_function(wrap_pyfunction!(solve_pool_page, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> PyConfig {
        PyConfig {
            page_w_grid: 56,
            page_h_grid: 44,
            page_margin_grid: 2,
            off_page_margin_grid: 4,
            crop_fraction: 0.15,
            page_time: 0.0,
        }
    }

    fn photo() -> PhotoData {
        PhotoData {
            photo_id: 1,
            inner_w: 18,
            inner_h: 14,
            outer_w: 20,
            outer_h: 16,
            protected_rects: vec![Rect {
                x: 2,
                y: 2,
                w: 14,
                h: 10,
            }],
            protected_bounds: Rect {
                x: 2,
                y: 2,
                w: 14,
                h: 10,
            },
        }
    }

    #[test]
    fn valid_positions_allow_off_page_within_crop_threshold() {
        let positions = valid_positions(&photo(), &cfg());
        assert!(positions.contains(&(0, 0)));
        assert!(!positions.contains(&(0, -3)));
    }

    #[test]
    fn try_place_rejects_overlap_with_existing_protected_rows() {
        let cfg = cfg();
        let base = photo();
        let state = SearchState::new(&cfg);
        let placed = try_place(0, &base, &state, &cfg, 0, 0).unwrap();
        let overlapping = try_place(0, &base, &placed, &cfg, 10, 8);
        assert!(overlapping.is_none());
    }

    #[test]
    fn pair_contact_counts_touching_edges() {
        let a = Rect {
            x: 0,
            y: 0,
            w: 10,
            h: 8,
        };
        let b = Rect {
            x: 10,
            y: 2,
            w: 6,
            h: 8,
        };
        assert_eq!(pair_contact(a, b), 6);
    }
}
