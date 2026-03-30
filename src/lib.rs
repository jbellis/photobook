use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use std::cmp::{max, min};
use std::collections::HashSet;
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
}

#[derive(Clone, Copy)]
struct PlacementBounds {
    x0: i32,
    x1: i32,
    y0: i32,
    y1: i32,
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
#[allow(dead_code)]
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
#[allow(dead_code)]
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
    protected_bounds: Rect,
    protected_row_masks: Vec<u64>,
}

#[derive(Clone)]
struct Placement {
    photo_id: i32,
    photo_ordinal: usize,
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
        let rows = cfg.page_h_grid as usize;
        Self {
            placements: Vec::new(),
            coverage_rows: vec![0; rows],
            protected_rows: vec![0; rows],
            coverage_count: 0,
            contact_score: 0,
        }
    }
}

#[derive(Clone)]
struct FinalNode {
    state: SearchState,
    remaining: Vec<usize>,
}

#[derive(Clone)]
struct PoolNode {
    state: SearchState,
    remaining: Vec<usize>,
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

const ROOT_SEED_CHUNK_SIZE: usize = 32;
const PARALLEL_SPLIT_PLACEMENT_COUNT: usize = 2;

fn live_rect(cfg: &PyConfig) -> Rect {
    Rect {
        x: cfg.page_margin_grid,
        y: cfg.page_margin_grid,
        w: cfg.page_w_grid - 2 * cfg.page_margin_grid,
        h: cfg.page_h_grid - 2 * cfg.page_margin_grid,
    }
}

fn bits_len_mask(len: usize) -> u64 {
    if len == 0 {
        0
    } else if len >= 64 {
        u64::MAX
    } else {
        (1_u64 << len) - 1
    }
}

fn row_mask(x0: i32, x1: i32) -> u64 {
    if x1 <= x0 {
        return 0;
    }
    let start = x0 as usize;
    let len = (x1 - x0) as usize;
    bits_len_mask(len) << start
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

fn build_protected_row_data(
    inner_h: i32,
    protected_rects: &[Rect],
) -> Vec<u64> {
    let mut row_masks = vec![0; inner_h as usize];
    for rect in protected_rects {
        assert!(rect.y >= 0 && rect.y2() <= inner_h);
        assert!(rect.x >= 0 && rect.x2() <= 64);
        let mask = row_mask(rect.x, rect.x2());
        for row in rect.y..rect.y2() {
            row_masks[row as usize] |= mask;
        }
    }
    row_masks
}

impl From<PyPhoto> for PhotoData {
    fn from(value: PyPhoto) -> Self {
        let protected_rects: Vec<Rect> = value
            .protected_rects_grid
            .into_iter()
            .map(Rect::from)
            .collect();
        assert!(
            !protected_rects.is_empty(),
            "protected_rects_grid must not be empty"
        );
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
        let protected_row_masks = build_protected_row_data(value.inner_h_grid, &protected_rects);
        Self {
            photo_id: value.photo_id,
            inner_w: value.inner_w_grid,
            inner_h: value.inner_h_grid,
            protected_bounds: Rect {
                x: min_x,
                y: min_y,
                w: max_x - min_x,
                h: max_y - min_y,
            },
            protected_row_masks,
        }
    }
}

fn placement_bounds(photo: &PhotoData, cfg: &PyConfig) -> Option<PlacementBounds> {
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
    if x0 > x1 || y0 > y1 {
        None
    } else {
        Some(PlacementBounds { x0, x1, y0, y1 })
    }
}

#[allow(dead_code)]
fn valid_positions(photo: &PhotoData, cfg: &PyConfig) -> Vec<(i32, i32)> {
    let Some(bounds) = placement_bounds(photo, cfg) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for y in bounds.y0..=bounds.y1 {
        for x in bounds.x0..=bounds.x1 {
            out.push((x, y));
        }
    }
    out
}

fn for_each_candidate_position<F: FnMut(i32, i32)>(
    photo: &PhotoData,
    state: &SearchState,
    cfg: &PyConfig,
    mut f: F,
) {
    let Some(bounds) = placement_bounds(photo, cfg) else {
        return;
    };
    for y in bounds.y0..=bounds.y1 {
        let row_start = max(0, y) as usize;
        let row_end = min(cfg.page_h_grid, y + photo.inner_h) as usize;
        let row_count = row_end - row_start;
        assert!(row_count > 0, "candidate span must overlap the page");
        let mut last_blocking_row = row_start;
        let mut x = bounds.x0;
        while x <= bounds.x1 {
            let mask = row_mask(max(0, x), min(cfg.page_w_grid, x + photo.inner_w));
            debug_assert!(mask != 0, "candidate span must overlap the page");

            let mut jumped = false;
            let start_offset = last_blocking_row - row_start;
            for offset in 0..row_count {
                let row = row_start + (start_offset + offset) % row_count;
                let overlap = state.protected_rows[row] & mask;
                if overlap == 0 {
                    continue;
                }
                let rightmost_overlap = 63_i32 - (overlap.leading_zeros() as i32);
                last_blocking_row = row;
                x = max(
                    x + 1,
                    rightmost_overlap + 1,
                );
                jumped = true;
                break;
            }
            if !jumped {
                f(x, y);
                x += 1;
            }
        }
    }
}

fn is_upper_left_seed(photo: &PhotoData, x: i32, y: i32) -> bool {
    x + photo.protected_bounds.x <= 2 && y + photo.protected_bounds.y <= 2
}

fn remove_index(remaining: &[usize], branch_idx: usize) -> Vec<usize> {
    let mut next = Vec::with_capacity(remaining.len().saturating_sub(1));
    next.extend_from_slice(&remaining[..branch_idx]);
    next.extend_from_slice(&remaining[branch_idx + 1..]);
    next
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

fn pack_prefix_entry(placement: &Placement, cfg: &PyConfig) -> u64 {
    let ordinal = placement.photo_ordinal as u64;
    let x = (placement.x + cfg.off_page_margin_grid) as u64;
    let y = (placement.y + cfg.off_page_margin_grid) as u64;
    assert!(ordinal < 64, "photo ordinal must fit in 6 bits");
    assert!(x < 64, "x position must fit in 6 bits");
    assert!(y < 64, "y position must fit in 6 bits");
    ordinal | (x << 6) | (y << 12)
}

fn third_prefix_key(state: &SearchState, cfg: &PyConfig) -> Option<u64> {
    if state.placements.len() != 3 {
        return None;
    }
    let mut entries = [0_u64; 3];
    for (idx, placement) in state.placements.iter().take(3).enumerate() {
        entries[idx] = pack_prefix_entry(placement, cfg);
    }
    entries.sort_unstable();
    Some(entries[0] | (entries[1] << 24) | (entries[2] << 48))
}

fn insert_third_prefix(
    prefixes: &Mutex<HashSet<u64>>,
    state: &SearchState,
    cfg: &PyConfig,
) -> bool {
    let Some(key) = third_prefix_key(state, cfg) else {
        return true;
    };
    prefixes.lock().unwrap().insert(key)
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

fn final_best_better(candidate: &FinalBest, existing: &FinalBest) -> bool {
    candidate.score > existing.score
        || (candidate.score == existing.score && lex_better(&candidate.placements, &existing.placements))
}

fn merge_final_best(lhs: Option<FinalBest>, rhs: Option<FinalBest>) -> Option<FinalBest> {
    match (lhs, rhs) {
        (None, None) => None,
        (Some(best), None) | (None, Some(best)) => Some(best),
        (Some(left), Some(right)) => {
            if final_best_better(&left, &right) {
                Some(left)
            } else {
                Some(right)
            }
        }
    }
}

fn pool_best_better(candidate: &PoolBest, existing: &PoolBest) -> bool {
    candidate.count > existing.count
        || (candidate.count == existing.count && lex_better(&candidate.placements, &existing.placements))
}

fn merge_pool_best(lhs: Option<PoolBest>, rhs: Option<PoolBest>) -> Option<PoolBest> {
    match (lhs, rhs) {
        (None, None) => None,
        (Some(best), None) | (None, Some(best)) => Some(best),
        (Some(left), Some(right)) => {
            if pool_best_better(&left, &right) {
                Some(left)
            } else {
                Some(right)
            }
        }
    }
}

fn update_local_final_best(local_best: &mut Option<FinalBest>, state: &SearchState, candidate_score: i64) {
    let candidate = FinalBest {
        score: candidate_score,
        placements: placement_results(state),
    };
    match local_best.as_ref() {
        None => *local_best = Some(candidate),
        Some(existing) if final_best_better(&candidate, existing) => *local_best = Some(candidate),
        _ => {}
    }
}

fn update_local_pool_best(local_best: &mut Option<PoolBest>, state: &SearchState) {
    let candidate = PoolBest {
        count: state.placements.len(),
        placements: placement_results(state),
    };
    match local_best.as_ref() {
        None => *local_best = Some(candidate),
        Some(existing) if pool_best_better(&candidate, existing) => *local_best = Some(candidate),
        _ => {}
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
    let max_contact =
        state.contact_score as i64 + (remaining as i64) * (4 * (cfg.page_w_grid + cfg.page_h_grid) as i64);
    live_area * 1000 + max_contact
}

fn shift_row_mask(mask: u64, x: i32, width: i32) -> u64 {
    if mask == 0 {
        return 0;
    }
    let width_mask = bits_len_mask(width as usize);
    if x >= 0 {
        let shift = x as u32;
        if shift >= 64 {
            0
        } else {
            (mask << shift) & width_mask
        }
    } else {
        let shift = (-x) as u32;
        if shift >= 64 {
            0
        } else {
            mask >> shift
        }
    }
}

#[inline(never)]
fn apply_coverage_update(state: &SearchState, inner: Rect, live: Rect, rows: &mut [u64]) -> i32 {
    let start = max(inner.y, live.y);
    let end = min(inner.y2(), live.y2());
    if end <= start {
        return 0;
    }
    let mask = row_mask(max(inner.x, live.x), min(inner.x2(), live.x2()));
    if mask == 0 {
        return 0;
    }
    let mut added = 0;
    for row in start..end {
        let idx = row as usize;
        let existing = state.coverage_rows[idx];
        let updated = existing | mask;
        added += (updated & !existing).count_ones() as i32;
        rows[idx] = updated;
    }
    added
}

#[inline(never)]
fn apply_protected_update(photo: &PhotoData, inner: Rect, cfg: &PyConfig, rows: &mut [u64]) {
    for (rel_y, &mask) in photo.protected_row_masks.iter().enumerate() {
        if mask == 0 {
            continue;
        }
        let page_row = inner.y + rel_y as i32;
        rows[page_row as usize] |= shift_row_mask(mask, inner.x, cfg.page_w_grid);
    }
}

#[inline(never)]
fn compute_contact_delta(state: &SearchState, inner: Rect, cfg: &PyConfig) -> i32 {
    let mut contact = edge_contact(inner, cfg);
    for existing in &state.placements {
        contact += pair_contact(inner, existing.inner);
    }
    contact
}

#[inline(never)]
fn build_child_state(
    photo_ordinal: usize,
    photo: &PhotoData,
    state: &SearchState,
    inner: Rect,
    cfg: &PyConfig,
) -> SearchState {
    let live = live_rect(cfg);
    let mut coverage_rows = state.coverage_rows.clone();
    let added_coverage = apply_coverage_update(state, inner, live, &mut coverage_rows);
    let mut protected_rows = state.protected_rows.clone();
    apply_protected_update(photo, inner, cfg, &mut protected_rows);
    let mut placements = state.placements.clone();
    placements.push(Placement {
        photo_id: photo.photo_id,
        photo_ordinal,
        x: inner.x,
        y: inner.y,
        inner,
    });
    SearchState {
        placements,
        coverage_rows,
        protected_rows,
        coverage_count: state.coverage_count + added_coverage,
        contact_score: state.contact_score + compute_contact_delta(state, inner, cfg),
    }
}

fn final_dfs(
    photos: &[PhotoData],
    cfg: &PyConfig,
    node: FinalNode,
    deadline: Option<Instant>,
    best_score: &AtomicI64,
    third_prefixes: &Mutex<HashSet<u64>>,
    local_best: &mut Option<FinalBest>,
) {
    if time_exceeded(deadline) {
        return;
    }
    if node.remaining.is_empty() {
        let score = (node.state.coverage_count as i64) * 1000 + (node.state.contact_score as i64);
        update_local_final_best(local_best, &node.state, score);
        best_score.fetch_max(score, Ordering::Relaxed);
        return;
    }
    if final_upper_bound(&node.state, cfg, node.remaining.len()) < best_score.load(Ordering::Relaxed) {
        return;
    }

    if node.state.placements.len() == PARALLEL_SPLIT_PLACEMENT_COUNT {
        let mut children = Vec::new();
        for (branch_idx, photo_idx) in node.remaining.iter().enumerate() {
            let photo = &photos[*photo_idx];
            let next_remaining = remove_index(&node.remaining, branch_idx);
            for_each_candidate_position(photo, &node.state, cfg, |x, y| {
                let inner = Rect {
                    x,
                    y,
                    w: photo.inner_w,
                    h: photo.inner_h,
                };
                let next_state = build_child_state(*photo_idx, photo, &node.state, inner, cfg);
                if !insert_third_prefix(third_prefixes, &next_state, cfg) {
                    return;
                }
                children.push(FinalNode {
                    state: next_state,
                    remaining: next_remaining.clone(),
                });
            });
        }
        let branch_best = children
            .par_chunks(ROOT_SEED_CHUNK_SIZE)
            .map(|chunk| {
                let mut chunk_best = None;
                for child in chunk {
                    final_dfs(
                        photos,
                        cfg,
                        child.clone(),
                        deadline,
                        best_score,
                        third_prefixes,
                        &mut chunk_best,
                    );
                }
                chunk_best
            })
            .reduce(|| None, merge_final_best);
        if let Some(best) = branch_best {
            match local_best.as_ref() {
                None => *local_best = Some(best),
                Some(existing) if final_best_better(&best, existing) => *local_best = Some(best),
                _ => {}
            }
        }
        return;
    }

    for (branch_idx, photo_idx) in node.remaining.iter().enumerate() {
        let photo = &photos[*photo_idx];
        let next_remaining = remove_index(&node.remaining, branch_idx);
        for_each_candidate_position(photo, &node.state, cfg, |x, y| {
            let inner = Rect {
                x,
                y,
                w: photo.inner_w,
                h: photo.inner_h,
            };
            let next_state = build_child_state(*photo_idx, photo, &node.state, inner, cfg);
            if !insert_third_prefix(third_prefixes, &next_state, cfg) {
                return;
            }
            final_dfs(
                photos,
                cfg,
                FinalNode {
                    state: next_state,
                    remaining: next_remaining.clone(),
                },
                deadline,
                best_score,
                third_prefixes,
                local_best,
            );
        });
    }
}

fn pool_dfs(
    photos: &[PhotoData],
    cfg: &PyConfig,
    node: PoolNode,
    required_ids: &[i32],
    deadline: Option<Instant>,
    best_count: &AtomicUsize,
    third_prefixes: &Mutex<HashSet<u64>>,
    local_best: &mut Option<PoolBest>,
    cancel: &AtomicBool,
) {
    if cancel.load(Ordering::Relaxed) || time_exceeded(deadline) {
        return;
    }
    let required_ok = required_ids
        .iter()
        .all(|required| node.state.placements.iter().any(|placement| placement.photo_id == *required));
    if required_ok {
        update_local_pool_best(local_best, &node.state);
        best_count.fetch_max(node.state.placements.len(), Ordering::Relaxed);
        if node.state.placements.len() == photos.len() {
            cancel.store(true, Ordering::Relaxed);
            return;
        }
    }
    if node.state.placements.len() + node.remaining.len() < best_count.load(Ordering::Relaxed) {
        return;
    }

    if node.state.placements.len() == PARALLEL_SPLIT_PLACEMENT_COUNT {
        let mut children = Vec::new();
        for (branch_idx, photo_idx) in node.remaining.iter().enumerate() {
            let photo = &photos[*photo_idx];
            let next_remaining = remove_index(&node.remaining, branch_idx);
            for_each_candidate_position(photo, &node.state, cfg, |x, y| {
                let inner = Rect {
                    x,
                    y,
                    w: photo.inner_w,
                    h: photo.inner_h,
                };
                let next_state = build_child_state(*photo_idx, photo, &node.state, inner, cfg);
                if !insert_third_prefix(third_prefixes, &next_state, cfg) {
                    return;
                }
                children.push(PoolNode {
                    state: next_state,
                    remaining: next_remaining.clone(),
                });
            });
        }
        let branch_best = children
            .par_chunks(ROOT_SEED_CHUNK_SIZE)
            .map(|chunk| {
                let mut chunk_best = None;
                for child in chunk {
                    pool_dfs(
                        photos,
                        cfg,
                        child.clone(),
                        required_ids,
                        deadline,
                        best_count,
                        third_prefixes,
                        &mut chunk_best,
                        cancel,
                    );
                }
                chunk_best
            })
            .reduce(|| None, merge_pool_best);
        if let Some(best) = branch_best {
            match local_best.as_ref() {
                None => *local_best = Some(best),
                Some(existing) if pool_best_better(&best, existing) => *local_best = Some(best),
                _ => {}
            }
        }
        return;
    }

    for (branch_idx, photo_idx) in node.remaining.iter().enumerate() {
        let photo = &photos[*photo_idx];
        let next_remaining = remove_index(&node.remaining, branch_idx);
        for_each_candidate_position(photo, &node.state, cfg, |x, y| {
            let inner = Rect {
                x,
                y,
                w: photo.inner_w,
                h: photo.inner_h,
            };
            let next_state = build_child_state(*photo_idx, photo, &node.state, inner, cfg);
            if !insert_third_prefix(third_prefixes, &next_state, cfg) {
                return;
            }
            pool_dfs(
                photos,
                cfg,
                PoolNode {
                    state: next_state,
                    remaining: next_remaining.clone(),
                },
                required_ids,
                deadline,
                best_count,
                third_prefixes,
                local_best,
                cancel,
            );
        });
    }
}

fn initial_final_seeds(photos: &[PhotoData], cfg: &PyConfig) -> Vec<FinalNode> {
    let root = SearchState::new(cfg);
    let all_indices: Vec<usize> = (0..photos.len()).collect();
    let by_photo: Vec<Vec<FinalNode>> = (0..photos.len())
        .into_par_iter()
        .map(|photo_idx| {
            let photo = &photos[photo_idx];
            let remaining = remove_index(&all_indices, photo_idx);
            let mut seeds = Vec::new();
            for_each_candidate_position(photo, &root, cfg, |x, y| {
                if !is_upper_left_seed(photo, x, y) {
                    return;
                }
                let inner = Rect {
                    x,
                    y,
                    w: photo.inner_w,
                    h: photo.inner_h,
                };
                seeds.push(FinalNode {
                    state: build_child_state(photo_idx, photo, &root, inner, cfg),
                    remaining: remaining.clone(),
                });
            });
            seeds
        })
        .collect();
    by_photo.into_iter().flatten().collect()
}

fn initial_pool_seeds(photos: &[PhotoData], cfg: &PyConfig) -> Vec<PoolNode> {
    let root = SearchState::new(cfg);
    let all_indices: Vec<usize> = (0..photos.len()).collect();
    let by_photo: Vec<Vec<PoolNode>> = (0..photos.len())
        .into_par_iter()
        .map(|photo_idx| {
            let photo = &photos[photo_idx];
            let remaining = remove_index(&all_indices, photo_idx);
            let mut seeds = Vec::new();
            for_each_candidate_position(photo, &root, cfg, |x, y| {
                if !is_upper_left_seed(photo, x, y) {
                    return;
                }
                let inner = Rect {
                    x,
                    y,
                    w: photo.inner_w,
                    h: photo.inner_h,
                };
                seeds.push(PoolNode {
                    state: build_child_state(photo_idx, photo, &root, inner, cfg),
                    remaining: remaining.clone(),
                });
            });
            seeds
        })
        .collect();
    by_photo.into_iter().flatten().collect()
}

#[pyfunction]
fn solve_final_page(py: Python<'_>, cfg: PyConfig, photos: Vec<PyPhoto>) -> PyResult<PyObject> {
    let photos: Vec<PhotoData> = photos.into_iter().map(PhotoData::from).collect();
    let seeds = initial_final_seeds(&photos, &cfg);
    let deadline = deadline(&cfg);
    let best_score = Arc::new(AtomicI64::new(i64::MIN));
    let third_prefixes = Arc::new(Mutex::new(HashSet::new()));

    let best = seeds
        .par_chunks(ROOT_SEED_CHUNK_SIZE)
        .map(|chunk| {
            let mut local_best = None;
            for node in chunk {
                final_dfs(
                    &photos,
                    &cfg,
                    node.clone(),
                    deadline,
                    &best_score,
                    &third_prefixes,
                    &mut local_best,
                );
            }
            local_best
        })
        .reduce(|| None, merge_final_best);

    let out = PyDict::new(py);
    let placements = PyList::empty(py);
    if let Some(best) = best.as_ref() {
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
) -> PyResult<PyObject> {
    let photos: Vec<PhotoData> = photos.into_iter().map(PhotoData::from).collect();
    let seeds = initial_pool_seeds(&photos, &cfg);
    let deadline = deadline(&cfg);
    let best_count = Arc::new(AtomicUsize::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    let third_prefixes = Arc::new(Mutex::new(HashSet::new()));

    let best = seeds
        .par_chunks(ROOT_SEED_CHUNK_SIZE)
        .map(|chunk| {
            let mut local_best = None;
            for node in chunk {
                pool_dfs(
                    &photos,
                    &cfg,
                    node.clone(),
                    &required_ids,
                    deadline,
                    &best_count,
                    &third_prefixes,
                    &mut local_best,
                    &cancel,
                );
            }
            local_best
        })
        .reduce(|| None, merge_pool_best);

    let out = PyDict::new(py);
    let placements = PyList::empty(py);
    let selected_ids = PyList::empty(py);
    if let Some(best) = best.as_ref() {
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
        let protected_rects = vec![Rect {
            x: 2,
            y: 2,
            w: 14,
            h: 10,
        }];
        let protected_row_masks = build_protected_row_data(14, &protected_rects);
        PhotoData {
            photo_id: 1,
            inner_w: 18,
            inner_h: 14,
            protected_bounds: Rect {
                x: 2,
                y: 2,
                w: 14,
                h: 10,
            },
            protected_row_masks,
        }
    }

    #[test]
    fn valid_positions_allow_off_page_within_crop_threshold() {
        let positions = valid_positions(&photo(), &cfg());
        assert!(positions.contains(&(0, 0)));
        assert!(!positions.contains(&(0, -3)));
    }

    #[test]
    fn protected_row_masks_are_precomputed() {
        let photo = photo();
        assert_eq!(photo.protected_row_masks[0], 0);
        assert_eq!(photo.protected_row_masks[2], row_mask(2, 16));
        assert_eq!(photo.protected_row_masks[2], row_mask(2, 16));
    }

    #[test]
    fn candidate_positions_skip_overlapping_x_ranges() {
        let cfg = cfg();
        let base = photo();
        let root = SearchState::new(&cfg);
        let placed = build_child_state(
            0,
            &base,
            &root,
            Rect {
                x: 0,
                y: 0,
                w: base.inner_w,
                h: base.inner_h,
            },
            &cfg,
        );
        let mut candidates = Vec::new();
        for_each_candidate_position(&base, &placed, &cfg, |x, y| candidates.push((x, y)));
        assert!(!candidates.contains(&(0, 0)));
        assert!(!candidates.contains(&(15, 0)));
        assert!(candidates.contains(&(16, 0)));
    }

    #[test]
    fn third_prefix_key_is_order_invariant() {
        let cfg = cfg();
        let state_a = SearchState {
            placements: vec![
                Placement {
                    photo_id: 10,
                    photo_ordinal: 1,
                    x: 0,
                    y: 0,
                    inner: Rect { x: 0, y: 0, w: 1, h: 1 },
                },
                Placement {
                    photo_id: 11,
                    photo_ordinal: 2,
                    x: 6,
                    y: 0,
                    inner: Rect { x: 6, y: 0, w: 1, h: 1 },
                },
                Placement {
                    photo_id: 12,
                    photo_ordinal: 3,
                    x: 12,
                    y: 0,
                    inner: Rect { x: 12, y: 0, w: 1, h: 1 },
                },
            ],
            coverage_rows: vec![0; cfg.page_h_grid as usize],
            protected_rows: vec![0; cfg.page_h_grid as usize],
            coverage_count: 0,
            contact_score: 0,
        };
        let state_b = SearchState {
            placements: vec![
                state_a.placements[1].clone(),
                state_a.placements[0].clone(),
                state_a.placements[2].clone(),
            ],
            coverage_rows: vec![0; cfg.page_h_grid as usize],
            protected_rows: vec![0; cfg.page_h_grid as usize],
            coverage_count: 0,
            contact_score: 0,
        };
        assert_eq!(third_prefix_key(&state_a, &cfg), third_prefix_key(&state_b, &cfg));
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

    #[test]
    fn initial_seeds_are_anchored_to_upper_left() {
        let cfg = cfg();
        let anchored = PhotoData {
            photo_id: 2,
            inner_w: 18,
            inner_h: 14,
            protected_bounds: Rect {
                x: 4,
                y: 3,
                w: 12,
                h: 9,
            },
            protected_row_masks: build_protected_row_data(
                14,
                &[Rect {
                    x: 4,
                    y: 3,
                    w: 12,
                    h: 9,
                }],
            ),
        };
        let protected = anchored.protected_bounds;
        let seeds = initial_final_seeds(&[anchored], &cfg);
        assert!(!seeds.is_empty());
        for seed in seeds {
            let placement = &seed.state.placements[0];
            assert!(placement.x + protected.x <= cfg.page_margin_grid);
            assert!(placement.y + protected.y <= cfg.page_margin_grid);
        }
    }
}
