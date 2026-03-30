use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashSet;
use std::time::{Duration, Instant};

const MAX_CANDIDATES_PER_PHOTO: usize = 12;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Rect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl Rect {
    fn x2(&self) -> i32 {
        self.x + self.w
    }

    fn y2(&self) -> i32 {
        self.y + self.h
    }

    fn contains(&self, other: &Rect) -> bool {
        self.x <= other.x
            && self.y <= other.y
            && self.x2() >= other.x2()
            && self.y2() >= other.y2()
    }

    fn intersects(&self, other: &Rect) -> bool {
        !(self.x2() <= other.x
            || other.x2() <= self.x
            || self.y2() <= other.y
            || other.y2() <= self.y)
    }
}

#[derive(Clone, Debug)]
struct PhotoSpec {
    photo_id: i32,
    inner_w: i32,
    inner_h: i32,
    core_x: i32,
    core_y: i32,
    core_w: i32,
    core_h: i32,
    score: i32,
    required: bool,
}

#[derive(Clone, Debug)]
struct Placement {
    photo_id: i32,
    inner_x: i32,
    inner_y: i32,
}

#[derive(Clone, Debug)]
struct SearchState {
    free_rects: Vec<Rect>,
    protected_rects: Vec<Rect>,
    placements: Vec<Placement>,
    selected_count: i32,
    score: i32,
}

#[derive(Clone, Debug)]
struct Candidate {
    core: Rect,
    leftover: i32,
    contact: i32,
}

#[derive(Clone, Debug)]
struct BestSolution {
    placements: Vec<(i32, i32, i32)>,
    selected_count: i32,
    score: i32,
}

fn edge_contact(rect: &Rect, page_w: i32, page_h: i32) -> i32 {
    let mut contact = 0;
    if rect.x == 0 {
        contact += rect.h;
    }
    if rect.y == 0 {
        contact += rect.w;
    }
    if rect.x2() == page_w {
        contact += rect.h;
    }
    if rect.y2() == page_h {
        contact += rect.w;
    }
    contact
}

fn prune_free_rects(rects: &mut Vec<Rect>) {
    rects.retain(|rect| rect.w > 0 && rect.h > 0);

    let mut i = 0;
    while i < rects.len() {
        let mut remove_i = false;
        let mut j = i + 1;
        while j < rects.len() {
            if rects[i].contains(&rects[j]) {
                rects.remove(j);
                continue;
            }
            if rects[j].contains(&rects[i]) {
                remove_i = true;
                break;
            }
            j += 1;
        }

        if remove_i {
            rects.remove(i);
        } else {
            i += 1;
        }
    }
}

fn subtract_free_rects(free_rects: &[Rect], used: &Rect) -> Vec<Rect> {
    let mut next = Vec::with_capacity(free_rects.len() + 4);

    for free in free_rects {
        if !free.intersects(used) {
            next.push(*free);
            continue;
        }

        if used.y > free.y {
            next.push(Rect {
                x: free.x,
                y: free.y,
                w: free.w,
                h: used.y - free.y,
            });
        }

        if used.y2() < free.y2() {
            next.push(Rect {
                x: free.x,
                y: used.y2(),
                w: free.w,
                h: free.y2() - used.y2(),
            });
        }

        let overlap_top = free.y.max(used.y);
        let overlap_bottom = free.y2().min(used.y2());

        if overlap_bottom > overlap_top {
            if used.x > free.x {
                next.push(Rect {
                    x: free.x,
                    y: overlap_top,
                    w: used.x - free.x,
                    h: overlap_bottom - overlap_top,
                });
            }

            if used.x2() < free.x2() {
                next.push(Rect {
                    x: used.x2(),
                    y: overlap_top,
                    w: free.x2() - used.x2(),
                    h: overlap_bottom - overlap_top,
                });
            }
        }
    }

    prune_free_rects(&mut next);
    next
}

fn generate_candidates(
    state: &SearchState,
    spec: &PhotoSpec,
    page_w: i32,
    page_h: i32,
) -> Vec<Candidate> {
    let mut seen = HashSet::new();
    let mut candidates = Vec::new();

    for free in &state.free_rects {
        if spec.core_w > free.w || spec.core_h > free.h {
            continue;
        }

        let positions = [
            (free.x, free.y),
            (free.x2() - spec.core_w, free.y),
            (free.x, free.y2() - spec.core_h),
            (free.x2() - spec.core_w, free.y2() - spec.core_h),
        ];

        for (core_x, core_y) in positions {
            if !seen.insert((core_x, core_y)) {
                continue;
            }

            let core = Rect {
                x: core_x,
                y: core_y,
                w: spec.core_w,
                h: spec.core_h,
            };
            let inner = Rect {
                x: core.x - spec.core_x,
                y: core.y - spec.core_y,
                w: spec.inner_w,
                h: spec.inner_h,
            };

            if state
                .protected_rects
                .iter()
                .any(|blocked| inner.intersects(blocked))
            {
                continue;
            }

            let leftover = (free.w - spec.core_w) * (free.h - spec.core_h);
            let contact = edge_contact(&core, page_w, page_h);
            candidates.push(Candidate {
                core,
                leftover,
                contact,
            });
        }
    }

    candidates.sort_by(|a, b| {
        a.leftover
            .cmp(&b.leftover)
            .then_with(|| b.contact.cmp(&a.contact))
            .then_with(|| a.core.y.cmp(&b.core.y))
            .then_with(|| a.core.x.cmp(&b.core.x))
    });

    if candidates.len() > MAX_CANDIDATES_PER_PHOTO {
        candidates.truncate(MAX_CANDIDATES_PER_PHOTO);
    }

    candidates
}

fn place_candidate(state: &SearchState, spec: &PhotoSpec, candidate: &Candidate) -> SearchState {
    let mut next = state.clone();
    next.free_rects = subtract_free_rects(&state.free_rects, &candidate.core);
    next.protected_rects.push(candidate.core);
    next.placements.push(Placement {
        photo_id: spec.photo_id,
        inner_x: candidate.core.x - spec.core_x,
        inner_y: candidate.core.y - spec.core_y,
    });
    next.selected_count += 1;
    next.score += spec.score;
    next
}

fn maybe_update_best(state: &SearchState, best: &mut BestSolution) {
    if state.selected_count > best.selected_count
        || (state.selected_count == best.selected_count && state.score > best.score)
    {
        best.selected_count = state.selected_count;
        best.score = state.score;
        best.placements = state
            .placements
            .iter()
            .map(|placement| (placement.photo_id, placement.inner_x, placement.inner_y))
            .collect();
    }
}

fn search(
    photos: &[PhotoSpec],
    index: usize,
    page_w: i32,
    page_h: i32,
    deadline: Instant,
    state: &SearchState,
    best: &mut BestSolution,
    aborted: &mut bool,
) {
    if *aborted {
        return;
    }

    if Instant::now() >= deadline {
        *aborted = true;
        maybe_update_best(state, best);
        return;
    }

    let remaining_count = (photos.len() - index) as i32;
    if state.selected_count + remaining_count < best.selected_count {
        return;
    }

    let remaining_score: i32 = photos[index..].iter().map(|photo| photo.score).sum();
    if state.selected_count + remaining_count == best.selected_count
        && state.score + remaining_score <= best.score
    {
        return;
    }

    if index == photos.len() {
        maybe_update_best(state, best);
        return;
    }

    let spec = &photos[index];
    let candidates = generate_candidates(state, spec, page_w, page_h);

    if spec.required && candidates.is_empty() {
        return;
    }

    for candidate in &candidates {
        let next_state = place_candidate(state, spec, candidate);
        search(
            photos,
            index + 1,
            page_w,
            page_h,
            deadline,
            &next_state,
            best,
            aborted,
        );
        if *aborted {
            return;
        }
    }

    if !spec.required {
        search(
            photos,
            index + 1,
            page_w,
            page_h,
            deadline,
            state,
            best,
            aborted,
        );
    }
}

#[pyfunction]
fn solve_page(
    page_w: i32,
    page_h: i32,
    photos: Vec<(i32, i32, i32, i32, i32, i32, i32, i32, bool)>,
    time_limit_ms: u64,
) -> PyResult<Vec<(i32, i32, i32)>> {
    if page_w <= 0 || page_h <= 0 {
        return Ok(Vec::new());
    }

    let mut specs = Vec::with_capacity(photos.len());
    for (photo_id, inner_w, inner_h, core_x, core_y, core_w, core_h, score, required) in photos {
        if inner_w <= 0 || inner_h <= 0 || core_w <= 0 || core_h <= 0 {
            if required {
                return Ok(Vec::new());
            }
            continue;
        }

        if core_x < 0
            || core_y < 0
            || core_x + core_w > inner_w
            || core_y + core_h > inner_h
        {
            return Err(PyValueError::new_err(format!(
                "invalid protected rect for photo_id={photo_id}: inner=({inner_w}x{inner_h}) core=({core_x},{core_y},{core_w},{core_h})"
            )));
        }

        if core_w > page_w || core_h > page_h {
            if required {
                return Ok(Vec::new());
            }
            continue;
        }

        specs.push(PhotoSpec {
            photo_id,
            inner_w,
            inner_h,
            core_x,
            core_y,
            core_w,
            core_h,
            score,
            required,
        });
    }

    let deadline = Instant::now()
        + Duration::from_millis(if time_limit_ms == 0 { 25 } else { time_limit_ms });

    let initial_state = SearchState {
        free_rects: vec![Rect {
            x: 0,
            y: 0,
            w: page_w,
            h: page_h,
        }],
        protected_rects: Vec::new(),
        placements: Vec::new(),
        selected_count: 0,
        score: 0,
    };

    let mut best = BestSolution {
        placements: Vec::new(),
        selected_count: -1,
        score: -1,
    };
    let mut aborted = false;

    search(
        &specs,
        0,
        page_w,
        page_h,
        deadline,
        &initial_state,
        &mut best,
        &mut aborted,
    );

    if best.selected_count < 0 {
        return Ok(Vec::new());
    }

    Ok(best.placements)
}

#[pymodule]
fn photobook_lower_bound(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve_page, m)?)?;
    Ok(())
}
