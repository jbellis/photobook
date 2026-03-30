use pyo3::prelude::*;

#[derive(Copy, Clone, Eq, PartialEq)]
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

    fn area(&self) -> i32 {
        self.w * self.h
    }

    fn intersects(&self, other: &Rect) -> bool {
        !(self.x2() <= other.x
            || other.x2() <= self.x
            || self.y2() <= other.y
            || other.y2() <= self.y)
    }
}

fn split_free_rect(free: Rect, placed: Rect) -> Vec<Rect> {
    if !free.intersects(&placed) {
        return vec![free];
    }

    let mut out: Vec<Rect> = Vec::new();
    if placed.x > free.x && placed.x < free.x2() {
        out.push(Rect {
            x: free.x,
            y: free.y,
            w: placed.x - free.x,
            h: free.h,
        });
    }
    if placed.x2() < free.x2() && placed.x2() > free.x {
        out.push(Rect {
            x: placed.x2(),
            y: free.y,
            w: free.x2() - placed.x2(),
            h: free.h,
        });
    }
    if placed.y > free.y && placed.y < free.y2() {
        out.push(Rect {
            x: free.x,
            y: free.y,
            w: free.w,
            h: placed.y - free.y,
        });
    }
    if placed.y2() < free.y2() && placed.y2() > free.y {
        out.push(Rect {
            x: free.x,
            y: placed.y2(),
            w: free.w,
            h: free.y2() - placed.y2(),
        });
    }
    out
}

fn prune_free_rects(mut free_rects: Vec<Rect>) -> Vec<Rect> {
    free_rects.retain(|r| r.area() > 0);
    let mut kept: Vec<Rect> = Vec::new();

    'candidate: for (idx, rect) in free_rects.iter().copied().enumerate() {
        for (other_idx, other) in free_rects.iter().copied().enumerate() {
            if idx == other_idx {
                continue;
            }
            if rect.area() <= 0 {
                continue 'candidate;
            }
            if other.area() <= 0 {
                continue;
            }
            if rect.x >= other.x
                && rect.y >= other.y
                && rect.x2() <= other.x2()
                && rect.y2() <= other.y2()
            {
                continue 'candidate;
            }
        }
        if !kept.iter().any(|r| {
            r.x == rect.x && r.y == rect.y && r.w == rect.w && r.h == rect.h
        }) {
            kept.push(rect);
        }
    }

    kept
}

#[pyfunction]
fn pack_no_overlap(
    page_w: i32,
    page_h: i32,
    photos: Vec<(i32, i32, i32)>,
) -> PyResult<Vec<(i32, i32, i32, i32, i32)>> {
    if page_w <= 0 || page_h <= 0 {
        return Ok(Vec::new());
    }

    let mut free_rects: Vec<Rect> = vec![Rect {
        x: 0,
        y: 0,
        w: page_w,
        h: page_h,
    }];
    let mut placements: Vec<(i32, i32, i32, i32, i32)> = Vec::new();

    for (photo_id, width, height) in photos {
        if width <= 0 || height <= 0 || width > page_w || height > page_h {
            continue;
        }

        let mut options = free_rects.clone();
        options.sort_by(|a, b| a.y.cmp(&b.y).then(a.x.cmp(&b.x)).then(a.w.cmp(&b.w).then(a.h.cmp(&b.h))));
        let mut chosen: Option<Rect> = None;
        for free in options.iter() {
            if width <= free.w && height <= free.h {
                chosen = Some(*free);
                break;
            }
        }
        let Some(free) = chosen else {
            continue;
        };

        let placed = Rect {
            x: free.x,
            y: free.y,
            w: width,
            h: height,
        };
        placements.push((photo_id, free.x, free.y, width, height));

        let mut next_free: Vec<Rect> = Vec::new();
        for free_rect in free_rects {
            next_free.extend(split_free_rect(free_rect, placed));
        }
        free_rects = prune_free_rects(next_free);
    }

    Ok(placements)
}

#[pymodule]
fn photobook_lower_bound(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pack_no_overlap, m)?)?;
    Ok(())
}
