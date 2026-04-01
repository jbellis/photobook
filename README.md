# Photobook

## Native extension

Before using lower-bound planning, build the native extension once:

```bash
cargo build --manifest-path photobook/rust_lower_bound/Cargo.toml --release
```

The compiled module is loaded from `photobook/rust_lower_bound/target/release/` at runtime.

## Running `collage.py`

Use `uv`:

```bash
uv run photobook/collage.py --debug /mnt/d/Pictures/Books/2000-2005/
```

This scans the input directory, sorts photos roughly chronologically, detects faces by default, plans 11x14-inch pages at 300 DPI, and writes outputs under `--out` (`out_photobook` by default).

Common flags:

```bash
uv run photobook/collage.py INPUT_DIR \
  --out out_photobook \
  --format jpg \
  --maxpage 5 \
  --rough-time 12 \
  --final-time 1
```

Key options:

- `--format {jpg,pdf,both}` controls rendered output. `jpg` is the default.
- `--maxpage N` stops after the first `N` completed pages.
- `--overlap` accepts either a fraction (`0.25`) or percent (`25`).
- `--scale` shrinks the 3/4/5-inch target sizes without changing margins.
- `--margin` sets the render-only white photo border in inches.
- `--page-margin` sets the blank page margin and must be a multiple of `0.25`.
- `--rough-time` is the rough planning CP-SAT budget per page.
- `--final-time` is the reflow/refinement CP-SAT budget per page. Set `0` to skip reflow.
- `--faces {insightface,none}` chooses whether face detection runs.
- `--gpus` assigns GPU ids for parallel uncached face detection workers.
- `--debug` prints ASCII page previews while planning.
- `--debug-overlay` draws face and safety overlays in rendered output.
- `--render/--no-render` keeps planning separate from image rendering.
- `--layout-json PATH` writes the final layout as JSON.
- `--heros` inserts dedicated hero pages for large, face-heavy photos.
- `--print-requirements` prints dependency names and exits.

Important behaviors:

- If both `--rough-time` and `--final-time` are `0`, planning falls back to the lower-bound heuristic path.
- `--margin` must stay within `0.0` to `0.25` inches.
- `--maxpage` must be at least `1` when provided.

### Outputs and artifacts

`collage.py` writes several files into `--out`:

- `quick_jpg/` contains rendered JPG pages when `--format` is `jpg` or `both`.
- `photobook.pdf` is written when `--format` is `pdf` or `both`.
- `plan.jsonl` stores rough-planning pages.
- `final.jsonl` stores final cached pages after reflow/refinement.
- `rough.jsonl` stores rough planning attempt stats.
- `heros.json` records which photos were split into hero pages when `--heros` is enabled.

### Resume modes

`collage.py` can resume from a previous output directory:

- `--resume rough` resumes or reuses `plan.jsonl`, restarts `final.jsonl`, and only replays cached final pages created during that rough run.
- `--resume final` resumes `final.jsonl`; if it is incomplete, the run also requires a complete matching `plan.jsonl`.
- `--resume-out DIR` reads resume artifacts from a different directory than `--out`.

Typical resume flows:

```bash
uv run photobook/collage.py INPUT_DIR --out out_photobook --resume rough
uv run photobook/collage.py INPUT_DIR --out out_photobook --resume final
uv run photobook/collage.py INPUT_DIR --out fresh_out --resume final --resume-out old_out
```

## Running `purge.py`

`purge.py` rewrites `final.jsonl` to remove cached final pages that do not meet `REFLOW_TARGET_COVERAGE`. By default it is a dry run and only reports what would be deleted.

Dry run:

```bash
uv run purge.py --out out_photobook
```

Actually rewrite `final.jsonl`:

```bash
uv run purge.py --out out_photobook --no-dry-run
```

Target a specific cached page or clear them all:

```bash
uv run purge.py --out out_photobook --page 7
uv run purge.py --out out_photobook --page all --no-dry-run
```

Key options:

- `--out` points at the output directory containing `final.jsonl`.
- `--page N` removes only one saved final page entry.
- `--page all` removes all saved final page entries.
- `--dry-run` reports changes without rewriting the file. This is the default.
- `--no-dry-run` actually rewrites `final.jsonl`.

If no pages qualify for removal, the script exits successfully without changing anything.
