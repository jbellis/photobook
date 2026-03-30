# Environment

You must export LD_LIBRARY_PATH before running this; trying to inline it with the run command won't work.
[Note to Claude: this has been done already for you]

export LD_LIBRARY_PATH="$(uv run --python 3.10 python -c 'import nvidia.cudnn; print(nvidia.cudnn.__path__[0])')/lib:$LD_LIBRARY_PATH"

# Rust lower-bound extension

Before using lower-bound planning, build the native extension once:

```
cargo build --manifest-path photobook/rust_lower_bound/Cargo.toml --release
```

The compiled module is loaded from `photobook/rust_lower_bound/target/release/` at runtime.  

# Running
Use uv:
uv run photobook/collage.py --debug /mnt/d/Pictures/Books/2000-2005
