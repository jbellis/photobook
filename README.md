You must export LD_LIBRARY_PATH before running this; trying to inline it with the run command won't work.

export LD_LIBRARY_PATH="$(uv run --python 3.10 python -c 'import nvidia.cudnn; print(nvidia.cudnn.__path__[0])')/lib:$LD_LIBRARY_PATH"
