#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
export GRADIO_ANALYTICS_ENABLED=False
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
export PATH="$PWD/.ui-env/bin:$PATH"
ffdir=$(.ui-env/bin/python -c 'from pathlib import Path; import ffmpeg; print(Path(ffmpeg.__file__).parent/"binaries")')
export PATH="$ffdir:$PATH"
ffprobe -version >/dev/null
ffmpeg -version >/dev/null
exec .ui-env/bin/python -u -m videomind.web.app "$@"
