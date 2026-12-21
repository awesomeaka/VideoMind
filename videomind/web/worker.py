"""A fresh inference process per web request keeps CUDA isolated from the UI."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter
from types import SimpleNamespace

from videomind.core.device import ALLOWED
from videomind import ROOT
from videomind.core.storage import dump
from videomind.pipelines import caption, retrieve, qa as video_qa


def run(task, video, text, k, gpu, out):
    if gpu not in ALLOWED:
        raise ValueError("Only physical GPUs 4-7 are allowed")
    if task not in {"qa", "search", "caption"} or not 1 <= k <= 5:
        raise ValueError("Invalid request")
    video = video.resolve(strict=True)
    start = perf_counter()
    info = dict(video=video.name, task=task, gpu=gpu)
    if task == "search":
        info["query"] = text
        info["rows"] = retrieve.run_retrieval(video, text, gpu, k, out)
    elif task == "caption":
        _, path = video_qa.cached_timeline(video, video_qa.CAPTIONS / video.stem)
        hit = bool(path and path.with_suffix(".srt").is_file())
        if hit:
            result = json.loads(path.read_text(encoding="utf-8"))
        else:
            engine = caption.Captioner(caption.MODEL, gpu)
            args = SimpleNamespace(segment_seconds=video_qa.WINDOW, fps=video_qa.FPS,
                                   model=caption.MODEL, output_dir=video_qa.CAPTIONS)
            result, folder = caption.describe(video, engine, args)
            path = folder/"captions.json"
        info.update(summary=result["summary"], rows=result["segments"], cache_hit=hit)
        shutil.copyfile(path.with_suffix(".srt"), out/"captions.srt")
    else:
        result, folder = video_qa.run_qa(video, [text], gpu)
        item = result["results"][0]
        info.update(question=text, answer=item["answer"], rows=item["evidence"],
                    frames=result["frames"], segments=result["segment_count"],
                    cache_hit=result["frame_cache_hit"] and result["caption_cache_hit"])
        for row in info["rows"]:
            for key in ("sheet","image"):
                shutil.copyfile(folder/row[key], out/row[key])
    info["seconds"] = round(perf_counter()-start, 2)
    dump(out/f"{task}.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True, choices=ALLOWED)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    job = (ROOT/"outputs/web"/args.job).resolve(strict=True)
    if job.parent != ROOT/"outputs/web":
        raise ValueError("Invalid job directory")
    req = json.load(sys.stdin)
    run(req["task"], Path(req["video"]), req["text"], req["k"], args.gpu, job)
