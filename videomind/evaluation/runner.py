"""VideoMind unified text-to-moment evaluation CLI."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep
from importlib.metadata import version

from videomind import ROOT
from videomind.core.storage import dump, load_lines
from videomind.evaluation.protocol import DATA, evaluate, read_split
from videomind.core.device import ALLOWED, gpu_uuid


def group_inputs(rows):
    groups = {}
    for q in rows:
        g = groups.setdefault(q.vid, dict(vid=q.vid, duration=q.duration, queries=[]))
        if g["duration"] != q.duration:
            raise ValueError(f"Inconsistent durations for {q.vid}")
        g["queries"].append(dict(qid=q.qid, query=q.text))
    return list(groups.values())


def fingerprint(model, side, versions):
    folder = ROOT / "models" / model
    files = sorted(folder.glob("*.safetensors"))
    if not files or not (folder/"scripts/qwen3_vl_embedding.py").is_file():
        raise FileNotFoundError(f"Expected local Qwen embedding checkpoint: {folder}")
    files += sorted(folder.glob("*.json")) + sorted(folder.glob("*.jinja"))
    files += [folder / "scripts/qwen3_vl_embedding.py"]
    info = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    state = ["qwen-bf16-sdpa-1fps-v1", model, side, versions, info]
    return hashlib.sha256(json.dumps(state).encode()).hexdigest()[:24]


def infer(run, devices):
    workers = {}
    with ExitStack() as stack:
        try:
            for i in devices:
                log = stack.enter_context((run / f"gpu_{i}.log").open("w"))
                workers[i] = subprocess.Popen([sys.executable, "-u", "-m", "videomind.evaluation.worker",
                                               str(run), str(i)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                print(f"physical GPU {i}, pid {workers[i].pid}, {log.name}", flush=True)
            while True:
                status = {i: p.poll() for i, p in workers.items()}
                for i, code in status.items():
                    if code not in (None, 0):
                        raise RuntimeError(f"GPU {i} worker exited with {code}; see {run}/gpu_{i}.log")
                if all(code == 0 for code in status.values()):
                    break
                sleep(1)
        finally:
            for p in workers.values():
                if p.poll() is None:
                    p.terminate()
            for p in workers.values():
                p.wait()
    stats = [json.loads((run/f"stats_{i}.json").read_text()) for i in devices]
    predictions = [p for i in devices for p in load_lines(run/f"pred_{i}.jsonl")]
    return predictions, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATA, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--run", help="New output directory name under outputs/eval")
    parser.add_argument("--predictions", type=Path, help="Score external JSONL on CPU only")
    parser.add_argument("--gpus", type=int, choices=ALLOWED, nargs="+", default=list(ALLOWED))
    parser.add_argument("--model", default="Qwen3-VL-Embedding-8B")
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--window", type=float, default=5.0)
    parser.add_argument("--topk", type=int, default=10)
    a = parser.parse_args()
    if (len(set(a.gpus)) != len(a.gpus) or a.batch_size <= 0 or a.max_side < 32
            or not (0 < a.window < math.inf) or a.topk < 5 or (a.limit is not None and a.limit <= 0)):
        parser.error("Use distinct GPUs, positive batch/limit/window, max-side >=32, topk >=5")
    rows, bad, annotation = read_split(a.dataset, a.split, a.limit)
    groups = group_inputs(rows)
    run_name = a.run or f"{a.dataset}_{a.split}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if Path(run_name).name != run_name or run_name in ("", "..", "."):
        parser.error("--run must be one new directory name")
    run = ROOT/"outputs/eval"/run_name
    meta = dict(dataset=a.dataset, split=a.split, limit=a.limit, queries=len(rows),
                invalid_gt=len(bad), videos=len(groups), started=datetime.now(timezone.utc).isoformat(),
                annotations_sha256=hashlib.sha256(annotation.read_bytes()).hexdigest())
    if a.predictions:
        meta["predictions"] = str(a.predictions.resolve(strict=True))
    else:
        devices = {i: gpu_uuid(i) for i in a.gpus[:len(groups)]}
        if len(set(devices.values())) != len(devices):
            raise ValueError("Repeated physical device")
        versions = {key:version(key) for key in ("torch","transformers","av","pillow","qwen-vl-utils")}
        meta.update(model=a.model, devices=devices, versions=versions, max_side=a.max_side,
                    batch_size=a.batch_size, window=a.window, topk=a.topk, fps=1, pool="max",
                    feature_key=fingerprint(a.model, a.max_side, versions))
    run.mkdir(exist_ok=False, parents=True)
    dump(run/"config.json", meta)
    dump(run/"invalid_gt.jsonl", bad, lines=True)
    print(run, meta, flush=True)
    started = perf_counter()
    timing = {}
    if a.predictions:
        preds = load_lines(a.predictions)
    else:
        for j, i in enumerate(devices):
            dump(run/f"inputs_{i}.jsonl", groups[j::len(devices)], lines=True)
        preds, stats = infer(run, devices)
        timing["inference_wall_s"] = round(perf_counter()-started, 3)
        for field in ("frames", "new_frames", "hits", "image_s", "text_s", "rank_s"):
            timing[field] = round(sum(s[field] for s in stats), 4)
        timing["max_peak_allocated_gib"] = round(max(s["peak_allocated_gib"] for s in stats), 3)
        if sum(s["videos"] for s in stats) != len(groups):
            raise RuntimeError("Incomplete video count")
    scores, details = evaluate(rows, preds)
    ordered = {p["qid"]: p for p in preds}
    dump(run/"predictions.jsonl", [ordered[q.qid] for q in rows], lines=True)
    dump(run/"details.jsonl", details, lines=True)
    result = dict(queries=len(rows), videos=len(groups), invalid_gt=len(bad),
                  metrics_pct=scores, timing=timing, scoring="decimal-tiou-v2")
    dump(run/"metrics.json", result)
    print("DONE", run, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
