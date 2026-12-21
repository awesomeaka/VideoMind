"""Isolated single-device Qwen embedding worker. Launched by evaluate.py."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "2"
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from time import perf_counter as clock

from eval_protocol import ROOT, DATA, dump, load_lines

ALLOWED = (4, 5, 6, 7)


def gpu_uuid(index):
    if index not in ALLOWED:
        raise ValueError(f"GPU {index} outside allowed set {ALLOWED}")
    value = subprocess.check_output(["nvidia-smi", "-i", str(index),
                                     "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    if not value.startswith("GPU-") or len(value.splitlines()) != 1:
        raise RuntimeError(f"Could not identify physical GPU {index}")
    return value


def bind_gpu(index):
    """Select one physical card by UUID before torch import and fail closed on mismatch."""
    uuid = gpu_uuid(index)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible GPU")
    props = torch.cuda.get_device_properties(0)
    if str(props.uuid).removeprefix("GPU-").lower() != uuid[4:].lower():
        raise RuntimeError("Unexpected physical GPU UUID")
    return torch, dict(physical_gpu=index, uuid=uuid, name=props.name)


def sample(video, cap, side):
    from moment import frames
    points, images, next_second = [], [], 0
    for t, frame, dt in frames(video):
        duration = t + dt
        if cap is not None and t >= cap:
            break
        if t >= next_second:
            im = frame.to_image()
            im.thumbnail((side, side))
            points.append(t)
            images.append({"image": im})
            next_second = int(t) + 1
    if not points:
        raise ValueError(f"No decodable timestamps in {video}")
    duration = min(duration, cap) if cap is not None else duration
    if duration <= points[-1]:
        raise ValueError(f"Bad duration for {video}")
    return points, duration, images


def main(run, index):
    uuid = gpu_uuid(index)
    cfg = json.loads((run / "config.json").read_text())
    if cfg["devices"][str(index)] != uuid:
        raise RuntimeError("Physical GPU assignment changed")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch
    from moment import rank
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Required exactly one GPU")
    props = torch.cuda.get_device_properties(0)
    actual = str(props.uuid).removeprefix("GPU-")
    if actual.lower() != uuid[4:].lower():
        raise RuntimeError(f"Logical GPU UUID mismatch {actual} vs {uuid}")
    print(f"physical={index} uuid={uuid} logical=0 {props.name} pid={os.getpid()}", flush=True)
    model_path = ROOT / "models" / cfg["model"]
    sys.path.insert(0, str(model_path))
    from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
    started = clock()
    model = Qwen3VLEmbedder(model_name_or_path=str(model_path), dtype=torch.bfloat16,
                            attn_implementation="sdpa")
    model.model.config.use_cache = False
    model.model.model.language_model.config.use_cache = False
    stats = dict(gpu=index, uuid=uuid, load_s=clock()-started, frames=0, videos=0, queries=0,
                 hits=0, image_s=0.0, rank_s=0.0, index_wait_s=0.0, new_frames=0)
    groups = load_lines(run / f"inputs_{index}.jsonl")
    cache = ROOT / "cache" / "eval" / cfg["feature_key"]
    cache.mkdir(parents=True, exist_ok=True)
    folder = ROOT / "data" / DATA[cfg["dataset"]] / "videos"
    bs = cfg["batch_size"]

    def prepare(g):
        path = folder / (g["vid"] + ".mp4")
        s = path.stat()
        key = hashlib.sha256(f"{path}:{s.st_size}:{s.st_mtime_ns}:{g['duration']}".encode()).hexdigest()
        dest = cache / (key + ".pt")
        if dest.exists():
            times, duration, features = torch.load(dest, weights_only=True, map_location="cpu")
            return dest, times, duration, features, None
        times, duration, images = sample(path, g["duration"], cfg["max_side"])
        return dest, times, duration, None, images

    def encode(batch):
        vec = model.process(batch).float().cpu()
        if (vec.ndim != 2 or vec.shape[0] != len(batch) or not torch.isfinite(vec).all()
                or (vec.norm(dim=1) < 1e-6).any()):
            raise ValueError("Invalid embeddings")
        return torch.nn.functional.normalize(vec, dim=1)

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=1) as pool, \
            (run / f"pred_{index}.jsonl").open("w", encoding="utf-8") as out:
        tick = clock()
        texts = [{"text": q["query"]} for g in groups for q in g["queries"]]
        queries = torch.cat([encode(texts[i:i+bs]) for i in range(0, len(texts), bs)])
        stats["text_s"] = clock() - tick
        future = pool.submit(prepare, groups[0])
        for j, g in enumerate(groups):
            tick = clock()
            dest, times, duration, features, images = future.result()
            stats["index_wait_s"] += clock() - tick
            if j+1 < len(groups):
                future = pool.submit(prepare, groups[j+1])
            if features is None:
                tick = clock()
                features = torch.cat([encode(images[i:i+bs]) for i in range(0, len(images), bs)])
                stats["image_s"] += clock() - tick
                stats["new_frames"] += len(times)
                tmp = dest.with_suffix(f".{os.getpid()}.tmp")
                torch.save((times, duration, features), tmp)
                tmp.replace(dest)
            else:
                stats["hits"] += 1
            tick = clock()
            n = len(g["queries"])
            offset = stats["queries"]
            scores = queries[offset:offset+n] @ features.T
            for q, sim in zip(g["queries"], scores.tolist(), strict=True):
                top = rank(times, sim, duration, cfg["topk"], cfg["window"])
                row = dict(qid=q["qid"], vid=g["vid"], duration=duration, frames=len(times),
                           pred_relevant_windows=[[x["start"], x["end"], x["score"]] for x in top],
                           keyframes=[x["keyframe"] for x in top])
                print(json.dumps(row, allow_nan=False), file=out)
            out.flush()
            stats["rank_s"] += clock() - tick
            stats["queries"] += n
            stats["videos"] += 1
            stats["frames"] += len(times)
            if j == 0 or (j+1) % 10 == 0 or j+1 == len(groups):
                stats["elapsed_s"] = clock() - started
                stats["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
                dump(run / f"stats_{index}.json", stats)
                print(f"gpu={index} videos={j+1}/{len(groups)} queries={stats['queries']} "
                      f"frames={stats['frames']} cached={stats['hits']} "
                      f"elapsed={stats['elapsed_s']:.1f}s peak={stats['peak_allocated_gib']:.2f}GiB",
                      flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
