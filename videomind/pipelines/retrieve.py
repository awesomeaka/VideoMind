"""Text to video moment retrieval. Run from the videomind environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import av
from videomind.core.moment import frames, rank

from videomind import ROOT
MODEL = ROOT / "models/Qwen3-VL-Embedding-8B"


def load_embedder(gpu):
    from videomind.core.device import bind_gpu
    torch, device = bind_gpu(gpu)
    print("Retrieval GPU", device, flush=True)
    sys.path.insert(0, str(MODEL))
    from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
    return Qwen3VLEmbedder(model_name_or_path=str(MODEL), dtype=torch.bfloat16,
                            attn_implementation="sdpa")


def index_key(video):
    stat = video.stat()
    return hashlib.sha256(f"{video}:{stat.st_size}:{stat.st_mtime_ns}:qwen8b-1fps-v1".encode()).hexdigest()[:16]


def index(video, model, cache):
    import torch
    if cache.exists():
        print("Cache hit:", cache)
        return torch.load(cache, map_location="cpu", weights_only=True)
    times, batch, vectors = [], [], []
    next_sample = 0
    for t, frame, dt in frames(video):
        duration = t + dt
        if t < next_sample:
            continue
        next_sample = int(t) + 1
        im = frame.to_image()
        im.thumbnail((640, 640))
        times.append(t)
        batch.append({"image": im})
        if len(batch) == 8:
            vectors.append(model.process(batch).float().cpu())
            batch.clear()
            print("Indexed frames:", len(times), flush=True)
    if not times:
        raise ValueError("No decodable frames with timestamps")
    if batch:
        vectors.append(model.process(batch).float().cpu())
    data = (times, torch.cat(vectors), duration)
    cache.parent.mkdir(exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    torch.save(data, tmp)
    tmp.replace(cache)
    return data


def export(video, row, path):
    # Preserve timestamps relative to the first decoded frame, including VFR.
    first = None
    with av.open(str(path.with_suffix(".mp4")), "w") as out:
        for t, frame, dt in frames(video, row["start"]):
            if t >= row["end"]:
                break
            if first is None:
                first = frame.pts
                stream = out.add_stream("libx264", rate=max(1, round(1 / dt)))
                stream.width = frame.width // 2 * 2
                stream.height = frame.height // 2 * 2
                stream.pix_fmt = "yuv420p"
                stream.time_base = stream.codec_context.time_base = frame.time_base
            if abs(t - row["keyframe"]) < 1e-6:
                frame.to_image().save(path.with_suffix(".jpg"), quality=92)
            frame.pts -= first
            for packet in stream.encode(frame):
                out.mux(packet)
        if first is None:
            raise ValueError("Cannot seek to requested clip")
        for packet in stream.encode():
            out.mux(packet)


def run_retrieval(video, query_text, gpu, k, dest):
    video = video.resolve(strict=True)
    key = index_key(video)
    model = load_embedder(gpu)
    import torch
    times, features, duration = index(video, model, ROOT / "cache" / f"{key}.pt")
    query = model.process([{"text": query_text}]).float().cpu()
    scores = torch.nn.functional.cosine_similarity(features, query)
    rows = rank(times, scores.tolist(), duration, k)
    dest.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows, 1):
        export(video, row, dest / str(i))
        print(i, row)
    (dest / "results.json").write_text(json.dumps(dict(video=str(video), query=query_text,
        results=rows), ensure_ascii=False, indent=2))
    return rows


def main():
    from videomind.core.device import ALLOWED
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("query")
    parser.add_argument("--gpu", type=int, choices=ALLOWED, default=4)
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    if args.k < 1 or not args.query.strip():
        parser.error("Supply a query and positive k")
    video = args.video.resolve(strict=True)
    key = index_key(video)
    dest = ROOT / "outputs" / key / hashlib.sha256(args.query.encode()).hexdigest()[:12]
    run_retrieval(video, args.query, args.gpu, args.k, dest)
    print("Output:", dest)


if __name__ == "__main__":
    main()
