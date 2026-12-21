"""Read progress or verify a completed run and diagnose the fixed window grid, CPU-only."""
import argparse
import hashlib
import json
import math

from videomind import ROOT
from videomind.core.storage import dump, load_lines
from videomind.evaluation.protocol import evaluate, read_split, tiou


def grid_bound(rows, predictions, window):
    """All possible cells, including a final truncated cell. Used only after prediction."""
    durations = {p["qid"]:p["duration"] for p in predictions}
    oracle, over, too_long = [], 0, 0
    for row in rows:
        duration = durations[row.qid]
        over += any(b > duration + 1e-6 for a, b in row.windows)
        too_long += all(b-a > 2*window for a, b in row.windows)
        best = max(tiou((j*window, min((j+1)*window, duration)), gt)
                   for j in range(math.ceil(duration/window)) if j*window < duration
                   for gt in row.windows)
        oracle.append(best)
    return dict(gt_beyond_video=over, all_gt_over_twice_window=too_long,
                bound_pct={**{f"R@1/IoU={t}":round(100*sum(x>=t for x in oracle)/len(rows),4)
                              for t in (0.3,0.5,0.7)},
                           "mIoU":round(100*math.fsum(oracle)/len(rows),4)})


def verify(run, config, metrics):
    rows, bad, ann = read_split(config["dataset"], config["split"], config["limit"])
    if hashlib.sha256(ann.read_bytes()).hexdigest() != config["annotations_sha256"]:
        raise ValueError("Annotations changed since the run")
    predictions = load_lines(run/"predictions.jsonl")
    scores, _ = evaluate(rows, predictions)
    if (scores != metrics["metrics_pct"] or len(bad) != metrics["invalid_gt"] or
            len(rows) != metrics["queries"] or len({q.vid for q in rows}) != metrics["videos"]):
        raise ValueError("Saved results do not match recalculated results")
    if "devices" not in config:
        return {"rescored": True}
    videos = {}
    for p in predictions:
        info = (p["duration"],p["frames"])
        if videos.setdefault(p["vid"],info) != info or p["frames"] < 1:
            raise ValueError(f"Invalid metadata for {p['vid']}")
        spans = p["pred_relevant_windows"]
        if not spans:
            raise ValueError(f"No prediction for {p['qid']}")
        for (start, end, score), key in zip(spans, p["keyframes"], strict=True):
            if not 0 <= start <= key < end <= p["duration"] or not -1.0001 <= score <= 1.0001:
                raise ValueError(f"Invalid timing/score for {p['qid']}")
            step = config["window"]
            if not math.isclose(start, round(start/step)*step) or not math.isclose(
                    end, min(start+step, p["duration"])):
                raise ValueError(f"Not a fixed grid window for {p['qid']}")
    if sum(n for _,n in videos.values()) != metrics["timing"]["frames"]:
        raise ValueError("Frame count mismatch")
    result = grid_bound(rows, predictions, config["window"])
    for k, upper in result["bound_pct"].items():
        if scores[k] > upper + 1e-6:
            raise ValueError("Score above theoretical grid bound")
    result["rescored"] = True
    return result


def report(run, save=False):
    cfg = json.loads((run/"config.json").read_text())
    total = cfg["queries"]
    if not (run/"metrics.json").is_file():
        count = 0
        for path in sorted(run.glob("pred_*.jsonl")):
            with path.open("rb") as fp:
                n = sum(line.endswith(b"\n") for line in fp)
            count += n
            print(f"{path.stem}: {n} queries")
        print(f"{run.name}: {count}/{total} ({100*count/total:.1f}%), no final metrics yet")
        return
    m = json.loads((run/"metrics.json").read_text())
    audit = verify(run, cfg, m)
    if save:
        dump(run/"audit.json", audit)
    print(f"{run.name}: {total} queries, {m['videos']} videos, {m['invalid_gt']} invalid GT")
    for key, score in m["metrics_pct"].items():
        upper = audit.get("bound_pct", {}).get(key)
        extra = f"  grid upper bound {upper:.2f}%" if upper is not None else ""
        print(f"  {key:<15} {score:6.2f}%{extra}")
    print("  timing", m["timing"])
    print("  audit", audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Names under outputs/eval")
    parser.add_argument("--save", action="store_true", help="Write audit.json for completed runs")
    args = parser.parse_args()
    for name in args.runs:
        folder = ROOT/"outputs/eval"/name
        if not (folder/"config.json").is_file():
            print(f"{name}: no config yet")
            continue
        report(folder, args.save)


if __name__ == "__main__":
    main()
