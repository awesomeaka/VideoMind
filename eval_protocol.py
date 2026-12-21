"""Dataset adapters and model-independent temporal localization metrics."""
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent
DATA = {"charades": "Charades-STA", "qv": "QVHighlights"}


@dataclass(frozen=True)
class Query:
    qid: int
    vid: str
    text: str
    windows: tuple
    duration: float | None = None


def read_split(dataset, split, limit=None, root=ROOT / "data"):
    folder = root / DATA[dataset] / "annotations"
    if dataset == "charades":
        if split not in ("train", "test"):
            raise ValueError("Use train or test for Charades-STA")
        path = folder / f"charades_sta_{split}.txt"
    else:
        if split not in ("train", "val"):
            raise ValueError("Use train or val for QVHighlights (test labels are hidden)")
        path = folder / f"highlight_{split}_release.jsonl"
    rows, invalid, seen = [], [], set()
    with path.open(encoding="utf-8") as fp:
        for n, line in enumerate(fp, 1):
            if limit and n > limit:
                break
            if dataset == "charades":
                header, text = line.strip().split("##", 1)
                vid, start, end = header.split()
                query = Query(n, vid, text, ((float(start), float(end)),))
            else:
                d = json.loads(line)
                query = Query(d["qid"], d["vid"], d["query"],
                              tuple(map(tuple, d["relevant_windows"])), d["duration"])
            if query.qid in seen or not query.text.strip():
                raise ValueError(f"Duplicate ID or empty text: {path}:{n}")
            seen.add(query.qid)
            if not query.windows or any(not (0 <= a < b < math.inf) for a, b in query.windows):
                invalid.append(dict(line=n, qid=query.qid, vid=query.vid, gt=query.windows))
            else:
                rows.append(query)
    if not rows:
        raise ValueError("No valid queries")
    return rows, invalid, path


def tiou(pred, truth):
    # Preserve decimal timestamps through subtraction: e.g. 16.1 - 6.1 is 10.
    # Only round to binary float after forming the ratio, for inclusive thresholds.
    a, b, c, d = (Decimal(str(t)) for t in (*pred[:2], *truth[:2]))
    overlap = min(b, d) - max(a, c)
    if overlap <= 0:
        return 0.0
    return float(overlap / (max(b, d) - min(a, c)))


def evaluate(rows, predictions):
    """Use the best GT match for each proposed window. All metrics are percentages."""
    by_id = {}
    for p in predictions:
        qid = p["qid"]
        if qid in by_id:
            raise ValueError(f"Duplicate prediction qid={qid}")
        by_id[qid] = p
    wanted = {r.qid for r in rows}
    if set(by_id) != wanted or len(wanted) != len(rows):
        raise ValueError(f"Query ID mismatch: missing={len(wanted-by_id.keys())} "
                         f"unexpected={len(by_id.keys()-wanted)}")
    details = []
    for q in rows:
        p = by_id[q.qid]
        if p["vid"] != q.vid:
            raise ValueError(f"Wrong video for {q.qid}")
        windows = p["pred_relevant_windows"]
        for a, b, score in windows:
            if not (0 <= a < b < math.inf and math.isfinite(score)):
                raise ValueError(f"Invalid prediction for {q.qid}")
        ranked = sorted(windows, key=lambda w: -w[2])
        ious = [max(tiou(w, gt) for gt in q.windows) for w in ranked[:5]]
        details.append(dict(qid=q.qid, vid=q.vid, query=q.text, gt=q.windows,
                            top1=ranked[0] if ranked else None,
                            iou1=ious[0] if ious else 0.0, iou5=max(ious, default=0.0)))
    n = len(details)
    scores = {"mIoU": 100 * math.fsum(d["iou1"] for d in details) / n}
    for k in (1, 5):
        for t in (0.3, 0.5, 0.7):
            scores[f"R@{k}/IoU={t}"] = 100 * sum(d[f"iou{k}"] >= t for d in details) / n
    return {key: round(value, 4) for key, value in scores.items()}, details


def dump(path, data, lines=False):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        if lines:
            for item in data:
                print(json.dumps(item, ensure_ascii=False, allow_nan=False), file=f)
        else:
            print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), file=f)
    temp.replace(path)


def load_lines(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
