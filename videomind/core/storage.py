"""Atomic JSON and JSONL serialization."""
import json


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
