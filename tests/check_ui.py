"""Opt-in integration check. Start the server first, then run .ui-env/bin/python tests/check_ui.py."""
from pathlib import Path
import json
from urllib.request import urlopen

from gradio_client import Client, handle_file

BASE = "http://127.0.0.1:7860"


def main():
    with urlopen(BASE + "/config", timeout=15) as response:
        config = json.load(response)
    assert {"ask", "search", "describe", "example", "upload_video"} <= {
        d.get("api_name") for d in config["dependencies"]}
    if Path("outputs/eval/baseline_v1.json").exists():
        assert any("Charades-STA" in str(c["props"].get("value")) and
                   "QVHighlights" in str(c["props"].get("value")) for c in config["components"])
    client = Client(BASE, verbose=False)
    client.predict("家庭日常 · 12:06", api_name="/example")
    answer, _, evidence, record = client.predict("室外球场上的人们在做什么运动？", api_name="/ask")
    assert answer and evidence and Path(record).is_file()
    print("Answer:", answer)
    clip, keys, report = client.predict("孩子在户外打篮球", 3, api_name="/search")
    assert Path(clip).is_file() and len(keys) == 3 and Path(report).is_file()
    summary, timeline, files = client.predict(api_name="/describe")
    assert summary and timeline["data"] and len(files) == 2
    client.predict("室内活动 · 00:22", api_name="/example")
    client.predict(handle_file("data/Charades-STA/videos/5NV2Z.mp4"), api_name="/upload_video")
    summary, timeline, files = client.predict(api_name="/describe")
    assert summary and len(timeline["data"]) == 3 and len(files) == 2
    print("All Gradio API checks passed.")


if __name__ == "__main__":
    main()
