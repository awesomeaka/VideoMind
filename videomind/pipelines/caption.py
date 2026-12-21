"""Generate timestamped Chinese captions and a short visual summary, offline."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
from time import perf_counter

from videomind.core.moment import frames

from videomind import ROOT
_CACHE_MODEL = (ROOT.parent / "model_cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct"
         / "snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
_LOCAL_MODEL = ROOT / "models/Qwen3-VL-8B-Instruct"
MODEL = Path(os.environ.get("VIDEOMIND_VLM", _LOCAL_MODEL if _LOCAL_MODEL.is_dir() else _CACHE_MODEL)).expanduser().resolve()
PROMPT = ("请仅根据这段视频中可见的画面，用一句简洁自然的中文描述主要人物或物体、动作与场景变化。"
          "按发生顺序描述，尽量不超过50字。不要猜测动机、身份、对话或声音。"
          "不确定的细节请省略，不要添加标题、时间戳或解释。")


def clips(video, seconds, fps):
    """One pass, retaining only the current clip. Use decoded timestamps, not frame counts."""
    current = None
    sampled = []
    for t, frame, dt in frames(video):
        start = math.floor(t / seconds) * seconds
        if current != start:
            if sampled:
                yield current, min(current + seconds, last_end), sampled
            current, sampled, last_slot = start, [], -1
        last_end = t + dt
        slot = math.floor((t - start) * fps)
        if slot > last_slot:
            im = frame.to_image()
            im.thumbnail((640, 640))
            sampled.append((t, im))
            last_slot = slot
    if not sampled:
        raise ValueError(f"No video frames with timestamps in {video}")
    yield current, last_end, sampled


def video_inputs(sampled, start, end):
    import numpy as np
    # Encode relative PTS on a millisecond clock for Qwen's index/fps timestamps.
    indices = [round((t - start)*1000) for t, im in sampled]
    size = sampled[0][1].size
    images = [np.asarray(im if im.size == size else im.resize(size)) for _, im in sampled]
    if len(images) % 2:  # Qwen3-VL combines pairs of frames, including on very short clips.
        images.append(images[-1])
        indices.append(indices[-1])
    metadata = dict(fps=1000, frames_indices=indices,
                    total_num_frames=max(indices[-1]+1, math.ceil((end-start)*1000)))
    return dict(videos=[np.stack(images)], video_metadata=[metadata], do_sample_frames=False)


class Captioner:
    def __init__(self, model_path, gpu):
        from videomind.core.device import bind_gpu
        torch, self.device_info = bind_gpu(gpu)
        print("GPU", self.device_info, flush=True)
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
            local_files_only=True).to("cuda:0").eval()
        self.torch = torch

    def generate(self, prompt, **visual):
        content = [{"type": "video"}] if visual else []
        content.append({"type": "text", "text": prompt})
        chat = self.processor.apply_chat_template(
            [{"role":"user", "content":content}], tokenize=False, add_generation_prompt=True)
        with self.torch.inference_mode():
            inputs = self.processor(text=[chat], return_tensors="pt", **visual).to("cuda:0")
            output = self.model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                         temperature=None, top_p=None, top_k=None)
            tokens = output[0, inputs.input_ids.shape[1]:]
            text = self.processor.decode(tokens, skip_special_tokens=True)
        text = " ".join(text.split())
        if not text:
            raise ValueError("The model produced an empty caption")
        return text

    def summarize(self, rows):
        if len(rows) == 1:
            return rows[0]["caption"]
        notes = "\n".join(row["caption"] for row in rows)
        return self.generate("请将以下按时间排列的视频片段描述合并为一段不超过100字的中文摘要。"
                             "保留主要动作和先后顺序，合并重复内容，不要补充未提及的信息，"
                             "只输出摘要正文。\n" + notes)


def timestamp(t):
    minutes, ms = divmod(round(t * 1000), 60000)
    hours, minutes = divmod(minutes, 60)
    seconds, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def write_results(out, result):
    out.mkdir(parents=True, exist_ok=False)
    srt = "".join(f"{i}\n{timestamp(r['start'])} --> {timestamp(r['end'])}\n{r['caption']}\n\n"
                  for i, r in enumerate(result["segments"], 1))
    (out/"captions.srt").write_text(srt, encoding="utf-8")
    (out/"captions.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                               allow_nan=False)+"\n", encoding="utf-8")


def source_info(video):
    stat = video.stat()
    return dict(path=str(video.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def caption_rows(video, engine, seconds, fps):
    rows = []
    print("Video", video, flush=True)
    for start, end, sampled in clips(video, seconds, fps):
        caption = engine.generate(PROMPT, **video_inputs(sampled, start, end))
        rows.append(dict(start=start, end=end, caption=caption,
                         sample_times=[round(t, 6) for t, _ in sampled]))
        print(f"[{start:.2f}–{end:.2f}s] {caption}", flush=True)
    return rows


def describe(video, engine, args):
    begin = perf_counter()
    source = source_info(video)
    rows = caption_rows(video, engine, args.segment_seconds, args.fps)
    summary = engine.summarize(rows)
    result = dict(video=str(video), source=source, prompt=PROMPT, model=str(args.model), **engine.device_info,
                  segment_seconds=args.segment_seconds, fps=args.fps, audio_used=False,
                  summary=summary, segments=rows, elapsed_s=round(perf_counter()-begin, 3),
                  peak_allocated_gib=round(engine.torch.cuda.max_memory_allocated()/2**30, 3))
    out = args.output_dir / video.stem / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    write_results(out, result)
    print("摘要", summary, "\n输出", out, flush=True)
    return result, out


def main():
    from videomind.core.device import ALLOWED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--gpu", type=int, choices=ALLOWED, default=4)
    parser.add_argument("--segment-seconds", type=int, default=10)
    parser.add_argument("--fps", type=int, choices=[1, 2], default=2)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/captions")
    args = parser.parse_args()
    if not 1 <= args.segment_seconds <= 30:
        parser.error("--segment-seconds must be in [1,30]")
    for path in args.videos:
        if not path.is_file():
            parser.error(f"Video not found: {path}")
    args.model = args.model.resolve(strict=True)
    engine = Captioner(args.model, args.gpu)
    for path in args.videos:
        describe(path.resolve(), engine, args)


if __name__ == "__main__":
    main()
