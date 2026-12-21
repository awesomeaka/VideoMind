"""VideoMind web UI. This process never imports torch or reads model weights."""
import argparse
from html import escape
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from videomind import ROOT
from videomind.core.device import ALLOWED

UPLOADS = ROOT/"ui_files"
JOBS = ROOT/"outputs/web"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["GRADIO_TEMP_DIR"] = str(UPLOADS)
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"

import gradio as gr

EXAMPLES = {
    "家庭日常 · 12:06": ROOT/"examples/qa_demo.mp4",
    "室内活动 · 00:22": ROOT/"data/Charades-STA/videos/5NV2Z.mp4",
}
EXAMPLES = {name:p.resolve() for name,p in EXAMPLES.items() if p.is_file()}
PYTHON = os.environ.get("VIDEOMIND_PYTHON", sys._base_executable)
GPU = 4
SERIAL = dict(concurrency_id="video", concurrency_limit=1)


def clock(value):
    t = int(value)
    return f"{t//3600:02}:{t//60%60:02}:{t%60:02}" if t >= 3600 else f"{t//60:02}:{t%60:02}"


def span(row):
    return f"{clock(row['start'])} – {clock(row['end'])}"


def validate_video(path):
    if not path:
        raise gr.Error("请先上传视频或选择示例。")
    p = Path(path).resolve()
    if p not in EXAMPLES.values() and not p.is_relative_to(UPLOADS.resolve()):
        raise gr.Error("请选择页面中的示例或上传视频。")
    if not p.is_file() or p.suffix.lower() not in {".mp4",".mov",".mkv",".webm",".avi",".m4v"}:
        raise gr.Error("请上传有效的视频文件，建议使用 H.264 编码的 MP4。")
    return p


def execute(task, source, text, k, progress):
    video = validate_video(source)
    text = (text or "").strip()
    if task != "caption" and not 1 <= len(text) <= 500:
        raise gr.Error("请输入 1 到 500 字的问题或检索内容。")
    if not 1 <= int(k) <= 5:
        raise gr.Error("候选数应在 1 到 5 之间。")
    label = {"qa":"检索相关画面并核对证据", "search":"匹配画面并剪出片段", "caption":"读取或生成分段描述"}[task]
    progress((0, None), desc=label)
    job = JOBS/uuid.uuid4().hex
    job.mkdir(mode=0o700, parents=True)
    req = dict(task=task, video=str(video), text=text, k=int(k))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    with (job/"worker.log").open("w", encoding="utf-8") as log:
        command = [PYTHON, "-u", "-m", "videomind.web.worker", "--gpu", str(GPU), "--job", job.name]
        proc = subprocess.run(command, cwd=ROOT, env=env, input=json.dumps(req),
                              text=True, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise gr.Error(f"处理失败，请检查模型和视频格式。任务日志位于 outputs/web/{job.name}/worker.log")
    progress(1, desc="整理结果")
    data = json.loads((job/f"{task}.json").read_text(encoding="utf-8"))
    return job, data


def answer(source, question, progress=gr.Progress()):
    job, d = execute("qa", source, question, 1, progress)
    images = [(str(job/row["sheet"]), f"{span(row)}  ·  {row['caption']}") for row in d["rows"]]
    label = f"{len(images)} 段证据  ·  {d['segments']} 段描述  ·  {d['seconds']:.1f} 秒"
    return d["answer"], label, images, str(job/"qa.json")


def search(source, query, k, progress=gr.Progress()):
    job, d = execute("search", source, query, k, progress)
    clips = [str(job/f"{i}.mp4") for i in range(1,len(d["rows"])+1)]
    thumbs = [(str(job/f"{i}.jpg"), f"{i}  ·  {span(r)}  ·  {r['score']:.3f}")
              for i,r in enumerate(d["rows"],1)]
    return clips, clips[0], thumbs, str(job/"search.json")


def choose_clip(clips, evt: gr.SelectData):
    if not clips or not isinstance(evt.index,int) or not 0 <= evt.index < len(clips):
        raise gr.Error("请先检索片段。")
    return clips[evt.index]


def describe(source, progress=gr.Progress()):
    job, d = execute("caption", source, "", 1, progress)
    rows = [[span(r),r["caption"]] for r in d["rows"]]
    return d["summary"], rows, [str(job/"captions.srt"), str(job/"caption.json")]


def benchmark():
    path = ROOT/"outputs/eval/baseline_v1.json"
    if not path.exists():
        return "<p>尚无完整评测结果。可运行基线脚本生成数据。</p>"
    rows = json.loads(path.read_text(encoding="utf-8"))
    cards = []
    for r in rows:
        title = {"charades_test_v1":"Charades-STA · Test","qv_val_v1":"QVHighlights · Val"}.get(r["run"],r["run"])
        scores = r["metrics_pct"]
        body = "".join(f'<div class="metric"><b>{scores[key]:.2f}%</b><small>{label}</small></div>'
                       for key,label in [("R@1/IoU=0.5","R@1 · IoU 0.5"),("R@5/IoU=0.5","R@5 · IoU 0.5"),("mIoU","mIoU")])
        cards.append(f'<div class="bench"><strong>{escape(title)}</strong><p>{r["queries"]:,} 条查询 · {r["videos"]:,} 个视频</p><div class="metrics">{body}</div></div>')
    return "".join(cards)


def header():
    return f"""<header class="brand"><div class="mark">
    <svg viewBox="0 0 36 36" width="34" height="34" fill="none" stroke="currentColor" stroke-linecap="round" stroke-width="3">
    <path d="M4 13v10M11 6v24M18 10v16M25 5v26M32 14v8"/></svg></div>
    <div><strong>VideoMind</strong><small>视频理解工作台</small></div>
    <span class="device">本地推理　·　GPU {GPU}</span></header>"""


def build():
    label = next(iter(EXAMPLES),None)
    first = str(EXAMPLES[label]) if label else None
    with gr.Blocks(title="VideoMind · 视频理解工作台", analytics_enabled=False) as ui:
        current = gr.State(first)
        clips = gr.State([])
        gr.HTML(header())
        with gr.Row(equal_height=False):
            with gr.Column(scale=5,min_width=320,elem_classes=["panel"]):
                gr.Markdown("### 视频源")
                player = gr.Video(value=first, label="原始视频", show_label=False, height=316,
                                  interactive=False, elem_id="source-video")
                with gr.Row():
                    sample = gr.Dropdown(choices=list(EXAMPLES), value=label, label="项目示例",
                                         visible=bool(EXAMPLES), show_label=False, scale=3,
                                         min_width=170, interactive=True)
                    upload = gr.UploadButton("上传视频", file_types=["video"], min_width=115, scale=1)
                source_name = gr.Textbox(value=Path(first).name if first else "请上传视频",
                                         show_label=False, interactive=False, container=False)
                gr.Markdown("仅分析画面，不读取声音。新视频首次处理需要生成索引和分段描述。",elem_classes=["note"])
            with gr.Column(scale=6,min_width=350,elem_classes=["panel"]):
                with gr.Tabs():
                    with gr.Tab("视频问答"):
                        question = gr.Textbox(label="你想了解什么？", lines=2, max_length=500,
                                              placeholder="例如，孩子看电脑和在户外打球，哪个先发生？")
                        send = gr.Button("回答问题", variant="primary")
                        response = gr.Textbox(label="回答",interactive=False,lines=2)
                        detail = gr.Markdown("回答会附上相关画面与时间段。",elem_classes=["note"])
                        evidence = gr.Gallery(label="画面证据",columns=1, height=205,
                                              object_fit="contain",interactive=False)
                        qa_file = gr.File(label="问答记录",interactive=False)
                    with gr.Tab("片段检索"):
                        query = gr.Textbox(label="描述你要找的画面", max_length=500,
                                           placeholder="例如，孩子在户外打篮球")
                        k = gr.Slider(1,5,value=3,step=1,label="候选片段数")
                        find = gr.Button("检索片段", variant="primary")
                        clip = gr.Video(label="播放匹配片段", interactive=False, height=210)
                        keyframes = gr.Gallery(label="点击关键帧切换片段 · 时间段 / 相似度",
                                               columns=3, height=160, interactive=False,
                                               object_fit="contain", allow_preview=False)
                        search_file = gr.File(label="检索记录",interactive=False)
                    with gr.Tab("摘要与字幕"):
                        generate = gr.Button("生成摘要与字幕", variant="primary")
                        summary = gr.Textbox(label="全片摘要", lines=3,interactive=False)
                        timeline = gr.Dataframe(headers=["时间段","画面描述"], datatype=["str","str"],
                                                column_widths=["27%","73%"], wrap=True,interactive=False,
                                                max_height=360,show_label=False)
                        caption_files = gr.File(label="下载 SRT 字幕和 JSON 描述",file_count="multiple",
                                                interactive=False)
                    with gr.Tab("评测结果"):
                        gr.Markdown("### 固定窗口基线\n每秒采样 1 帧，按 5 秒窗口内最高相似度排序。")
                        gr.HTML(benchmark())
                        gr.Markdown("指标按查询计算。R@1 和 R@5 表示前 1 或前 5 个片段包含匹配结果的查询占比。mIoU 是排名第一的时间段与标注的平均交并比。",elem_classes=["note"])
        reset = [current,player,source_name,sample,clips,response,detail,evidence,qa_file,
                 clip,keyframes,search_file,summary,timeline,caption_files]

        def switch(path, chosen=None):
            video = validate_video(path)
            return (str(video),str(video),video.name,chosen,[], "", "回答会附上相关画面与时间段。",
                    [],None,None,[],None,"",[],None)

        def select_example(name):
            return switch(EXAMPLES.get(name), name)

        sample.input(select_example,sample,reset,api_name="example",**SERIAL)
        upload.upload(lambda path: switch(path), upload, reset, api_name="upload_video",**SERIAL)
        send.click(answer,[current,question],[response,detail,evidence,qa_file],api_name="ask",**SERIAL)
        find.click(search,[current,query,k],[clips,clip,keyframes,search_file],api_name="search",**SERIAL)
        keyframes.select(choose_clip,clips,clip,queue=False,api_visibility="private")
        generate.click(describe,current,[summary,timeline,caption_files],api_name="describe",**SERIAL)
    return ui


def main():
    global GPU
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, choices=ALLOWED, default=4)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    GPU = args.gpu
    UPLOADS.mkdir(mode=0o700,exist_ok=True)
    JOBS.mkdir(parents=True,mode=0o700,exist_ok=True)
    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate",font=["system-ui","sans-serif"])
    ui = build()
    ui.queue(max_size=12).launch(server_name="127.0.0.1", server_port=args.port,
        share=False, inbrowser=False, footer_links=[], enable_monitoring=False, max_file_size="2gb",
        allowed_paths=[str(p) for p in EXAMPLES.values()],
        blocked_paths=[str(ROOT/name) for name in (".git","models","cache","logs",".ui-env")],
        theme=theme,css=Path(__file__).with_name("ui.css").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
