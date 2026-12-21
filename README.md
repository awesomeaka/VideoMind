# VideoMind

用中文搜索视频片段，生成带时间戳的描述和字幕，结合候选画面回答问题。采用固定处理流程。模型推理、索引和问答记录均保存在本机，Web 服务只监听回环地址。

## 项目结构

~~~text
VideoMind/
├── videomind/           # Python 包和统一命令入口
│   ├── core/            # GPU 约束、视频采样与 JSON 读写
│   ├── pipelines/       # 片段检索、视频描述、长视频问答
│   ├── evaluation/      # 数据集、指标、并行评测和报告
│   └── web/             # Gradio 界面、样式和独立推理进程
├── scripts/             # 启动界面、下载数据和运行基线
├── tests/               # CPU 单元测试与可选的界面集成测试
├── requirements/        # 推理和界面依赖
└── docs/                # 模块说明与评测协议
~~~

从项目根目录运行 `python -m videomind --help` 查看命令。旧的独立脚本入口已迁移为子命令，原先的模型、数据、缓存和输出目录不变。

## 快速开始

已在 Linux、Python 3.11、CUDA 12.8 和 NVIDIA L20 上验证。问答会在同一张卡上加载两个 8B 模型，测试峰值显存约 32 GiB。仅允许物理 GPU 4、5、6、7，默认使用 4。启动前请确认对应卡有足够空闲显存。

```bash
conda create -n videomind python=3.11 -y
conda activate videomind
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/inference.txt
python -m venv .ui-env
.ui-env/bin/python -m pip install -r requirements/ui.txt
```

从项目根目录运行。先把完整模型文件放入下列目录。检索模型需要自带的 scripts/qwen3_vl_embedding.py。

- [Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) 放在 `models/Qwen3-VL-Embedding-8B/`。
- [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) 放在 `models/Qwen3-VL-8B-Instruct/`，也可以用环境变量 `VIDEOMIND_VLM` 指向已下载的目录。

```bash
bash scripts/run_ui.sh --gpu 4 --port 7860
```

本机打开 [VideoMind](http://127.0.0.1:7860)。远程服务器使用 SSH 端口转发，示例命令为 `ssh -N -L 7860:127.0.0.1:7860 user@server`。页面与推理环境隔离，默认从创建 .ui-env 的 Python 启动推理，必要时设置 `VIDEOMIND_PYTHON` 为模型环境的解释器路径。

## 页面与命令

- 视频问答支持独立问题、证据时间段和四帧拼图。详见 [视频问答](docs/VIDEO_QA.md)。
- 片段检索每秒抽帧，以固定 5 秒窗口排序并导出片段。可点击候选关键帧切换播放。
- 摘要与字幕按 10 秒分段生成中文描述及 SRT。详见 [视频描述](docs/CAPTION.md)。
- 评测页读取本地完整基线，未生成时显示提示。详见 [评测协议](docs/EVALUATION.md)。

```bash
python -m videomind retrieve path/to/video.mp4 "有人在打篮球" -k 3 --gpu 4
python -m videomind caption path/to/video.mp4 --gpu 4
python -m videomind qa path/to/video.mp4 "人们在做什么运动？" --gpu 4
python -m unittest discover -s tests -q
```

服务启动且两段示例视频就绪后，执行 `.ui-env/bin/python tests/check_ui.py` 可用真实视频检查问答、检索、示例切换、上传与字幕导出。此检查会触发 GPU 推理。

## 数据与限制

代码仓库不含权重、视频、数据集、输出或缓存。无需下载基准数据集即可上传自己的视频。可选示例路径为 `examples/qa_demo.mp4` 和 `data/Charades-STA/videos/5NV2Z.mp4`。基准数据准备脚本为 `scripts/download_datasets.py`，请先了解数据许可与磁盘需求。完整评测测试依赖相应标注文件。

只分析视觉内容，无法根据声音回答。采样会漏掉短事件，生成内容可能出错，建议核对证据帧。上传文件与任务输出会保存在 ui_files、outputs 和 cache 目录，应按需要清理。服务仅供可信环境使用，不要直接暴露到公网。
