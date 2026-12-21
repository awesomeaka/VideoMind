# VideoMind 视频内容描述

在 L208 上运行，一次可以传入一个或多个视频，同一进程复用模型。

```bash
cd VideoMind
conda activate videomind
python -m videomind caption data/Charades-STA/videos/5NV2Z.mp4 --gpu 4
```

也可以直接传入 videomind/pipelines/retrieve.py 导出的 MP4 片段。输出的秒数以输入文件起点为零点。

- 默认使用物理卡 4。--gpu 只接受 4、5、6、7 中的一张，按 UUID 隔离并核对物理卡后才载入权重。
- 使用 L208 现有的 Qwen3-VL-8B-Instruct 生成模型，离线 BF16 推理。默认权重路径见 videomind/pipelines/caption.py 中的 MODEL。可用 --model 指向其他本地兼容模型目录。
- 按解码时间戳每秒采 2 帧，每 10 秒生成一条中文描述。--segment-seconds 可设为 1 到 30 的整数，--fps 可设为 1 或 2。末段保留实际时长。送入模型时补齐偶数帧，JSON 只记录实际采样时刻。
- 每次执行创建 outputs/captions/<视频名>/<运行时间>/，用 --output-dir 指定其他输出根目录。captions.json 含 summary、segments、采样时刻、模型和 GPU 信息，captions.srt 可作为外部字幕加载。elapsed_s 不含首次模型加载，显存峰值按整个进程记录。
- 只分析画面，不使用标注或音频。摘要由片段描述合并，可能遗漏快速动作或误判动作先后，时间范围是固定采样窗口。当前用于短视频和片段，超长视频的摘要尚未做分层合并。
- CPU 测试命令为 `python -m unittest discover -s tests -q`。

已验证的样例在 outputs/captions/5NV2Z/20261221_081255_162784/ 和 outputs/captions/3MSZA/20261221_081300_013335/。
