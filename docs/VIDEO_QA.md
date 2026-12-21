# VideoMind 长视频问答

在 L208 的 videomind 环境运行。一次可传入多个独立问题，共用视频索引和模型，问题之间不保存对话状态。

```bash
cd VideoMind
conda activate videomind
python -m videomind qa examples/qa_demo.mp4 \
  "室外球场上的人们在做什么运动？" \
  "孩子看笔记本电脑和在户外打球，哪个先发生？" --gpu 4
```

把视频路径换成自己的文件即可。--gpu 仅接受物理 GPU 4、5、6、7 中的一张，默认 4。两个模型共用该卡，按物理 UUID 隔离，显存不足时不自动换卡。-k 默认取 6 个候选片段，可设 1–8。跨事件比较建议保留默认值。

## 流程

1. videomind/pipelines/caption.py 按 10 秒分段、2 FPS 生成中文描述。复用输出目录中来源文件路径、大小、修改时间、模型、提示词和参数一致的描述。首次处理会生成全片描述和 SRT。
2. Qwen3-VL-8B-Instruct 将比较类问题拆成不同事件的检索词。videomind/pipelines/retrieve.py 使用 Qwen3-VL-Embedding-8B 建立 1 FPS 画面向量索引，复用 cache 中的索引文件。每次问答重新编码问题和片段描述。
3. 计算每段的最高画面相似度及描述相似度，按两个排名的倒数加和排序，再从不同检索词的结果中轮流选取、去重、按时间排序。
4. 回到原视频，对每个候选段检查 4 帧，包含匹配分最高的帧。将这些画面与中文描述同时输入生成模型。若回答未提供有效证据编号或解析失败，返回“现有画面不足以确认。”，可查 model_output 区分原因。

## 输出与限制

每次执行写到 outputs/qa/<视频名>/<运行时间>/。answers.json 的 results 包含问题、检索词、回答、证据 evidence、全部候选 candidates 和模型原始文本。每项证据含起止秒数、描述、匹配分、关键帧文件 image、带时间戳的四帧拼图 sheet。起止时间是候选片段范围，不是精确动作边界。图像与 JSON 在同一目录。

示例 examples/qa_demo.mp4 来自 QVHighlights 同一来源 bP5KfdFJzC4 的五段连续视频，从原始视频的第 60 秒起，按起点 60、210、360、510、660 顺序拷贝视频轨，约 725.87 秒。结果时间都从示例第 0 秒起算。原始数据未修改，问答不读取人工查询或标注。

本版只分析画面。检索和采样可能漏掉短动作，不能保证找出全片所有事件或回答对白、音乐问题。测试用例只验证接口、采样和流程，不代表任务准确率。

```bash
python -m unittest discover -s tests -q
```
