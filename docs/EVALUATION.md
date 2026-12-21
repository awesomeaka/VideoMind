# VideoMind 统一时序定位评测

输入是一条查询和指定的视频，输出按分数排序的候选时间段。这里评测视频内定位，不包含全库视频检索或精彩程度预测。

## 运行

在 L208 项目目录使用 videomind 环境。一次调用会创建新目录，拒绝覆盖已有实验。主进程和评分工具不使用 GPU。推理只接受物理卡 4、5、6、7。每个子进程先按 nvidia-smi 索引取 UUID，在导入 torch 前单独设置 CUDA_VISIBLE_DEVICES，核对可见卡数量和 UUID 后再加载模型。因此日志中的 logical=0 指该子进程唯一可见的卡。

```bash
cd VideoMind
conda activate videomind
python -m unittest discover -s tests -v
python -m videomind evaluate --dataset charades --split train --limit 100 --gpus 4 5 6 7
```

已启动的 v1 用以下命令查看进度或重新核验。结束前只显示已写入的查询数，完成后校验标注摘要、逐条重算指标并检查时间范围与帧总数。

```bash
python -m videomind report --save charades_test_v1 qv_val_v1
tail -n 1 outputs/eval/*_v1/gpu_*.log
tail -n 10 logs/baseline_v1.log
```

需要重跑时另取标签。以下示例用同一套特征缓存依次跑两个数据集，切勿与同名任务并发运行。

```bash
nohup bash scripts/run_baseline.sh rerun01 >logs/baseline_rerun01.log 2>&1 </dev/null &
```

单独跑某个 split 也可以。更换窗口长度会复用同一组视频特征，便于比较。请先在训练集上选择超参数。

```bash
python -m videomind evaluate --dataset charades --split test --gpus 4 5 6 7
python -m videomind evaluate --dataset qv --split val --gpus 4 5 6 7
```

## 数据与指标

- Charades-STA 读取 train/test，qid 是从 1 开始的原始行号。训练集 12,408 行中有 4 行终点早于起点。无效区间记录在 invalid_gt.jsonl 并明确计数，测试集 3,720 行均有效。--limit 指读取的原始查询行数。
- QVHighlights 读取 train/val，沿用标注 qid 和视频内相对时间。保留全部 relevant_windows，验证集 1,550 条。test 没有公开时间段，程序拒绝评分。
- 输入按视频分组，每个视频只编码一次。GPU 进程的输入只含 vid、可选的公开时长、qid 和文本。原始 GT 只用于离线评分，终点超出实测时长也原样保留。
- 统一协议按查询等权，单位为百分比。tIoU 采用连续秒数的交集长度除以并集长度，不加 1。每个候选对多个真值取最大 tIoU。mIoU 取每条查询排名第一的 tIoU 再平均。R@K/IoU=t 统计前 K 项至少一个候选达到阈值（含等号）的查询比例，K 为 1、5，阈值为 0.3、0.5、0.7。空列表按 0 分，漏行、重复 qid、视频 ID 不一致或非有限分数会报错。QVHighlights 这里是统一定位指标，未计算官方 mAP 或高光检测指标。
- audit.json 的 bound_pct 是固定网格的理想上限。它在预测结束后根据 GT 遍历每个 5 秒格子，取每条查询可能得到的最高 tIoU，含末尾短窗口。该上限假设所有格子都可被选中，不能作为模型分数。gt_beyond_video 统计真值终点超过评测时长的查询数。

## 推理与文件

- v1 使用本地 Qwen3-VL-Embedding-8B，BF16、SDPA、默认提示词、原始查询文本。每秒取第一帧，等比缩小到最长边不超过 640，批大小 32。视频帧与查询向量分别归一化后计算余弦相似度。按 0 秒起始的非重叠 5 秒窗口取帧最高分，等分时优先较早的帧或窗口。最后一个窗口截到实际视频末尾，QVHighlights 还限制在公开时长内。最多保留 10 个窗口。
- videomind/pipelines/retrieve.py 与评测共用 videomind/core/moment.py 的时间戳读取和窗口排序。videomind/evaluation/protocol.py 实现适配与评分。videomind/evaluation/runner.py 是入口，videomind/evaluation/worker.py 负责单卡推理，videomind/evaluation/report.py 负责检查。
- 结果在 outputs/eval/<run>/ 下。config.json 记录配置、数据哈希与卡号。inputs_*.jsonl、gpu_*.log、stats_*.json 与 pred_*.jsonl 分别为各卡的输入、日志、资源统计与中间输出。predictions.jsonl 按原查询顺序排列，details.jsonl 含 GT、第一名及匹配度，metrics.json 仅在所有查询完成并通过校验后写出。
- timing.inference_wall_s 是多进程端到端推理墙钟秒数，包含模型加载、视频解码和缓存 I/O，排除最终 CPU 评分。image_s、text_s、rank_s 是各卡相应阶段的累计时间，不能直接相加当作墙钟耗时。frames 是不重复视频的采样帧总数，new_frames 是本轮新编码帧数，hits 是命中特征缓存的视频数，max_peak_allocated_gib 是各卡中最大的 PyTorch 分配峰值。
- cache/eval/ 根据模型文件信息、软件版本、图像尺寸、视频路径、大小、修改时间、时长等隔离缓存，逐视频原子写入。中断后使用新的 --run 重新执行即可复用完整缓存，查询向量会重新编码。若改动特征预处理逻辑，应同步更新 videomind/evaluation/runner.py 中的特征版本号。

## 接入其他方法

输出 UTF-8 JSONL，每个 qid 一行。每段格式为 [开始秒, 结束秒, 分数]，按分数降序重新排序。视频和查询 ID 应与同一 split 完全一致。示例仅展示结构。

```json
{"qid":1,"vid":"3MSZA","pred_relevant_windows":[[0,5,0.8],[5,10,0.4]]}
```

```bash
python -m videomind evaluate --dataset charades --split test --predictions my_predictions.jsonl --run external01
```

外部评分只用 CPU，无需复制评测逻辑或加载模型。

## v1 完整基线结果

结果汇总保存在 outputs/eval/baseline_v1.json。表中指标为百分比，上限对应固定 5 秒网格在 IoU ≥ 0.5 的理论召回率。

| 数据 | 查询 | 视频 | R@1 0.3 | R@1 0.5 | R@1 0.7 | R@5 0.5 | mIoU | 网格上限 | 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Charades-STA test | 3720 | 1334 | 52.26 | 29.52 | 12.37 | 61.42 | 31.68 | 65.08 | 411.14 s |
| QVHighlights val | 1550 | 1519 | 20.26 | 5.61 | 1.68 | 15.16 | 19.10 | 22.00 | 2655.35 s |

以上采用 decimal-tiou-v2，以十进制时间戳计算交集、并集和比值，再转为浮点数，避免恰好在阈值上的查询因浮点减法被误判。初次日志的 DONE 行使用旧评分，最终以 FINAL 行和输出目录的 metrics.json 为准。旧版 Charades-STA 结果备份在 charades_test_v1/before_decimal_fix/。预测窗口没有改动，两个 split 都使用全部查询。Charades-STA 共有 551 条查询、QVHighlights 有 5 条查询的标注终点超过实际评测视频时长，评分保留原始标注。
