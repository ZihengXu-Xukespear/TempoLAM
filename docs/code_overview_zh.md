# TempoLAM 代码内容

本代码包提供 RoboCasa365 和 RoboDojo 仿真流程，真机代码与数据不在交付范围。

| 内容 | 位置 | 作用 |
|---|---|---|
| 事件内容编码 ECE | src/tempolam/models.py、runtime.py | 因果状态编码、事件码保持、边界判断、有序事件记忆 |
| 时间映射 ATM | models.py、runtime.py | 时间戳归一化视觉变化、EMA、事件内命令历史及动态条件 |
| 冻结策略连接 | xr1.py、policy.py | 事件/tempo双残差、原生flow解码、在线输入缓存 |
| 数据准备 | preprocessing.py、data.py、scripts/prepare_*.py | DINOv2特征、UVD分段、轨迹划分、训练集统计与原生输入 |
| 训练 | training.py、scripts/train.py、calibrate_boundary.py | 顺序重放、联合损失、选模、恢复与验证集边界校准 |
| 评测 | benchmarks.py、tempo.py、metrics.py | 原生任务评测、时间干预、结果完整性与指标聚合 |
| 表征分析 | baselines.py、export_event_embeddings.py、evaluate_retrieval.py、plot_tsne.py | Pooling/GRU基线、因果入口检索及可视化 |
| GPU环境 | environment/、install_environment.py、check_environment.py | Python3.12、CUDA12.8及固定依赖 |
| GPU验证 | check_gpu.py、check_native_gpu.py | 核心模型CUDA前后向、真实预训练权重和动作接口检查 |

默认训练和评测参数位于 configs，命令行可覆盖。训练仍按验证动作损失选择checkpoint，边界阈值通过验证集F1校准。运算入口默认CUDA；数据读取、文件输出和UVD数值处理仍使用适合这些工作的主机操作。

下载、特征、训练、校准和评测由 scripts/run_pipeline.py 连接。资产路径需指向用户自己的服务器目录。权重、数据、视频和训练状态不包含在源码包中。
