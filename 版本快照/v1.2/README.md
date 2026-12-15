# 镜片反光斑位移现场求取的通道通行人脸识别系统

开发项目编号 LGM-2026-06，立项日期 2026年6月2日，集成版本 v1.0.0 定稿于 2026年11月18日，公开数据接入版本 v1.1，公式索引版本 v1.2.0。

## 运行环境

Python 3.10 及以上，依赖仅 numpy 与 matplotlib。

```
pip install -r requirements.txt
python main.py
python reproduce.py
python -m formula_index
```

`main.py` 执行数据获取、主处理流程与结果可视化三阶段。
`reproduce.py` 执行阶段0至阶段6完整复现，含公式索引核验、消融实验与汇总清单。
随机种子固定为 20261118，同一命令重复执行得到逐位一致的结果表与图表。

## 目录说明

| 路径 | 内容 |
| --- | --- |
| config.py | 采集条件、算例取值与六组实验数据的统计口径 |
| utils.py | 日志、进度、正态分布函数与矩阵辅助 |
| data_generator.py | 固定随机种子的通行帧序列生成 |
| lens_glint/ | 按说明书步骤 S1 至 S10 拆分的算法模块 |
| pipeline.py | 完整单向流水编排 |
| ablation.py | 十二组消融配置与结果 |
| visualization.py | 七张结果图表 |
| reproduce.py | 一键复现入口 |
| formula_index.py | 式(1)至式(31)与判据C1至C5的代码落点索引及算例核验 |
| data/ | 运行结果表与图表 |
| logs/ | 电子运行日志 |

## 代码与说明书步骤对应

| 模块 | 说明书步骤 | 权利要求 | 引入版本 |
| --- | --- | --- | --- |
| lens_glint/geometry.py | S1 佩戴判定与规整坐标系 | 1、4 | v0.2 |
| lens_glint/spot_detector.py | S2 候选斑提取 | 1 | v0.3 |
| lens_glint/pose_observer.py | S3 三路姿态观测量 | 4 | v0.4 |
| lens_glint/displacement_model.py | S3 等分方向条件与位移响应 | 1、6 | v0.4 |
| lens_glint/noise_inversion.py | S4 分段与噪声在线反演 | 3 | v0.5 |
| lens_glint/local_regression.py | S4 局部加权稳健回归 | 2 | v0.5 |
| lens_glint/hypothesis_test.py | S5 三假设判别与两族互校 | 5、6 | v0.6 |
| lens_glint/masking_band.py | S6 梭形前馈遮蔽带 | 7 | v0.7 |
| lens_glint/weighted_flow.py | S6 加权帧间位移场求解 | 1、7 | v0.7 |
| lens_glint/frame_borrowing.py | S7 跨帧取用 | 1、9 | v0.8 |
| lens_glint/feature_aggregation.py | S7 按转角分组聚合 | 1、9 | v0.8 |
| lens_glint/boundary_crossing.py | S8 边界穿越 | 8 | v0.9 |
| lens_glint/excitation_bypass.py | S9 激励与旁路 | 10 | v0.9 |
| lens_glint/dual_template.py | S10 注册侧双模板 | 10 | v0.9 |
| pipeline.py | 图10 总体流程 | 1 | v1.0 |

## 公式与代码对应

按说明书具体实施方式中公式出现顺序统一编号式(1)至式(31)，另登记判据C1至C5。
各算法模块的函数文档字符串标注所对应式号，`formula_index.py` 集中登记公式本体、主要符号、
所处步骤、对应权利要求与附图、承接代码文件与函数、引入版本及核验命令。
执行 `python -m formula_index` 写出公式与代码对应表、判据与代码对应表、公式算例核验表。

## 复现输出

`data/` 目录写出表1至表4口径的复现结果表、三次通行的流水线结果表、复现汇总表与清单，
另给出七张结果图表、三张公式索引表。`logs/system_run.log` 记录每次运行的完整电子日志。

## 版本管理

版本快照与提交记录见上一级目录中的「版本快照」与「版本管理仓库」。
共十二个版本，从 v0.1 到 v1.2，每个模块文件头标注引入版本、对应说明书步骤、式号与研发日志日期。
