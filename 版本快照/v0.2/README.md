# 镜片反光斑位移现场求取的通道通行人脸识别系统

开发项目编号 LGM-2026-06，立项日期 2026年6月2日。

## 运行方式

安装依赖后执行：

```
pip install -r requirements.txt
python main.py
```

v1.0 起执行 `python reproduce.py` 可一键复现全部实验输出。

## 目录说明

| 路径 | 内容 |
| --- | --- |
| config.py | 采集条件、算例取值与六组实验数据的统计口径 |
| utils.py | 日志、进度、正态分布函数与矩阵辅助 |
| data_generator.py | 固定随机种子的通行帧序列生成 |
| lens_glint/ | 按说明书步骤 S1 至 S10 拆分的算法模块 |
| pipeline.py | 完整单向流水编排 |
| ablation.py | 消融实验配置与结果 |
| visualization.py | 结果图表 |
| reproduce.py | 一键复现入口 |
| data/ | 运行结果表 |
| logs/ | 电子运行日志 |

## 版本

版本快照与提交记录见上一级目录中的「版本快照」与「版本管理仓库」。
每个模块文件头标注引入版本、对应说明书步骤与研发日志日期。
