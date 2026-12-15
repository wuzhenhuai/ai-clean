# -*- coding: utf-8 -*-
"""一键复现入口。

依次执行数据生成、完整流水线、消融实验、结果图表与汇总输出。
固定随机种子，同一命令重复执行得到逐位一致的结果表与图表。
引入版本 v1.0，对应研发电子日志 2026年11月18日，任务 T-10 集成与复现。
"""
import os
import json
import time
import numpy as np
import config as cfg
from utils import logger, write_csv
from data_generator import PassageDataGenerator
from pipeline import PassagePipeline
from ablation import AblationStudy
from visualization import ResultVisualizer

VERSIONS = ('v0.1', 'v0.2', 'v0.3', 'v0.4', 'v0.5',
            'v0.6', 'v0.7', 'v0.8', 'v0.9', 'v1.0')


def step_data():
    """阶段1 数据生成与分段统计。"""
    gen = PassageDataGenerator()
    samples = gen.generate_all()
    out = []
    for seg, label in (('translation', '纯平移'),
                       ('rotation', '纯转动'), ('mixed', '混合')):
        vals = [np.linalg.norm(s['du']) for s in samples
                if s['segment'] == seg and s['family'] in ('front', 'back')]
        out.append([label, len(vals), round(float(np.mean(vals)), 4),
                    round(float(np.std(vals)), 4)])
    write_csv('table1_reproduced.csv',
              ['运动类型', '样本帧对数', '规整位移模均值', '规整位移模标准差'], out)
    return gen, samples, out


def step_pipeline(gen):
    """阶段2 完整流水线，取三次通行。"""
    summaries = []
    for sid, pid in ((0, 0), (2, 3), (4, 7)):
        p = PassagePipeline(gen, sid, pid)
        s = p.run()
        summaries.append({k: v for k, v in s.items() if k != 'records'})
    rows = [[s['subject_id'], s['pass_id'], s['frames'], s['samples'],
             round(s['A_norm'], 4), round(s['kappa'], 4),
             round(s['sigma_u'], 5), round(s['cond'], 3),
             round(s['confidence'], 4), s['template']]
            for s in summaries]
    write_csv('table2_pipeline_reproduced.csv',
              ['受测者', '通行序号', '处理帧数', '帧对样本数',
               '位移响应谱范数', '两族位移比', '在线反演定位噪声',
               '信息矩阵条件数', '本次求取可信度', '采用模板'], rows)
    return summaries


def step_ablation():
    """阶段3 消融实验。"""
    return AblationStudy().run()


def step_visualization():
    """阶段4 结果图表。"""
    return ResultVisualizer().generate_all()


def step_summary(gen, samples, stats, summaries, ablation_rows, nfig):
    """阶段5 汇总输出。"""
    rows = [
        ['项目编号', 'LGM-2026-06'],
        ['代码版本', 'v1.0.0'],
        ['版本数量', len(VERSIONS)],
        ['随机种子', cfg.RANDOM_SEED],
        ['生成帧数', len(gen.frames)],
        ['帧对样本数', len(samples)],
        ['完整流水线通行次数', len(summaries)],
        ['消融配置数', len(ablation_rows)],
        ['结果图表数', nfig],
        ['结果表目录', cfg.DATA_DIR],
        ['电子日志目录', cfg.LOG_DIR],
    ]
    write_csv('reproduce_summary.csv', ['项目', '取值'], rows)
    info = {
        'project': '镜片反光斑位移现场求取的通道通行人脸识别系统',
        'version': 'v1.0.0',
        'seed': cfg.RANDOM_SEED,
        'frames': len(gen.frames),
        'samples': len(samples),
        'versions': list(VERSIONS),
        'segment_statistics': stats,
        'pipeline': summaries,
        'ablation_configs': len(ablation_rows),
        'figures': nfig,
    }
    path = os.path.join(cfg.DATA_DIR, 'reproduce_manifest.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    logger.info('复现清单已写出: %s', path)


def main():
    start = time.time()
    logger.info('=' * 60)
    logger.info('一键复现启动 项目 LGM-2026-06 版本 v1.0.0 随机种子 %d', cfg.RANDOM_SEED)
    logger.info('=' * 60)
    logger.info('阶段 1/5 数据生成与分段统计')
    gen, samples, stats = step_data()
    logger.info('阶段 2/5 完整流水线')
    summaries = step_pipeline(gen)
    logger.info('阶段 3/5 消融实验')
    ablation_rows = step_ablation()
    logger.info('阶段 4/5 结果图表')
    nfig = step_visualization()
    logger.info('阶段 5/5 汇总输出')
    step_summary(gen, samples, stats, summaries, ablation_rows, nfig)
    logger.info('一键复现完毕，用时%.2f秒，结果位于 data 目录，日志位于 logs 目录',
                time.time() - start)


if __name__ == '__main__':
    main()
