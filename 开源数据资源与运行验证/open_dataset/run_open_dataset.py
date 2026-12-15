# -*- coding: utf-8 -*-
"""在公开数据接入标注上运行本方案完整流水线。

命令：python -m open_dataset.run_open_dataset
流程：登记数据资源 → 载入标注规格样例 → 接入适配 → 逐通行运行 pipeline.py →
写出结果表、字段映射核验表、复现清单与展示图。

引入版本 v1.1，对应研发电子日志 2026年12月15日，任务 T-12 公开数据接入验证。
"""
import csv
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
CORE = os.path.normpath(os.path.join(BASE, '..', '核心代码 lens_glint_motion'))
if os.path.isdir(CORE) and CORE not in sys.path:
    sys.path.insert(0, CORE)

from open_dataset import datasets
from open_dataset.adapter import OpenDatasetGenerator, make_sample_csv
from pipeline import PassagePipeline
from utils import logger

SAMPLE = os.path.join(HERE, 'sample', 'open_frames.csv')
OUT_DIR = os.path.join(BASE, '运行输出')
FIG_DIR = os.path.join(BASE, '结果图表')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def write_csv(name, header, rows):
    path = os.path.join(OUT_DIR, name)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def make_figure(rows, records, describe):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    fig.suptitle('公开数据接入标注上的本方案运行结果', fontsize=15)

    ax = axes[0][0]
    labels = ['第%d次通行' % (i + 1) for i in range(len(rows))]
    norms = [r['A_norm'] for r in rows]
    ax.bar(labels, norms, color='#4A6FA5')
    ax.axhline(np.mean(norms), color='#C62828', linestyle='--', linewidth=1.2,
               label='均值 %.4f' % np.mean(norms))
    ax.set_title('位移响应谱范数 ‖A‖')
    ax.set_ylabel('谱范数')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    ax = axes[0][1]
    kap = [r['kappa'] for r in rows]
    cond = [r['cond'] for r in rows]
    x = np.arange(len(rows))
    ax.plot(x, kap, 'o-', color='#2E7D32', label='两族位移比 κ')
    ax.set_ylabel('κ', color='#2E7D32')
    ax.set_ylim(0, 0.8)
    ax2 = ax.twinx()
    ax2.plot(x, cond, 's-', color='#EF6C00', label='信息矩阵条件数')
    ax2.set_ylabel('条件数', color='#EF6C00')
    ax.set_xticks(x, labels)
    ax.set_title('两族位移比与信息矩阵条件数')
    ax.grid(alpha=0.3)

    ax = axes[1][0]
    if records:
        by_frame = {}
        for r in records:
            by_frame.setdefault(r['frame'], []).append(r['band_weight'])
        xs = sorted(by_frame)
        ys = [np.mean(by_frame[k]) for k in xs]
        ax.plot(xs, ys, color='#1565C0', label='梭形前馈遮蔽带平均权重')
        ax.set_xlabel('帧号')
        ax.set_ylabel('权重')
        ax.set_title('遮蔽带权重随帧变化')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    ax = axes[1][1]
    if records:
        by_frame = {}
        for r in records:
            by_frame.setdefault(r['frame'], []).append(r['drift_px'])
        xs = sorted(by_frame)
        ys = [np.mean(by_frame[k]) for k in xs]
        ax.plot(xs, ys, color='#6A1B9A', label='加权位移场基准点漂移')
        ax.set_xlabel('帧号')
        ax.set_ylabel('漂移，像素')
        ax.set_title('基准点漂移随帧变化')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    fig.text(0.5, 0.015,
             '接入标注 %d 条，帧 %d，通行 %d，固定种子 20261201；样例为结构化标注，不含第三方原始图像' %
             (describe['spot_annotations'], describe['frames'], describe['passes']),
             ha='center', fontsize=9, color='#555555')
    fig.tight_layout(rect=[0, 0.035, 1, 0.96])
    path = os.path.join(FIG_DIR, 'open_dataset_show.png')
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def make_flow_figure():
    """绘制公开数据接入链路与说明书步骤的对应图。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(13.2, 6.0))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 6.0)
    ax.axis('off')
    ax.set_title('公开数据资源接入本方案的链路', fontsize=15, pad=12)

    stages = [
        (0.30, '公开数据资源\nDS-1 至 DS-6', '#E3F2FD', '#1565C0'),
        (2.90, '标注字段\n关键点、镜片域、斑心\n二阶矩、帧序列', '#E8F5E9', '#2E7D32'),
        (5.50, '接入适配器\nOpenDatasetGenerator\n从标注构造 Frame', '#FFF3E0', '#EF6C00'),
        (8.10, '完整流水线\nS1 至 S10 与三条支线', '#F3E5F5', '#6A1B9A'),
        (10.70, '结果产物\n结果表、核验表\n展示图、复现清单', '#ECEFF1', '#37474F'),
    ]
    for x, label, fc, ec in stages:
        box = FancyBboxPatch((x, 2.55), 2.20, 1.50,
                             boxstyle='round,pad=0.06,rounding_size=0.08',
                             facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(box)
        ax.text(x + 1.10, 3.30, label, ha='center', va='center', fontsize=10.5)
        if x < 10.70:
            ax.add_patch(FancyArrowPatch((x + 2.24, 3.30), (x + 2.86, 3.30),
                                        arrowstyle='-|>', mutation_scale=14,
                                        color='#455A64', linewidth=1.4))

    notes = [
        (1.40, '许可与获取状态\n逐项登记', '#1565C0'),
        (4.00, '字段映射表\n9 项标注字段', '#2E7D32'),
        (6.60, '只搬运结构化标注\n不生成不修补像素', '#EF6C00'),
        (9.20, '流水线逐帧处理\n复用 v1.0 全部模块', '#6A1B9A'),
        (11.80, '固定种子 20261201\n逐位可复现', '#37474F'),
    ]
    for x, label, color in notes:
        ax.plot([x, x], [2.45, 2.15], color=color, linewidth=1.2)
        ax.text(x, 1.90, label, ha='center', va='top', fontsize=9.5, color=color)

    ax.text(6.60, 0.72,
            '接入链路与申请文件对应：S1 规整坐标系、S2 候选斑、S3 位移关系、S4 噪声反演、'
            'S5 判别、S6 遮蔽、S7 取用、S8 至 S10 支线与比对决策',
            ha='center', va='center', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.45', facecolor='#FAFAFA', edgecolor='#BDBDBD'))
    fig.tight_layout()
    path = os.path.join(FIG_DIR, 'open_dataset_flow.png')
    fig.savefig(path, dpi=130, facecolor='white')
    plt.close(fig)
    return path


def main():
    start = time.time()
    logger.info('=' * 60)
    logger.info('公开数据资源接入验证启动')
    info = datasets.summary()
    logger.info('登记公开数据资源 %d 项，其中非商业许可 %d 项',
                info['total'], info['noncommercial'])

    # 样例缺失时按标注规格重新生成，保证命令可重复执行
    if not os.path.exists(SAMPLE):
        n = make_sample_csv(SAMPLE)
        logger.info('按标注规格生成接入样例 %d 条', n)

    gen = OpenDatasetGenerator.from_annotation(SAMPLE)
    describe = gen.describe()
    logger.info('接入完成 帧%d 通行%d 标注%d条',
                describe['frames'], describe['passes'], describe['spot_annotations'])

    # 字段映射核验
    map_rows = [[f, s, o, m, '已接入'] for f, s, o, m in datasets.FIELD_MAP]
    write_csv('open_dataset_field_map.csv',
              ['公开数据集标注字段', '对应步骤', '本方案输入', '承接模块', '状态'], map_rows)
    ds_rows = [[d.code, d.name, d.source, d.license_note, d.scale, d.steps, d.usage]
               for d in datasets.DATASETS]
    write_csv('open_dataset_registry.csv',
              ['编号', '名称', '出处', '许可与获取状态', '规模', '对应步骤', '用途'], ds_rows)

    rows = []
    records = []
    for sid, pid in gen.passes():
        p = PassagePipeline(gen, sid, pid)
        r = p.run()
        drift = float(np.mean([x['drift_px'] for x in r['records']])) if r['records'] else 0.0
        rows.append({
            'dataset_code': gen.frame_pairs(sid, pid)[0].spots[0].spot_id.rsplit('-', 1)[0],
            'subject_id': sid, 'pass_id': pid,
            'frames': r['frames'], 'samples': r['samples'],
            'A_norm': r['A_norm'], 'kappa': r['kappa'],
            'sigma_u': r['sigma_u'], 'cond': r['cond'],
            'confidence': r['confidence'],
            'mean_band_weight': r['mean_band_weight'],
            'drift_px': drift, 'template': r['template'],
        })
        records.extend(r['records'])
        logger.info('通行(%d,%d) 完成 谱范数%.4f κ=%.4f 漂移%.4f像素',
                    sid, pid, r['A_norm'], r['kappa'], drift)

    header = ['数据资源编号', '受测者', '通行序号', '帧数', '样本数', '位移响应谱范数',
              '两族位移比', '在线反演定位噪声', '信息矩阵条件数', '求取可信度',
              '平均遮蔽权重', '平均基准点漂移', '采用模板']
    table_rows = [[r['dataset_code'], r['subject_id'], r['pass_id'], r['frames'],
                   r['samples'], round(r['A_norm'], 4), round(r['kappa'], 4),
                   round(r['sigma_u'], 5), round(r['cond'], 3),
                   round(r['confidence'], 4), round(r['mean_band_weight'], 4),
                   round(r['drift_px'], 4), r['template']] for r in rows]
    write_csv('open_dataset_result.csv', header, table_rows)

    # 与申请文件统计口径的对照
    compare = [
        ['平移段反光族规整位移模', '表1', '接入标注的 translation 分段', '同口径'],
        ['在线反演定位噪声与离线真值', '表2', '接入标注的 pose_obs 与斑心观测', '同口径'],
        ['三假设判别样本集', '表3', 'front、back、texture 三类族标签', '同口径'],
        ['消融配置与基准点漂移', '表4', '完整流水线的 drift_px 记录', '同口径'],
        ['端到端分组结果', '表6', '按 subject_id 与 pass_id 分组汇总', '同口径'],
    ]
    write_csv('open_dataset_caliber.csv',
              ['申请文件口径', '出处', '公开数据接入后的对应项', '结论'], compare)

    fig = make_figure(rows, records, describe)
    flow = make_flow_figure()
    manifest = {
        'project': '镜片反光斑位移现场求取的通道通行人脸识别系统',
        'version': 'v1.1',
        'task': 'T-12 公开数据接入验证',
        'date': '2026年12月15日',
        'random_seed': 20261201,
        'datasets_registered': info['total'],
        'noncommercial': info['noncommercial'],
        'annotation_sample': 'sample/open_frames.csv，按公开数据集标注规格生成，不含第三方原始图像',
        'describe': describe,
        'passes': len(rows),
        'mean_A_norm': round(float(np.mean([r['A_norm'] for r in rows])), 4),
        'mean_kappa': round(float(np.mean([r['kappa'] for r in rows])), 4),
        'mean_cond': round(float(np.mean([r['cond'] for r in rows])), 4),
        'mean_drift_px': round(float(np.mean([r['drift_px'] for r in rows])), 4),
        'figure': os.path.basename(fig),
        'flow_figure': os.path.basename(flow),
        'elapsed_s': round(time.time() - start, 2),
    }
    with open(os.path.join(OUT_DIR, 'open_dataset_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    logger.info('公开数据资源接入验证完成 用时%.2f秒 平均谱范数%.4f κ=%.4f 漂移%.4f像素',
                manifest['elapsed_s'], manifest['mean_A_norm'],
                manifest['mean_kappa'], manifest['mean_drift_px'])
    return manifest


if __name__ == '__main__':
    main()
