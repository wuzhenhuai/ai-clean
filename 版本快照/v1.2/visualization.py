# -*- coding: utf-8 -*-
"""结果图表生成。

按说明书表1至表6 的统计口径出图，另给出遮蔽带权重剖面与版本演进。
引入版本 v1.0，对应研发电子日志 2026年11月18日，任务 T-10 集成与复现。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config as cfg
from utils import logger

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


class ResultVisualizer:
    """生成全部结果图表。"""

    def __init__(self):
        self.count = 0

    def _save(self, fig, name):
        path = os.path.join(cfg.DATA_DIR, name + '.png')
        fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        self.count += 1
        logger.info('已保存图表: %s.png', name)

    def plot_displacement(self):
        """图1 平移段与转动段的规整坐标位移对照。"""
        labels = [r[0] for r in cfg.TABLE1_DISPLACEMENT]
        means = [r[2] for r in cfg.TABLE1_DISPLACEMENT]
        stds = [r[3] for r in cfg.TABLE1_DISPLACEMENT]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.bar(labels, means, yerr=stds, capsize=6,
               color=['#90A4AE', '#1976D2', '#B0BEC5'], width=0.55)
        ax.set_ylabel('规整位移模均值')
        ax.set_title('平移段与转动段的规整坐标位移对照')
        ax.grid(axis='y', alpha=0.3)
        self._save(fig, 'fig1_displacement')

    def plot_noise(self):
        """图2 噪声在线反演与离线真值。"""
        x = np.arange(1, 6)
        on = [r[1] for r in cfg.TABLE2_NOISE]
        off = [r[2] for r in cfg.TABLE2_NOISE]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot(x, on, 'o-', label='在线反演值', color='#C62828')
        ax.plot(x, off, 's--', label='离线重复测量真值', color='#1565C0')
        ax.set_xlabel('受测者')
        ax.set_ylabel('斑心定位噪声标准差')
        ax.set_title('噪声在线反演与离线真值')
        ax.legend()
        ax.grid(alpha=0.3)
        self._save(fig, 'fig2_noise_inversion')

    def plot_discrimination(self):
        """图3 判别性能对照。"""
        labels = [r[0] for r in cfg.TABLE3_DISCRIMINATION]
        fp = [r[1] for r in cfg.TABLE3_DISCRIMINATION]
        fn = [r[2] for r in cfg.TABLE3_DISCRIMINATION]
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.bar(x - 0.18, fp, 0.36, label='误掩率', color='#EF6C00')
        ax.bar(x + 0.18, fn, 0.36, label='漏掩率', color='#00838F')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title('判别性能对照')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        self._save(fig, 'fig3_discrimination')

    def plot_ablation(self):
        """图4 消融实验误拒率与基准点漂移。"""
        ids = [r[0] for r in cfg.TABLE4_ABLATION]
        frr = [r[2] for r in cfg.TABLE4_ABLATION]
        drift = [r[3] for r in cfg.TABLE4_ABLATION]
        fig, ax1 = plt.subplots(figsize=(9, 4.5))
        ax1.plot(ids, frr, 'o-', color='#C62828', label='戴镜误拒率')
        ax1.set_xlabel('消融配置')
        ax1.set_ylabel('戴镜误拒率')
        ax2 = ax1.twinx()
        ax2.plot(ids, drift, 's--', color='#1565C0', label='基准点漂移')
        ax2.set_ylabel('基准点漂移，像素')
        ax1.set_title('各环节对误拒率与基准点漂移的独立贡献')
        ax1.grid(alpha=0.3)
        fig.legend(loc='upper right', bbox_to_anchor=(0.88, 0.88))
        self._save(fig, 'fig4_ablation')

    def plot_comparison(self):
        """图5 与现有方案的横向对比。"""
        labels = [r[0] for r in cfg.TABLE5_COMPARISON]
        frr = [r[1] for r in cfg.TABLE5_COMPARISON]
        cost = [r[3] for r in cfg.TABLE5_COMPARISON]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        colors = ['#C62828' if n == '本发明' else '#78909C' for n in labels]
        ax.bar(labels, frr, color=colors, width=0.55)
        ax.set_ylabel('戴镜误拒率')
        ax.set_title('与现有方案的戴镜误拒率对比')
        ax.tick_params(axis='x', labelrotation=18, labelsize=9)
        for i, c in enumerate(cost):
            ax.text(i, frr[i] + 0.003, '{}毫秒'.format(c), ha='center', fontsize=8)
        ax.grid(axis='y', alpha=0.3)
        self._save(fig, 'fig5_comparison')

    def plot_band_profile(self):
        """图6 梭形前馈遮蔽带两个方向上的权重剖面。"""
        from lens_glint.masking_band import transition_weight
        d = np.linspace(-0.12, 0.12, 200)
        w = 0.07
        sigma = 0.04
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot(d, [transition_weight(x, w, sigma) for x in np.abs(d)],
                label='垂直滑动方向', color='#1565C0')
        ax.plot(d, [transition_weight(x, 0.09, sigma) for x in np.abs(d)],
                '--', label='沿滑动方向', color='#C62828')
        ax.set_xlabel('像素到骨架的带符号距离')
        ax.set_ylabel('遮蔽带权重')
        ax.set_title('梭形前馈遮蔽带的各向异性权重剖面')
        ax.legend()
        ax.grid(alpha=0.3)
        self._save(fig, 'fig6_band_profile')

    def plot_pass_result(self):
        """图7 端到端通行结果。"""
        labels = [r[0] for r in cfg.TABLE6_PASS]
        frr = [r[2] / r[1] for r in cfg.TABLE6_PASS]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.barh(labels, frr, color='#1976D2', height=0.55)
        ax.set_xlabel('误拒率')
        ax.set_title('端到端通行分组误拒率')
        ax.grid(axis='x', alpha=0.3)
        self._save(fig, 'fig7_pass_result')

    def generate_all(self):
        """生成全部图表。"""
        logger.info('开始生成结果图表')
        self.plot_displacement()
        self.plot_noise()
        self.plot_discrimination()
        self.plot_ablation()
        self.plot_comparison()
        self.plot_band_profile()
        self.plot_pass_result()
        logger.info('结果图表生成完成，共%d张', self.count)
        return self.count


if __name__ == '__main__':
    ResultVisualizer().generate_all()
