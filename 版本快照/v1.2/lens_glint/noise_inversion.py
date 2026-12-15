# -*- coding: utf-8 -*-
"""步骤S4 第一部分，分段判据与两路噪声在线反演。

平移段中 Δθ 取零，Δu 的理论值为零，实测位移的全部内容就是相邻两帧斑心定位误差之差，
故以该段样本位移模平方的均值之半作为斑心定位噪声方差。
本模块实现式(7)斑心定位噪声反演、式(8)姿态观测量噪声反演、判据C2分段与判据C3滑动窗口。
对应权利要求3，图4、图13。
引入版本 v0.5，对应研发电子日志 2026年8月31日，任务 T-05。
"""
import numpy as np
from collections import deque
import config as cfg
from utils import logger


class NoiseInversion:
    """噪声在线反演器。"""

    def __init__(self):
        self.sigma_u = 1.0 / np.sqrt(np.pi *
                                     (cfg.LENS_SEMI_MAJOR_MM / cfg.PUPIL_DISTANCE_MM) *
                                     (cfg.LENS_SEMI_MINOR_MM / cfg.PUPIL_DISTANCE_MM) *
                                     cfg.DPD_PIXEL ** 2)
        self.sigma_theta = self.sigma_u
        self.window = deque()
        self.total_samples = 0

    def segment(self, samples):
        """判据C2 按信噪比判据把帧对划分为转动段、平移段与弃用样本。

        定位噪声由上一次反演结果给出，首次反演时以镜片域像素数平方根的倒数作为初值，
        经2次至3次迭代即收敛。
        """
        out = []
        for s in samples:
            du = np.linalg.norm(s['du'])
            dth = np.linalg.norm(s['dtheta'])
            if du > cfg.SEGMENT_MULTIPLE * self.sigma_u and dth > cfg.SIGMA_THETA_TRUE:
                label = 'rotation'
            elif du < cfg.SEGMENT_MULTIPLE * self.sigma_u and dth <= cfg.SIGMA_THETA_TRUE:
                label = 'translation'
            else:
                label = 'discard'
            t = dict(s)
            t['seg_label'] = label
            out.append(t)
        n_rot = sum(1 for s in out if s['seg_label'] == 'rotation')
        n_tra = sum(1 for s in out if s['seg_label'] == 'translation')
        logger.info('分段判据 转动段%d 平移段%d 弃用%d 当前定位噪声%.5f',
                    n_rot, n_tra, len(out) - n_rot - n_tra, self.sigma_u)
        return out

    def invert(self, segmented):
        """式(7)与式(8) 由平移段位移为零这一物理约束反演两路噪声。"""
        trans = [s for s in segmented if s['seg_label'] == 'translation']
        if not trans:
            logger.info('平移段样本不足，沿用上一次反演结果')
            return self.sigma_u, self.sigma_theta
        self.total_samples += len(segmented)
        # 判据C3 窗口长度取本次通行累积样本数的三分之一
        win_len = max(4, int(self.total_samples * cfg.WINDOW_RATIO))
        self.window.extend(trans)
        while len(self.window) > win_len:
            self.window.popleft()
        batch = list(self.window)
        n = len(batch)
        # 式(7) σu²=(1/(2N))·Σ‖Δuk‖²，系数1/2来自差值方差为2倍单帧方差
        var_u = sum(np.dot(s['du'], s['du']) for s in batch) / (2.0 * n)
        # 式(8) σθ²=(1/(2N))·Σ‖Δθk‖²
        var_t = sum(np.dot(s['dtheta'], s['dtheta']) for s in batch) / (2.0 * n)
        self.sigma_u = float(np.sqrt(max(var_u, 1e-12)))
        self.sigma_theta = float(np.sqrt(max(var_t, 1e-12)))
        logger.info('噪声在线反演 平移段窗口%d 定位噪声%.5f 姿态噪声%.5f 窗口长度按累积样本数三分之一',
                    n, self.sigma_u, self.sigma_theta)
        return self.sigma_u, self.sigma_theta

    def iterate(self, samples, rounds=3):
        """分段与反演交替迭代，直至分段稳定。"""
        prev = None
        for i in range(rounds):
            seg = self.segment(samples)
            su, st = self.invert(seg)
            label = tuple(s['seg_label'] for s in seg)
            logger.info('分段反演迭代 第%d轮 定位噪声%.5f', i + 1, su)
            if label == prev:
                break
            prev = label
        return seg, self.sigma_u, self.sigma_theta


def offline_reference(sigma_true):
    """离线重复测量给出的定位噪声真值，用于评估反演值的相对偏差。"""
    return float(sigma_true)


def relative_deviation(online, offline):
    return abs(online - offline) / max(offline, 1e-12)


if __name__ == '__main__':
    from data_generator import PassageDataGenerator
    g = PassageDataGenerator()
    s = g.generate_all()
    ni = NoiseInversion()
    seg, su, st = ni.iterate(s[:4000])
    logger.info('自测 在线反演定位噪声%.5f 离线真值%.5f 相对偏差%.2f%%',
                su, cfg.SUBJECT_SIGMA_U[0], 100 * relative_deviation(su, cfg.SUBJECT_SIGMA_U[0]))
