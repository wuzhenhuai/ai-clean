# -*- coding: utf-8 -*-
"""步骤S9，激励方向与旁路切换。

预测位移低于可分辨下限时取回归信息矩阵最小特征值对应的特征向量作为激励方向；
连续失效帧数超过由失效概率与显著性水平给出的临界长度时切换为旁路。
本模块实现式(29)激励方向与式(30)临界长度。
对应权利要求10，图10、图16。
引入版本 v0.9，对应研发电子日志 2026年10月26日，任务 T-09。
"""
import numpy as np
import config as cfg
from utils import logger, safe_inv


def excitation_direction(M):
    """式(29) e*=argmin‖e‖=1(eᵀ·M⁻¹·e)，取信息矩阵最小特征值对应的特征向量。"""
    w, v = np.linalg.eigh(np.asarray(M, dtype=float))
    e = v[:, 0]
    if e[0] < 0:
        e = -e
    return e


def critical_length(p0, alpha_B=None):
    """式(30) Rc=ln(αB)/ln(p0)，几何分布下的上侧分位数。"""
    if alpha_B is None:
        alpha_B = cfg.BYPASS_ALPHA_B
    p0 = float(np.clip(p0, 1e-6, 0.999))
    return float(np.log(alpha_B) / np.log(p0))


class ExcitationBypass:
    """提示与旁路单元。"""

    def __init__(self):
        self.fail_streak = 0
        self.bypass = False
        self.p0 = 0.05

    def check_excitation(self, predicted_displacement, delta_min, M):
        """预测位移低于可分辨下限时给出激励方向。"""
        if predicted_displacement >= delta_min:
            return None
        e = excitation_direction(M)
        logger.info('激励方向(%.4f, %.4f) 预测位移%.5f 可分辨下限%.5f',
                    e[0], e[1], predicted_displacement, delta_min)
        return e

    def observe(self, failed, total_frames):
        """由本次通行中已观测帧的失效比例在线统计单帧失效概率。"""
        self.p0 = max(0.01, (self.p0 * total_frames + int(failed)) / (total_frames + 1))
        self.fail_streak = self.fail_streak + 1 if failed else 0
        Rc = critical_length(self.p0)
        if self.fail_streak > Rc and not self.bypass:
            self.bypass = True
            logger.info('切换旁路 连续失效%d帧 临界长度%.2f 失效概率%.3f',
                        self.fail_streak, Rc, self.p0)
        elif self.fail_streak == 0 and self.bypass:
            self.bypass = False
            logger.info('条件恢复，退出旁路，重新执行现场求取')
        return self.bypass


if __name__ == '__main__':
    M = np.array([[2.0, 0.3], [0.3, 0.8]])
    e = excitation_direction(M)
    logger.info('自测 信息矩阵最小特征向量(%.4f, %.4f) 临界长度%.2f',
                e[0], e[1], critical_length(0.12))
    eb = ExcitationBypass()
    for i in range(12):
        eb.observe(True, i)
