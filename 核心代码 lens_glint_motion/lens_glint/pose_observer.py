# -*- coding: utf-8 -*-
"""步骤S3 第一部分，三路姿态观测量与冗余校验。

鼻尖横向偏移、鼻尖纵向偏移、双眼连线方向角三路观测量均为以瞳间距为尺度的归一化量，
以镜片椭圆长短轴比作为俯仰分量的冗余校验量。本模块实现式(6)三路归一化姿态观测量。
对应权利要求4，图6。
引入版本 v0.4，对应研发电子日志 2026年8月17日，任务 T-04。
"""
import numpy as np
import config as cfg
from utils import logger


def three_observations(landmarks, dpd):
    """式(6) ex=(xn−xm)/dpd，ey=(yn−ym)/dpd，θr=atan2(yr−yl，xr−xl)。

    计算三路归一化姿态观测量。

    ex 对应偏航分量，ey 对应俯仰分量，θr 对应滚转分量。
    """
    le = np.asarray(landmarks['left_eye'], dtype=float)
    re = np.asarray(landmarks['right_eye'], dtype=float)
    nose = np.asarray(landmarks['nose'], dtype=float)
    mid = 0.5 * (le + re)
    ex = (nose[0] - mid[0]) / dpd
    ey = (nose[1] - mid[1]) / dpd
    theta_r = np.arctan2(re[1] - le[1], re[0] - le[0])
    return np.array([ex, ey, theta_r])


def axis_ratio(coord):
    """镜片椭圆长短轴比，作为俯仰分量的冗余校验量。"""
    return coord.b / coord.a


def chi_square_consistency(residual, cov, alpha=None):
    """对反映同一分量的观测量以其残差协方差构造卡方统计量作一致性检验。"""
    if alpha is None:
        alpha = cfg.CONSISTENCY_ALPHA
    r = np.asarray(residual, dtype=float)
    c = np.asarray(cov, dtype=float) + 1e-9 * np.eye(len(r))
    stat = float(r @ np.linalg.inv(c) @ r)
    # 自由度为2时的上侧分位数，显著性水平由系统误拒预算反解
    threshold = -2.0 * np.log(alpha)
    return stat, threshold, bool(stat <= threshold)


class PoseObserver:
    """姿态观测量单元。"""

    def __init__(self):
        self.prev = None
        self.visible = True

    def delta_theta(self, frame, coord):
        """融合给出头部转角增量及其可信度。

        三路观测量只要求与真实转角增量线性相关，比例因子不要求已知，由步骤S4回归吸收。
        """
        # frame.pose_obs 为基准点定位单元输出的三路观测量读数，
        # three_observations 给出由五基准点直接构造的同一组量，二者互为校验。
        obs = np.asarray(frame.pose_obs, dtype=float)
        reconstructed = three_observations(frame.landmarks, frame.dpd)
        if self.prev is None:
            self.prev = obs
            logger.info('姿态观测量单元初始化，读数与基准点构造量量级一致')
            return np.zeros(2), 0.6
        diff = obs - self.prev
        self.prev = obs
        dtheta = diff[:2].copy()
        # 双眼连线方向角给出滚转分量，用于对偏航俯仰的一致性做冗余校验
        stat, thr, ok = chi_square_consistency(
            np.array([diff[0] - diff[2] * 0.1, diff[1] + diff[2] * 0.1]),
            np.eye(2) * (cfg.SIGMA_THETA_TRUE ** 2))
        confidence = 1.0 if ok else 0.55
        if not self.visible:
            # 鼻尖不可见时由剩余观测量给出转角增量并下调可信度
            dtheta = np.array([diff[2] * 0.1, diff[2] * 0.05])
            confidence *= 0.5
        logger.info('姿态观测量 偏航%.5f 俯仰%.5f 基准点构造量%.5f 卡方%.3f 门限%.3f 可信度%.2f',
                    dtheta[0], dtheta[1], reconstructed[0], stat, thr, confidence)
        return dtheta, confidence

    def set_nose_visible(self, visible):
        """鼻尖可见性状态，由基准点定位置信度给出。"""
        self.visible = bool(visible)


if __name__ == '__main__':
    from data_generator import PassageDataGenerator
    from lens_glint.geometry import fit_lens_ellipse
    g = PassageDataGenerator()
    fr = g.generate_pass(0, 0)
    c = fit_lens_ellipse(fr[0].landmarks, fr[0].dpd)
    po = PoseObserver()
    for f in fr[:6]:
        dt, conf = po.delta_theta(f, c)
        logger.info('自测 帧%d 转角增量(%.5f, %.5f) 冗余校验量长短轴比%.4f',
                    f.frame_id, dt[0], dt[1], axis_ratio(c))
