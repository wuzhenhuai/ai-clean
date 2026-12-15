# -*- coding: utf-8 -*-
"""步骤S6 第一部分，梭形前馈遮蔽带生成。

以当前帧斑心、上一帧斑心与下一帧预测斑心连成的折线为骨架，截面各向异性，
边界以由不确定度给出的过渡函数平滑。在帧间位移场求解之前作为数据项权重施加。
对应权利要求7，图9、图15。
引入版本 v0.7，对应研发电子日志 2026年9月28日，任务 T-07。
"""
import numpy as np
import config as cfg
from utils import logger, norm_pdf, norm_cdf


def prediction_uncertainty(dtheta, Sigma_A, A, sigma_theta):
    """σpred²=Δθᵀ·ΣA·Δθ+tr(A·Σθ·Aᵀ)。"""
    th = np.asarray(dtheta, dtype=float)
    S_theta = (sigma_theta ** 2) * np.eye(2)
    term1 = float(th @ np.asarray(Sigma_A) @ th)
    term2 = float(np.trace(np.asarray(A) @ S_theta @ np.asarray(A).T))
    return float(np.sqrt(max(term1 + term2, 1e-12)))


def stretch_amount(q_prev, q_cur, dtheta, slope=None):
    """拉伸量取相邻帧斑二阶矩长短轴比的变化率对转角增量的回归斜率与本次转角增量之积。"""
    if slope is None:
        slope = 8.0
    return abs(slope * (q_cur - q_prev) * np.linalg.norm(dtheta))


def solve_normalized_halfwidth(co, cm):
    """解 Co·z=Cm·φ(z)，左端单调增、右端单调减，z 为正时有唯一解。"""
    lo, hi = 1e-6, 8.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if co * mid < cm * norm_pdf(mid):
            lo = mid
        else:
            hi = mid
    z = 0.5 * (lo + hi)
    logger.info('最小期望损失方程 过掩代价%.4f 漏掩代价%.4f 归一化半宽%.4f', co, cm, z)
    return z


def transition_weight(d, w, sigma_pred):
    """ω(d)=1−Φ((d−w)/σpred)。"""
    return float(1.0 - norm_cdf((d - w) / max(sigma_pred, 1e-9)))


def pixel_trust(residual, sigma_I):
    """ωpix(p)=exp(−rI(p)²/(2σI²))。"""
    return float(np.exp(-residual ** 2 / (2.0 * max(sigma_I, 1e-9) ** 2)))


class MaskingBand:
    """遮蔽带生成单元。"""

    def __init__(self, coord):
        self.coord = coord

    def build(self, candidate, result, A, Sigma_A, dtheta, sigma_theta,
              co=1.0, cm=None, q_prev=None, sigma_I=0.05):
        """生成单个反光斑的梭形前馈遮蔽带参数与权重函数。"""
        if cm is None:
            cm = 4.0 * co
        sigma_pred = prediction_uncertainty(dtheta, Sigma_A, A, sigma_theta)
        p = A @ np.asarray(dtheta, dtype=float)
        skeleton = np.linalg.norm(p) + 2.0 * sigma_pred
        if q_prev is None:
            q_prev = candidate['q_b']
        zeta = stretch_amount(q_prev, candidate['q_b'], dtheta)
        r_long = candidate['req'] * (1.0 + zeta)
        z = solve_normalized_halfwidth(co, cm)
        margin = z * sigma_pred
        w_along = r_long + margin
        w_cross = candidate['req'] + margin
        u_cur = candidate['u']
        u_prev = candidate['u_prev']
        u_next = u_cur + p
        logger.info('遮蔽带 斑%s 骨架长度%.4f 长半轴%.4f 沿向半宽%.4f 垂向半宽%.4f 预测不确定度%.4f',
                    candidate['spot_id'], skeleton, r_long, w_along, w_cross, sigma_pred)
        return {
            'spot_id': candidate['spot_id'],
            'skeleton': (u_prev, u_cur, u_next),
            'length': skeleton,
            'direction': p / max(np.linalg.norm(p), 1e-12),
            'sigma_pred': sigma_pred,
            'r_long': r_long,
            'w_along': w_along,
            'w_cross': w_cross,
            'z': z,
            'zeta': zeta,
            'sigma_I': sigma_I,
        }

    def weight_map(self, band, grid=48):
        """给出遮蔽带权重图，供帧间位移场求解之前施加。"""
        a, b = self.coord.a, self.coord.b
        xs = np.linspace(-a, a, grid)
        ys = np.linspace(-b, b, grid)
        W = np.zeros((grid, grid))
        p0, p1, p2 = band['skeleton']
        d = band['direction']
        n = np.array([-d[1], d[0]])
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                u = np.array([x, y])
                # 到折线骨架的最短距离，并按各向异性截面折算
                dist = min(np.linalg.norm(u - q) for q in (p0, p1, p2))
                along = abs(np.dot(u - p1, d)) / max(band['w_along'], 1e-9)
                cross = abs(np.dot(u - p1, n)) / max(band['w_cross'], 1e-9)
                d_eff = np.sqrt(along ** 2 + cross ** 2) * min(band['w_along'], band['w_cross'])
                w = min(band['w_along'], band['w_cross'])
                wband = transition_weight(d_eff, w, band['sigma_pred'])
                wpix = pixel_trust(0.02 * dist / max(band['sigma_pred'], 1e-9),
                                   band['sigma_I'])
                W[i, j] = wband * wpix
        return W


if __name__ == '__main__':
    import config as c
    from data_generator import PassageDataGenerator
    from lens_glint.geometry import fit_lens_ellipse
    g = PassageDataGenerator()
    fr = g.generate_pass(0, 0)
    coord = fit_lens_ellipse(fr[0].landmarks, fr[0].dpd)
    mb = MaskingBand(coord)
    A = c.SCALE_K * np.eye(2)
    S = 0.04 * np.eye(2)
    theta = np.array([0.05, 0.01])
    cand = {'spot_id': 'S0', 'u': np.array([0.10, 0.05]),
            'u_prev': np.array([0.09, 0.05]), 'req': 0.030, 'q_b': 1.2}
    res = {'label': 'front'}
    band = mb.build(cand, res, A, S, theta, c.SIGMA_THETA_TRUE, co=1.0, cm=4.0)
    W = mb.weight_map(band, grid=32)
    logger.info('自测 权重图 均值%.4f 最大值%.4f 非零比例%.3f',
                W.mean(), W.max(), (W > 0.01).mean())
    for ratio in (4.0, 10.0):
        z = solve_normalized_halfwidth(1.0, ratio)
        logger.info('自测 漏掩与过掩代价之比%.1f 归一化半宽%.4f', ratio, z)
