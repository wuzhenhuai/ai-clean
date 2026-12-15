# -*- coding: utf-8 -*-
"""步骤S6 第二部分，加权帧间位移场求解。

E=Σp ωall(p)·χ(It(p)−It-1(p+mp))，遮蔽带在求解之前作用于数据项。
反光斑的伪运动基本不进入位移场，与先求解再按不确定度划分有效无效区域的做法在时序上相反。
本模块实现式(24)加权数据项，χ 由 robust_kernel 给出，ωall 由遮蔽带权重图与式(23)像素级信任权重共同构成。
对应权利要求1步骤S6、权利要求7，图9、表4。
引入版本 v0.7，v1.2 补齐式(24)的显式函数并统一标注式号。
对应研发电子日志 2026年9月28日任务 T-07、2026年12月15日任务 T-13。
"""
import numpy as np
import config as cfg
from utils import logger, safe_inv


def robust_kernel(x, c=1.0):
    """χ 取在0附近线性增长、远离0时次线性增长的稳健核函数。"""
    ax = np.abs(np.asarray(x, dtype=float))
    return np.where(ax <= c, ax, c * (1.0 + np.log(np.maximum(ax, 1e-9) / c)))


def weighted_data_term(W, prev_intensity, cur_intensity, motion=None):
    """式(24) E=Σpωall(p)·χ(It(p)−It-1(p+mp))。

    ωall 由遮蔽带权重图与像素级信任权重共同给出，像素级信任权重按式(23)
    由未被遮蔽像素的光度残差样本在线估计，χ 取 robust_kernel。
    motion 为空时取零位移，用于比较启用遮蔽与不启用遮蔽两种配置下的 E。
    """
    I0 = np.asarray(prev_intensity, dtype=float)
    I1 = np.asarray(cur_intensity, dtype=float)
    m = np.zeros(2) if motion is None else np.asarray(motion, dtype=float)
    shift = (int(round(float(m[1]))), int(round(float(m[0]))))
    I1p = np.roll(I1, shift, axis=(0, 1))
    rI = I1p - I0
    data_w = np.clip(1.0 - np.asarray(W, dtype=float), 0.0, 1.0)
    sample = rI[data_w > 0.5]
    sigma_I = float(np.std(sample)) if sample.size > 4 else 0.05
    w_pix = np.exp(-(rI ** 2) / (2.0 * max(sigma_I, 1e-9) ** 2))
    w_all = data_w * w_pix
    return float(np.sum(w_all * robust_kernel(rI)))


class WeightedFlowSolver:
    """以遮蔽带权重图为数据项权重求解帧间位移场。"""

    def __init__(self, coord):
        self.coord = coord

    def solve(self, W, prev_intensity, cur_intensity, unweighted=False, reference=None):
        """加权最小二乘求取全局帧间运动向量。

        以加权光流方程 Σω·(∇I·m + ΔI)² 的最小二乘解近似目标函数的最优解。
        unweighted 为真时退化为不带遮蔽的对照配置。
        """
        gx = np.gradient(prev_intensity, axis=1)
        gy = np.gradient(prev_intensity, axis=0)
        dI = cur_intensity - prev_intensity
        # 遮蔽带内权重高，数据项取其补，使反光斑伪运动不进入方程
        data_w = np.ones_like(W, dtype=float) if unweighted else \
            np.clip(1.0 - np.asarray(W, dtype=float), 0.0, 1.0)
        A11 = float(np.sum(data_w * gx * gx))
        A12 = float(np.sum(data_w * gx * gy))
        A22 = float(np.sum(data_w * gy * gy))
        b1 = -float(np.sum(data_w * gx * dI))
        b2 = -float(np.sum(data_w * gy * dI))
        H = np.array([[A11, A12], [A12, A22]])
        m = safe_inv(H) @ np.array([b1, b2])
        residual = float(np.mean(robust_kernel(dI + gx * m[0] + gy * m[1])))
        ref = np.zeros(2) if reference is None else np.asarray(reference, dtype=float)
        drift_px = float(np.linalg.norm(m - ref))
        E = weighted_data_term(np.zeros_like(W) if unweighted else W,
                               prev_intensity, cur_intensity, m)
        logger.info('加权位移场求解 运动向量(%.5f, %.5f) 加权残差%.5f 基准点漂移%.3f像素 式(24)数据项%.4f 遮蔽%s',
                    m[0], m[1], residual, drift_px, E, '关闭' if unweighted else '启用')
        return {'motion': m, 'residual': residual, 'drift_px': drift_px, 'E': E}


def synthetic_intensity(W, motion, noise=0.01, seed=7):
    """构造供位移场求解复现使用的相邻帧亮度面，固定随机种子。"""
    rng = np.random.default_rng(seed)
    h, w = W.shape
    y, x = np.mgrid[0:h, 0:w]
    base = 0.5 + 0.25 * np.sin(x / 6.0) + 0.20 * np.cos(y / 7.0)
    prev = base
    cur = 0.5 + 0.25 * np.sin((x - motion[0]) / 6.0) + \
        0.20 * np.cos((y - motion[1]) / 7.0)
    return prev + rng.normal(0, noise, prev.shape), cur + rng.normal(0, noise, cur.shape)


if __name__ == '__main__':
    from data_generator import PassageDataGenerator
    from lens_glint.geometry import fit_lens_ellipse
    from lens_glint.masking_band import MaskingBand
    import config as c
    g = PassageDataGenerator()
    fr = g.generate_pass(0, 0)
    coord = fit_lens_ellipse(fr[0].landmarks, fr[0].dpd)
    mb = MaskingBand(coord)
    cand = {'spot_id': 'S0', 'u': np.array([0.10, 0.05]),
            'u_prev': np.array([0.09, 0.05]), 'req': 0.030, 'q_b': 1.2}
    band = mb.build(cand, {'label': 'front'}, c.SCALE_K * np.eye(2),
                    0.04 * np.eye(2), np.array([0.05, 0.01]),
                    c.SIGMA_THETA_TRUE, co=1.0, cm=4.0)
    W = mb.weight_map(band, grid=48)
    I0, I1 = synthetic_intensity(W, np.array([1.2, 0.4]))
    solver = WeightedFlowSolver(coord)
    a = solver.solve(W, I0, I1, reference=np.array([1.2, 0.4]))
    b = solver.solve(W, I0, I1, unweighted=True, reference=np.array([1.2, 0.4]))
    logger.info('自测 启用遮蔽漂移%.3f像素 关闭遮蔽漂移%.3f像素',
                a['drift_px'], b['drift_px'])
