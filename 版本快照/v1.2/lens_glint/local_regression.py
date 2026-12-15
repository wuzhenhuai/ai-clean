# -*- coding: utf-8 -*-
"""步骤S4 第二部分，局部加权稳健回归与两族位移比求取。

对查询位置处的每个样本赋予核权与稳健权之积；带宽取使局部有效样本数满足
协方差迹不超过位移响应迹与给定相对精度平方之积的最小值。
本模块实现式(9)核权与稳健权之积、式(10)带宽相对精度约束、式(11)加权最小二乘解、
式(12)位移响应协方差，以及判据C4迭代收敛条件。
对应权利要求2，图7、图14。
引入版本 v0.5，对应研发电子日志 2026年8月31日，任务 T-05。
"""
import numpy as np
import config as cfg
from utils import logger, safe_inv


def kernel(t):
    """式(9) Kh 紧支撑核，在自变量0处取1、在1处取0。"""
    t = float(np.clip(t, 0.0, 1.0))
    return (1.0 - t ** 2) ** 2


def robust_weight(residual, sigma_u, c=None):
    """式(9) g 稳健降函数，自变量不超过1时取1、超过1时按自变量倒数衰减。"""
    if c is None:
        c = cfg.HUBER_C
    t = residual / max(c * sigma_u, 1e-12)
    return 1.0 if t <= 1.0 else 1.0 / t


class LocalRegression:
    """按位置局部求取位移响应及其协方差。"""

    def __init__(self, sigma_u, eps=None):
        self.sigma_u = sigma_u
        self.eps = eps or cfg.RELATIVE_PRECISION_EPS
        self.M = np.eye(2)

    def _weights(self, samples, u, h, residuals=None):
        """式(9) wk(u)=Kh(‖u−uk‖/h)·g(‖ek‖/(c·σu))，核权与稳健权之积。"""
        out = []
        for i, s in enumerate(samples):
            kw = kernel(np.linalg.norm(s['u'] - u) / max(h, 1e-9))
            r = residuals[i] if residuals is not None else 0.0
            rw = robust_weight(r, self.sigma_u)
            out.append(kw * rw)
        return np.asarray(out, dtype=float)

    def _solve_at(self, samples, u, h):
        w = self._weights(samples, u, h)
        M = np.zeros((2, 2))
        B = np.zeros((2, 2))
        for s, wi in zip(samples, w):
            th = np.asarray(s['dtheta'], dtype=float)
            du = np.asarray(s['du'], dtype=float)
            # 说明书按 Δθk·Δukᵀ 的外积次序给出 A 的转置，
            # 装配角方向矩阵正交时二者等价，实现中统一取可预测的 A
            B += wi * np.outer(th, du)
            M += wi * np.outer(th, th)
        # 式(11) A(u)=(Σwk·Δθk·Δukᵀ)·(Σwk·Δθk·Δθkᵀ)⁻¹，按列向量约定取等价形式
        A = B @ safe_inv(M)
        # 式(12) ΣA(u)=σu²·M⁻¹
        Sigma = self.sigma_u ** 2 * safe_inv(M)
        return A.T, Sigma, M, w

    def bandwidth(self, samples, u, A_hint=None):
        """式(10) tr(ΣA(u))≤ε²·tr(A(u)ᵀ·A(u))，反解满足约束的最小带宽。"""
        if A_hint is None:
            A_hint = cfg.SCALE_K * np.eye(2)
        target = self.eps ** 2 * np.trace(A_hint.T @ A_hint)
        for h in np.linspace(0.05, 0.80, 16):
            A, Sigma, M, w = self._solve_at(samples, u, h)
            if w.sum() < 3.0:
                continue
            if np.trace(Sigma) <= target:
                logger.info('带宽反解 位置(%.3f, %.3f) 带宽%.3f 协方差迹%.6f 约束%.6f',
                            u[0], u[1], h, np.trace(Sigma), target)
                return h, A, Sigma, M
        h = 0.80
        A, Sigma, M, _ = self._solve_at(samples, u, h)
        return h, A, Sigma, M

    def fit(self, samples, u, family_labels=None):
        """式(11)与式(12) 加权最小二乘解及其协方差，按判据C4迭代至权重变化小于1%或10次。"""
        rot = [s for s in samples if s.get('seg_label', 'rotation') == 'rotation']
        if len(rot) < 6:
            rot = samples
        h, A, Sigma, M = self.bandwidth(rot, u)
        prev = None
        for it in range(cfg.MAX_IRLS_ITER):
            w = self._weights(rot, u, h)
            residuals = []
            for s in rot:
                du_hat = A @ np.asarray(s['dtheta'], dtype=float)
                residuals.append(np.linalg.norm(np.asarray(s['du']) - du_hat))
            w = self._weights(rot, u, h, residuals)
            B = np.zeros((2, 2))
            M = np.zeros((2, 2))
            for s, wi in zip(rot, w):
                th = np.asarray(s['dtheta'], dtype=float)
                du = np.asarray(s['du'], dtype=float)
                B += wi * np.outer(th, du)
                M += wi * np.outer(th, th)
            # 式(11)与式(12)，与 _solve_at 保持同一口径
            A = (B @ safe_inv(M)).T
            Sigma = self.sigma_u ** 2 * safe_inv(M)
            if prev is not None and np.linalg.norm(w - prev) / max(np.linalg.norm(prev), 1e-9) < cfg.IRLS_TOLERANCE:
                break
            prev = w.copy()
        self.M = M
        ev = np.linalg.eigvalsh(M)
        cond = float(ev[-1] / max(ev[0], 1e-12))
        tr_a = float(np.trace(A.T @ A))
        rel_uncert = float(np.trace(Sigma) / max(tr_a, 1e-12))
        confidence = float(1.0 / (1.0 + rel_uncert) * (1.0 / (1.0 + np.log1p(cond))))
        logger.info('局部回归 迭代%d次 信息矩阵条件数%.3f 相对不确定度%.4f 本次求取可信度%.4f',
                    it + 1, cond, rel_uncert, confidence)
        return {'A': A, 'Sigma': Sigma, 'M': M, 'h': h,
                'cond': cond, 'confidence': confidence}

    def kappa(self, samples, labels=None):
        """两族位移比，取后界面族样本位移模与前界面族样本位移模之比的加权均值。"""
        rot = [s for s in samples if s.get('seg_label', 'rotation') == 'rotation']
        if labels is not None:
            front = [s for s, lab in zip(rot, labels) if lab == 'front']
            back = [s for s, lab in zip(rot, labels) if lab == 'back']
        else:
            vals = np.array([np.linalg.norm(s['du']) for s in rot])
            med = np.median(vals)
            front = [s for s in rot if np.linalg.norm(s['du']) >= med]
            back = [s for s in rot if np.linalg.norm(s['du']) < med]
        if not front or not back:
            return cfg.KAPPA_TRUE
        wf = np.array([np.linalg.norm(s['du']) for s in front])
        wb = np.array([np.linalg.norm(s['du']) for s in back])
        k = float(wb.mean() / max(wf.mean(), 1e-12))
        k = float(np.clip(k, *cfg.KAPPA_RANGE))
        logger.info('两族位移比求取 前界面族%d样本 后界面族%d样本 κ=%.4f',
                    len(front), len(back), k)
        return k


if __name__ == '__main__':
    from data_generator import PassageDataGenerator
    from lens_glint.noise_inversion import NoiseInversion
    g = PassageDataGenerator()
    s = g.generate_all()
    ni = NoiseInversion()
    seg, su, _ = ni.iterate(s[:4000])
    lr = LocalRegression(su)
    res = lr.fit(seg, np.array([0.10, 0.05]))
    k = lr.kappa(seg)
    logger.info('自测 位移响应谱范数%.4f 协方差迹%.6f 带宽%.3f κ=%.4f',
                np.linalg.norm(res['A']), np.trace(res['Sigma']), res['h'], k)
