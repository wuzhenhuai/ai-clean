# -*- coding: utf-8 -*-
"""步骤S8，边界穿越处理与位移响应模的独立观测。

按位移响应预测斑心轨迹，求其与椭圆边界的交点，得到预期终止帧；
把斑的实际消失帧与预期终止帧之差作为对位移响应模的一次独立观测，实现式(28)。
对应权利要求8，图15。
引入版本 v0.9，对应研发电子日志 2026年10月26日，任务 T-09。
"""
import numpy as np
import config as cfg
from utils import logger, unit_vector


class BoundaryCrossing:
    """边界穿越处理单元。"""

    def __init__(self, coord):
        self.coord = coord

    def expected_end_frame(self, u0, direction, A, dtheta, max_frames=200):
        """按位移响应预测斑心轨迹与镜片椭圆域边界的交点。"""
        d = unit_vector(direction)
        step = np.asarray(A) @ np.asarray(dtheta)
        for k in range(1, max_frames + 1):
            u = u0 + k * step
            if not self.coord.inside(u):
                logger.info('预期终止帧 第%d帧 起点(%.3f, %.3f)', k, u0[0], u0[1])
                return k
        return max_frames

    def response_modulus(self, u0, direction, accumulated_theta):
        """式(28) ‖A(u)·ê‖=L(ê)/ΔΘ，由弦长与累计转角反解位移响应在该方向上的模。"""
        L = self.coord.chord_length(u0, direction)
        return float(L / max(accumulated_theta, 1e-9)), L

    def cross_check(self, modulus_event, modulus_regression, Sigma_A, multiple=2.0):
        """与回归结果互校，两者之差超过由协方差给出的区间时下调本次求取的可信度。"""
        delta = abs(modulus_event - modulus_regression)
        tol = multiple * float(np.sqrt(np.trace(Sigma_A)))
        ok = delta <= tol
        logger.info('边界穿越互校 事件反解%.4f 回归结果%.4f 差值%.4f 容差%.4f %s',
                    modulus_event, modulus_regression, delta, tol,
                    '一致' if ok else '下调可信度')
        return ok, 1.0 if ok else 0.6


if __name__ == '__main__':
    import config as c
    from data_generator import PassageDataGenerator
    from lens_glint.geometry import fit_lens_ellipse
    g = PassageDataGenerator()
    fr = g.generate_pass(0, 0)
    coord = fit_lens_ellipse(fr[0].landmarks, fr[0].dpd)
    bc = BoundaryCrossing(coord)
    u0 = np.array([0.10, 0.05])
    direction = np.array([1.0, 0.3])
    A = c.SCALE_K * np.eye(2)
    dtheta = np.array([0.02, 0.005])
    k = bc.expected_end_frame(u0, direction, A, dtheta)
    mod, L = bc.response_modulus(u0, direction, k * np.linalg.norm(dtheta))
    logger.info('自测 弦长%.4f 事件反解位移响应模%.4f 回归谱范数%.4f',
                L, mod, np.linalg.norm(A))
    bc.cross_check(mod, np.linalg.norm(A) * 0.5, 0.04 * np.eye(2))
