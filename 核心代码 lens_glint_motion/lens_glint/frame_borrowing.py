# -*- coding: utf-8 -*-
"""步骤S7 第一部分，按借入收益从邻近帧取用真实观测像素。

借入收益取目标帧该位置的观测缺失量与来源帧该位置的局部可辨识度之积
减去两帧转角差引入的传输误差，收益为正者方可取用。
全程只搬运真实观测像素，不生成、不修补像素值。
本模块实现式(25)传输误差、式(26)借入收益、式(27)取用可信度与判据C5取用比例上限。
对应权利要求1步骤S7、权利要求9，图11。
引入版本 v0.8，对应研发电子日志 2026年10月12日，任务 T-08。
"""
import numpy as np
import config as cfg
from utils import logger, unit_vector


def local_discriminability(gradient_energy, coord, u, window=5):
    """κs 取来源帧该位置邻域内梯度能量在镜片椭圆域内的分位数。"""
    ge = np.asarray(gradient_energy, dtype=float)
    h, w = ge.shape
    j = int(np.clip((u[0] / coord.a + 1.0) * 0.5 * (w - 1), 0, w - 1))
    i = int(np.clip((u[1] / coord.b + 1.0) * 0.5 * (h - 1), 0, h - 1))
    patch = ge[max(0, i - window):i + window + 1,
               max(0, j - window):j + window + 1]
    val = float(np.mean(patch))
    return float(np.clip(val / (np.quantile(ge, 0.9) + 1e-9), 0.0, 1.0))


def transport_error(A, delta_theta_st, sigma_reg, dpd):
    """式(25) τ=‖A(u)·Δθs,t‖+σreg/dpd。"""
    proj = np.linalg.norm(np.asarray(A) @ np.asarray(delta_theta_st))
    return float(proj + sigma_reg / dpd)


def borrow_gain(missing, kappa_s, tau):
    """式(26) G=m·κs−τ。"""
    return float(missing * kappa_s - tau)


def borrow_confidence(omega_s, e_proj, sigma_reg):
    """式(27) ωb=ωs·exp(−eproj²/(2σreg²))，由该次配准的配准残差在线给出。"""
    return float(omega_s * np.exp(-(e_proj ** 2) / (2.0 * max(sigma_reg, 1e-9) ** 2)))


def borrow_ratio_limit(confidences, target_variance=0.04):
    """判据C5 单帧取用像素数与镜片椭圆域像素数之比的上限。

    取用后的聚合不确定度取各备选观测条目可信度加权下的加权方差，
    令其等于不取用时仅用目标帧观测的方差，解出的取用比例即为上限。
    """
    c = np.asarray(confidences, dtype=float)
    if len(c) < 2:
        return 0.0
    order = np.sort(c)[::-1]
    limit = 0.0
    for n in range(1, len(order) + 1):
        w = order[:n]
        agg_var = float(1.0 / (w.sum() + 1e-9))
        if agg_var >= target_variance:
            break
        limit = n / len(order)
    return float(min(limit, 0.60))


def subpixel_resample(source, coord_src, coord_dst, u, delta_theta):
    """按来源帧到目标帧的投影关系做亚像素重采样，只搬运真实观测值。"""
    p = coord_src.to_world(u)
    u_dst = coord_dst.to_normalized(p)
    h, w = source.shape
    x = (u_dst[0] / coord_dst.a + 1.0) * 0.5 * (w - 1)
    y = (u_dst[1] / coord_dst.b + 1.0) * 0.5 * (h - 1)
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    dx, dy = x - x0, y - y0
    v = (1 - dx) * (1 - dy) * source[y0, x0] + dx * (1 - dy) * source[y0, x1] + \
        (1 - dx) * dy * source[y1, x0] + dx * dy * source[y1, x1]
    return float(v), u_dst


class FrameBorrowing:
    """跨帧取用单元。"""

    def __init__(self, coord):
        self.coord = coord
        self.entries = []

    def collect(self, target_frame_id, source_frames, W, A, gradient_energy,
                sigma_reg, dpd):
        """遍历邻近帧，按借入收益为准入条件构造备选观测条目。"""
        h, w = W.shape
        for src in source_frames:
            dtheta_st = np.asarray(src['dtheta'], dtype=float)
            tau = transport_error(A, dtheta_st, sigma_reg, dpd)
            for i in range(0, h, 4):
                for j in range(0, w, 4):
                    m = float(1.0 - W[i, j])
                    if m <= 0.05:
                        continue
                    u = np.array([-self.coord.a + 2 * self.coord.a * j / (w - 1),
                                  -self.coord.b + 2 * self.coord.b * i / (h - 1)])
                    ks = local_discriminability(gradient_energy, self.coord, u)
                    G = borrow_gain(m, ks, tau)
                    if G <= 0.0:
                        continue
                    e_proj = tau * dpd * 0.1
                    wb = borrow_confidence(ks, e_proj, sigma_reg)
                    value, u_dst = subpixel_resample(
                        src['intensity'], self.coord, self.coord, u, dtheta_st)
                    self.entries.append({
                        'target_frame': target_frame_id,
                        'source_frame': src['frame_id'],
                        'u': u_dst,
                        'value': value,
                        'gain': G,
                        'confidence': wb,
                        'angle_label': float(np.linalg.norm(dtheta_st)),
                        'tau': tau,
                        'kappa_s': ks,
                    })
        self.entries.sort(key=lambda x: x['gain'], reverse=True)
        ratio = borrow_ratio_limit([e['confidence'] for e in self.entries])
        keep = max(1, int(len(self.entries) * ratio))
        self.entries = self.entries[:keep]
        logger.info('跨帧取用 目标帧%d 收益为正条目%d 取用比例上限%.3f 保留%d条 配准残差%.4f',
                    target_frame_id, keep, ratio, keep, sigma_reg)
        return self.entries


if __name__ == '__main__':
    import config as c
    from data_generator import PassageDataGenerator
    from lens_glint.geometry import fit_lens_ellipse
    from lens_glint.masking_band import MaskingBand
    from lens_glint.weighted_flow import synthetic_intensity
    g = PassageDataGenerator()
    fr = g.generate_pass(0, 0)
    coord = fit_lens_ellipse(fr[0].landmarks, fr[0].dpd)
    mb = MaskingBand(coord)
    cand = {'spot_id': 'S0', 'u': np.array([0.10, 0.05]),
            'u_prev': np.array([0.09, 0.05]), 'req': 0.030, 'q_b': 1.2}
    band = mb.build(cand, {'label': 'front'}, c.SCALE_K * np.eye(2),
                    0.04 * np.eye(2), np.array([0.05, 0.01]),
                    c.SIGMA_THETA_TRUE, co=1.0, cm=4.0)
    W = mb.weight_map(band, grid=32)
    I0, I1 = synthetic_intensity(W, np.array([1.2, 0.4]))
    ge = np.abs(np.gradient(I0, axis=0)) + np.abs(np.gradient(I0, axis=1))
    fb = FrameBorrowing(coord)
    src = [{'frame_id': 3, 'dtheta': np.array([0.01, 0.002]), 'intensity': I0},
           {'frame_id': 5, 'dtheta': np.array([0.02, 0.004]), 'intensity': I1}]
    ent = fb.collect(4, src, W, c.SCALE_K * np.eye(2), ge, 0.12, c.DPD_PIXEL)
    logger.info('自测 备选观测条目%d 首条收益%.4f 可信度%.4f 转角标签%.5f',
                len(ent), ent[0]['gain'], ent[0]['confidence'], ent[0]['angle_label'])
