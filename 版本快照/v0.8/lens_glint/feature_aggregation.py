# -*- coding: utf-8 -*-
"""步骤S7 第二部分，按转角分组的可信度加权聚合与比对特征生成。

条目按来源帧与目标帧之间的转角增量模分组，组内以取用可信度加权提取局部特征，
组间以组内可信度之和为权重融合。特征提取的输入附加以遮蔽带作为额外通道。
对应权利要求1步骤S7、权利要求9，图11、表4、表6。
引入版本 v0.8，对应研发电子日志 2026年10月12日，任务 T-08。
"""
import numpy as np
import config as cfg
from utils import logger, weighted_mean


def group_by_angle(entries, bins=4):
    """按转角增量模划分分组。"""
    if not entries:
        return {}
    vals = np.array([e['angle_label'] for e in entries])
    edges = np.linspace(vals.min(), vals.max() + 1e-9, bins + 1)
    groups = {}
    for e in entries:
        k = int(np.clip(np.searchsorted(edges, e['angle_label'], side='right') - 1,
                        0, bins - 1))
        groups.setdefault(k, []).append(e)
    return groups


def local_feature(entry, W):
    """组内以取用可信度加权提取局部特征，被遮蔽位置的响应被抑制。"""
    h, w = W.shape
    j = int(np.clip((entry['u'][0] / (2.0 * 0.397) + 0.5) * (w - 1), 0, w - 1))
    i = int(np.clip((entry['u'][1] / (2.0 * 0.286) + 0.5) * (h - 1), 0, h - 1))
    mask_channel = float(W[i, j])
    return np.array([entry['value'] * entry['confidence'],
                     entry['kappa_s'] * entry['confidence'],
                     (1.0 - mask_channel) * entry['confidence']])


class FeatureAggregation:
    """比对特征聚合单元。"""

    def __init__(self, dim=3):
        self.dim = dim

    def aggregate(self, entries, W):
        """组内加权、组间按组内可信度之和融合，输出比对特征。"""
        groups = group_by_angle(entries)
        if not groups:
            return np.zeros(self.dim)
        feat = np.zeros(self.dim)
        weights = []
        gfeats = []
        for k, items in sorted(groups.items()):
            w = np.array([e['confidence'] for e in items])
            g = np.zeros(self.dim)
            for e in items:
                g += local_feature(e, W)
            g /= max(w.sum(), 1e-9)
            gfeats.append(g)
            weights.append(w.sum())
            logger.info('转角分组%d 条目%d 组内可信度之和%.4f', k, len(items), w.sum())
        for i in range(self.dim):
            feat[i] = weighted_mean([g[i] for g in gfeats], weights)
        logger.info('聚合完成 分组数%d 比对特征(%.4f, %.4f, %.4f)',
                    len(groups), feat[0], feat[1], feat[2])
        return feat


def cosine_similarity(feature, registered):
    """比对特征与注册特征的相似度。"""
    a = np.asarray(feature, dtype=float)
    b = np.asarray(registered, dtype=float)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    if d < 1e-12:
        return 0.0
    return float(np.dot(a, b) / d)


if __name__ == '__main__':
    import config as c
    from data_generator import PassageDataGenerator
    from lens_glint.geometry import fit_lens_ellipse
    from lens_glint.masking_band import MaskingBand
    from lens_glint.weighted_flow import synthetic_intensity
    from lens_glint.frame_borrowing import FrameBorrowing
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
    fa = FeatureAggregation()
    f = fa.aggregate(ent, W)
    logger.info('自测 相似度%.4f', cosine_similarity(f, f * 0.98 + 0.01))
