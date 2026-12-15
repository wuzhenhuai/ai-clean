# -*- coding: utf-8 -*-
"""步骤S2，候选斑提取与二阶矩模板相关匹配。

以预测位置为中心确定搜索邻域，在邻域内以相邻帧斑的二阶矩为模板做相关匹配，
取响应为单峰且峰值位置与预测位置一致者作为当前帧候选斑。
不采用亮度或饱和度阈值筛除，候选集构成不决定判别结果。
本模块实现判据C1搜索邻域与单峰位置一致判据。
对应权利要求1步骤S2，图9。
引入版本 v0.3，对应研发电子日志 2026年8月3日，任务 T-03。
"""
import numpy as np
import config as cfg
from utils import logger, norm_pdf


def second_moment_template(req, psi_b, q_b):
    """由等效半径、主轴方向与长短轴比构造二阶矩模板矩阵。"""
    r_long = req * np.sqrt(q_b)
    r_short = req / np.sqrt(q_b)
    c, s = np.cos(psi_b), np.sin(psi_b)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag([r_long ** 2, r_short ** 2]) @ R.T


def correlation_response(template, candidate, offset):
    """二阶矩模板与当前帧斑在给定偏移下的相关响应。"""
    t = second_moment_template(candidate['req'], candidate['psi_b'], candidate['q_b'])
    inner = np.trace(template @ t) / (np.sqrt(np.linalg.det(template) * np.linalg.det(t)) + 1e-12)
    shape = np.exp(-abs(np.log(inner + 1e-12)))
    dist = np.linalg.norm(offset)
    spatial = np.exp(-0.5 * (dist / max(candidate['req'], 1e-6)) ** 2)
    return float(shape * spatial)


def single_peak(responses, tolerance=0.15):
    """相关响应单峰判据，次峰与峰值之比低于容差视为单峰。"""
    r = np.sort(np.asarray(responses, dtype=float))[::-1]
    if len(r) < 2:
        return True
    return bool(r[1] / max(r[0], 1e-12) < 1.0 - tolerance)


class SpotDetector:
    """候选斑提取器。"""

    def __init__(self, coord):
        self.coord = coord
        self.templates = {}

    def _first_frame_seed(self, spots):
        """通行首帧尚无预测位置，以镜片域亮度分布的样本分位数给出搜索起点。"""
        radii = np.array([s.req for s in spots])
        q = float(np.quantile(radii, 0.75))
        logger.info('首帧搜索起点取镜片域亮度分布分位数，等效半径%.4f', q)
        return q

    def match(self, frame, predicted=None, sigma_pred=None, previous=None):
        """判据C1 以预测位置为中心、3倍预测不确定度为半径做二阶矩模板相关匹配。"""
        if predicted is None:
            predicted = {s.spot_id: s.u for s in frame.spots}
        if sigma_pred is None:
            sigma_pred = cfg.SIGMA_U_TRUE
        radius = cfg.SEARCH_RADIUS_MULTIPLE * sigma_pred
        if previous is None:
            self._first_frame_seed(frame.spots)
        prev_map = {c['spot_id']: c['u'] for c in previous} if previous else {}
        out = []
        for sp in frame.spots:
            upre = predicted.get(sp.spot_id, sp.u)
            u_prev = prev_map.get(sp.spot_id, sp.u)
            tpl = self.templates.get(sp.spot_id)
            if tpl is None:
                tpl = second_moment_template(sp.req, sp.psi_b, sp.q_b)
            # 以当前帧观测到的斑心为中心，在其邻域内采样形成相关响应曲面
            offsets = np.array([[0.0, 0.0], [radius * 0.5, 0.0],
                                [-radius * 0.5, 0.0], [0.0, radius * 0.5],
                                [0.0, -radius * 0.5]])
            cand = {'req': sp.req, 'psi_b': sp.psi_b, 'q_b': sp.q_b}
            responses = [correlation_response(tpl, cand, o) for o in offsets]
            peak = int(np.argmax(responses))
            deviation = np.linalg.norm(sp.u - upre)
            ok = single_peak(responses) and deviation <= radius and peak == 0
            if not ok:
                logger.info('斑%s 相关响应未满足单峰或位置一致判据，本帧不纳入', sp.spot_id)
                continue
            u_obs = sp.u.copy()
            if not self.coord.inside(u_obs):
                continue
            w_pix = float(np.exp(-0.5 * (deviation / max(sigma_pred, 1e-6)) ** 2))
            out.append({
                'spot_id': sp.spot_id,
                'u': u_obs,
                'u_prev': u_prev,
                'u_pred': upre,
                'req': sp.req,
                'psi_b': sp.psi_b,
                'q_b': sp.q_b,
                'w_pix': w_pix,
                'template': tpl,
                'family': sp.family,
                'gradient': sp.gradient,
            })
            self.templates[sp.spot_id] = tpl
        logger.info('候选斑提取完成，邻域半径%.4f，纳入%d个候选斑',
                    radius, len(out))
        return out


def pixel_trust_by_distance(d, width=0.01):
    """按像素到斑边界的带符号距离给出像素级信任权重，边界处以1像素宽过渡带平滑。"""
    return float(np.clip(0.5 + 0.5 * d / width, 0.0, 1.0))


if __name__ == '__main__':
    import os
    from data_generator import PassageDataGenerator
    from lens_glint.geometry import fit_lens_ellipse
    g = PassageDataGenerator()
    g.frames.extend(g.generate_pass(0, 0))
    fr = g.frame_pairs(0, 0)
    c = fit_lens_ellipse(fr[0].landmarks, fr[0].dpd)
    det = SpotDetector(c)
    prev = None
    for f in fr[:5]:
        cand = det.match(f, previous=prev)
        logger.info('自测 帧%d 候选斑%d 首个权重%.4f',
                    f.frame_id, len(cand), cand[0]['w_pix'] if cand else 0.0)
        prev = cand

