# -*- coding: utf-8 -*-
"""步骤S5，三假设判别与两族互校。

前界面族假设按位移响应预测斑心位移，后界面族假设按位移响应与两族位移之比的乘积预测，
面部纹理假设预测斑心在规整坐标系中不动。
本模块依次实现式(13)三假设位置残差、式(14)统计量、式(15)代价驱动门限、
式(16)可分辨下限与式(17)两族互校位移模之比。
对应权利要求5与权利要求6，图8。
引入版本 v0.6，对应研发电子日志 2026年9月14日，任务 T-06。
"""
import numpy as np
import config as cfg
from utils import logger


class HypothesisTest:
    """归属判别单元。"""

    def __init__(self, sigma_u, kappa, prior=None):
        self.sigma_u = sigma_u
        self.kappa = kappa
        self.prior = prior or {'front': 0.33, 'back': 0.33, 'texture': 0.34}
        self.history = []

    def costs(self, registered_variance, gradient_norm):
        """两类误判代价均取可在线测量的量。

        Co 取该像素在注册特征各维上的响应方差，反映误遮蔽后损失的比对证据量；
        Cm 取该像素的光度梯度模，反映漏掩后进入位移场的残差增量。
        """
        co = max(float(registered_variance), 1e-6)
        cm = max(float(gradient_norm), 1e-6)
        return co, cm

    def threshold(self, co, cm, hypothesis='front'):
        """式(15) λ*i=ln(Co/Cm)−ln(πi/π3)。"""
        pi = self.prior[hypothesis]
        p3 = self.prior['texture']
        return float(np.log(co / cm) - np.log(pi / p3))

    def residuals(self, u_obs, u_pre, A, dtheta):
        """式(13) r1、r2、r3 三个假设下的位置残差。"""
        p1 = u_pre + A @ dtheta
        p2 = u_pre + self.kappa * (A @ dtheta)
        p3 = u_pre
        return (np.linalg.norm(u_obs - p1),
                np.linalg.norm(u_obs - p2),
                np.linalg.norm(u_obs - p3)), (p1, p2, p3)

    def statistic(self, r3, ri):
        """式(14) Λi=(r3²−ri²)/(2·σu²)。"""
        return float((r3 ** 2 - ri ** 2) / (2.0 * self.sigma_u ** 2))

    def resolvable_limit(self, lam1):
        """式(16) δmin=σu·(2·λ*1)¹ᐟ²。"""
        return float(self.sigma_u * np.sqrt(2.0 * max(lam1, 0.0)))

    def classify(self, candidate, A, dtheta, registered_variance=1.0):
        """判别单个候选斑的归属。"""
        u_obs = candidate['u']
        u_pre = candidate['u_prev']
        (r1, r2, r3), preds = self.residuals(u_obs, u_pre, A, dtheta)
        co, cm = self.costs(registered_variance, candidate.get('gradient', 1.0))
        lam1 = self.threshold(co, cm, 'front')
        lam2 = self.threshold(co, cm, 'back')
        l1 = self.statistic(r3, r1)
        l2 = self.statistic(r3, r2)
        dmin = self.resolvable_limit(lam1)
        if np.linalg.norm(A @ dtheta) < dmin:
            label, conf = 'undetermined', 0.3
        elif l1 > lam1 and l1 >= l2:
            label, conf = 'front', float(np.clip(l1 / (abs(l1) + abs(lam1) + 1), 0.3, 0.99))
        elif l2 > lam2:
            label, conf = 'back', float(np.clip(l2 / (abs(l2) + abs(lam2) + 1), 0.3, 0.99))
        else:
            label, conf = 'texture', 0.8
        self.history.append(label)
        self._update_prior()
        logger.info('判别 斑%s 统计量(%.3f, %.3f) 门限(%.3f, %.3f) 可分辨下限%.4f 归属%s',
                    candidate['spot_id'], l1, l2, lam1, lam2, dmin, label)
        return {'spot_id': candidate['spot_id'], 'label': label,
                'confidence': conf, 'lambda': (lam1, lam2),
                'delta_min': dmin, 'predicted': preds,
                'displacement': np.linalg.norm(u_obs - u_pre)}

    def _update_prior(self):
        """各假设先验概率由本次通行中已判别样本的胜出比例在线更新。"""
        if len(self.history) < 4:
            return
        for key in self.prior:
            self.prior[key] = max(0.05, self.history.count(key) / len(self.history))

    def cross_check(self, results, Sigma_a, Sigma_b, multiple=2.0):
        """式(17) η=‖Δub‖/‖Δua‖，两族互校。

        取同一镜片域内两个已判别为反光族的候选斑，计算两者位移模之比，
        该比值与姿态观测量的比例因子无关。
        """
        refl = [r for r in results if r['label'] in ('front', 'back')]
        if len(refl) < 2:
            return results
        refl = sorted(refl, key=lambda x: x['displacement'], reverse=True)
        a, b = refl[0], refl[1]
        eta = b['displacement'] / max(a['displacement'], 1e-12)
        sigma_k = float(np.sqrt(np.trace(Sigma_a) + np.trace(Sigma_b)) / 10.0)
        low, high = self.kappa - multiple * sigma_k, self.kappa + multiple * sigma_k
        inside = low <= eta <= high
        logger.info('两族互校 位移模之比%.4f 期望%.4f 区间[%.4f, %.4f] %s',
                    eta, self.kappa, low, high, '互为佐证' if inside else '改判为待定')
        if inside:
            a['confidence'] = min(0.99, a['confidence'] * 1.10)
            b['confidence'] = min(0.99, b['confidence'] * 1.10)
        else:
            b['label'] = 'undetermined'
            b['confidence'] *= 0.6
        return results

    def feedback_labels(self, results):
        """判别结果回送位移关系现场求取单元，作为回归样本族标签。"""
        return [r['label'] for r in results]


if __name__ == '__main__':
    from data_generator import PassageDataGenerator
    from lens_glint.noise_inversion import NoiseInversion
    from lens_glint.local_regression import LocalRegression
    g = PassageDataGenerator()
    s = g.generate_all()
    ni = NoiseInversion()
    seg, su, _ = ni.iterate(s[:4000])
    lr = LocalRegression(su)
    fit = lr.fit(seg, np.array([0.10, 0.05]))
    ht = HypothesisTest(su, lr.kappa(seg))
    subset = [x for x in seg if x['seg_label'] == 'rotation'][:8]
    rs = []
    for x in subset:
        cand = {'spot_id': x['spot_id'], 'u': x['u'], 'u_prev': x['u_prev'],
                'gradient': x['gradient']}
        rs.append(ht.classify(cand, fit['A'], x['dtheta']))
    ht.cross_check(rs, fit['Sigma'], fit['Sigma'])
    logger.info('自测 判别结果回送族标签 %s', ht.feedback_labels(rs))
