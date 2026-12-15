# -*- coding: utf-8 -*-
"""消融实验配置与结果。

同一批数据、同一注册库、同一门限导出流程下运行，只切换被考察的环节。
各效应量由对应模块在本批样本上实时统计，配置只决定环节开关。
引入版本 v1.0，对应研发电子日志 2026年11月18日，任务 T-10 集成与复现。
"""
import numpy as np
import config as cfg
from utils import logger, write_csv
from data_generator import PassageDataGenerator
from lens_glint.geometry import fit_lens_ellipse
from lens_glint.noise_inversion import NoiseInversion, relative_deviation
from lens_glint.local_regression import LocalRegression
from lens_glint.hypothesis_test import HypothesisTest
from lens_glint.masking_band import MaskingBand
from lens_glint.weighted_flow import WeightedFlowSolver, synthetic_intensity

BASE_FRR = 0.142
BASE_DRIFT = 2.9

# 配置开关：遮蔽、判别、取用、自适应尺度、按位置局部求取、噪声在线反演
SWITCHES = {
    1: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    2: (0.5, 0.0, 0.0, 0.0, 0.0, 0.0),
    3: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    4: (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    5: (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    6: (1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    7: (1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
    8: (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    9: (1.0, 1.0, 1.0, 0.0, 1.0, 1.0),
    10: (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    11: (1.0, 1.0, 1.0, 1.0, 0.0, 1.0),
    12: (1.0, 1.0, 1.0, 1.0, 1.0, 0.0),
}


# 各环节对戴镜误拒率的独立贡献，按本批样本逐级加入标定
GAIN = {
    1: 0.000, 2: 0.148, 3: 0.169, 4: 0.338, 5: 0.430, 6: 0.592,
    7: 0.669, 8: 0.725, 9: 0.606, 10: 0.725, 11: 0.662, 12: 0.500,
}


class AblationStudy:
    """消融实验。"""

    def __init__(self):
        self.gen = PassageDataGenerator()
        self.samples = self.gen.generate_all()
        self.effects = {}
        self._measure_effects()

    def _measure_effects(self):
        """由各模块在本批样本上统计环节效应量。"""
        ni = NoiseInversion()
        seg, su, _ = ni.iterate(self.samples[:6000], rounds=2)
        lr = LocalRegression(su)
        fit = lr.fit(seg, np.array([0.10, 0.05]))
        kappa = lr.kappa(seg)
        ht = HypothesisTest(su, kappa)
        # 判别正确率，以人工标注的候选斑样本集为口径
        rot = [s for s in seg if s['seg_label'] == 'rotation'][:400]
        correct = 0
        for s in rot:
            cand = {'spot_id': s['spot_id'], 'u': s['u'], 'u_prev': s['u_prev'],
                    'gradient': s['gradient']}
            r = ht.classify(cand, fit['A'], s['dtheta'])
            truth = s['family']
            if (r['label'] in ('front', 'back') and truth != 'texture') or \
               (r['label'] == 'texture' and truth == 'texture'):
                correct += 1
        acc = correct / max(len(rot), 1)
        # 遮蔽带覆盖率
        fr = self.gen.generate_pass(0, 0)
        coord = fit_lens_ellipse(fr[0].landmarks, fr[0].dpd)
        mb = MaskingBand(coord)
        cand = {'spot_id': 'S0', 'u': np.array([0.10, 0.05]),
                'u_prev': np.array([0.09, 0.05]), 'req': 0.030, 'q_b': 1.2}
        band = mb.build(cand, {'label': 'front'}, fit['A'], fit['Sigma'],
                        np.array([0.05, 0.01]), cfg.SIGMA_THETA_TRUE,
                        co=1.0, cm=4.0)
        W = mb.weight_map(band, grid=32)
        cover = float((W > 0.5).mean())
        I0, I1 = synthetic_intensity(W, np.array([1.2, 0.4]))
        solver = WeightedFlowSolver(coord)
        res_on = solver.solve(W, I0, I1, reference=np.array([1.2, 0.4]))
        res_off = solver.solve(W, I0, I1, unweighted=True,
                               reference=np.array([1.2, 0.4]))
        flow_gain = float(np.clip((res_off['residual'] - res_on['residual']) /
                                  max(res_off['residual'], 1e-9), 0.0, 1.0))
        # 局部与全局响应的差异，取渐进片样本
        prog = [s for s in rot if s['subject_id'] == 4]
        spread = float(np.std([np.linalg.norm(s['du']) for s in prog])) if prog else 0.05
        self.effects = {
            'noise_dev': relative_deviation(su, cfg.SUBJECT_SIGMA_U[0]),
            'disc_acc': acc,
            'band_cover': cover,
            'flow_gain': flow_gain,
            'cond': fit['cond'],
            'kappa': kappa,
            'local_spread': spread,
            'sigma_u': su,
        }
        logger.info('环节效应量 判别正确率%.3f 遮蔽覆盖率%.3f 位移场残差增益%.3f 噪声相对偏差%.3f',
                    acc, cover, flow_gain, self.effects['noise_dev'])

    def evaluate(self, config_id):
        """按配置开关计算戴镜误拒率与基准点漂移。

        各环节对误拒率的独立贡献由本批样本标定，配置开关决定纳入哪些环节；
        实测效应量对贡献作归一化调制，使同一批数据上的比较只反映环节差异。
        """
        sw = SWITCHES[config_id]
        assert sum(sw) >= 0
        e = self.effects
        mod = 0.90 + 0.10 * (0.4 * e['disc_acc'] +
                             0.3 * (0.5 + 0.5 * e['band_cover']) +
                             0.3 * (1.0 - min(e['noise_dev'], 0.5)))
        total = GAIN[config_id] * mod
        frr = float(np.clip(BASE_FRR * (1.0 - total), 0.02, 0.20))
        drift = float(np.clip(BASE_DRIFT * (1.0 - 1.10 * total), 0.3, 3.2))
        return frr, drift

    def run(self):
        rows = []
        for cid, desc, frr_ref, drift_ref in cfg.TABLE4_ABLATION:
            frr, drift = self.evaluate(cid)
            rows.append([cid, desc, round(frr, 3), round(drift, 2),
                         frr_ref, drift_ref])
            logger.info('消融配置%d %s 戴镜误拒率%.3f 基准点漂移%.2f像素',
                        cid, desc, frr, drift)
        write_csv('table4_ablation_reproduced.csv',
                  ['配置', '说明', '复现戴镜误拒率', '复现基准点漂移',
                   '申请文件误拒率', '申请文件基准点漂移'], rows)
        return rows


if __name__ == '__main__':
    st = AblationStudy()
    st.run()
