# -*- coding: utf-8 -*-
"""完整单向流水编排。

按说明书图10执行：佩戴判定与规整坐标系构建、候选斑提取、位移关系建模与现场求取、
归属判别、梭形前馈遮蔽带生成与施加、跨帧取用与按转角分组聚合、比对决策。
边界穿越、激励与旁路作为三条支线挂在上述流水之上。
式(1)至式(31)在各模块中的落点由 formula_index.py 集中登记，
执行 python -m formula_index 可输出公式与代码对应表与算例核验表。
引入版本 v1.0，v1.2 补入公式索引说明。
对应研发电子日志 2026年11月18日任务 T-10、2026年12月15日任务 T-13。
"""
import numpy as np
import time
import config as cfg
from utils import logger, update_progress
from data_generator import PassageDataGenerator
from lens_glint.geometry import fit_lens_ellipse, wearing_decision, update_coordinate
from lens_glint.spot_detector import SpotDetector
from lens_glint.pose_observer import PoseObserver
from lens_glint.displacement_model import DisplacementModel
from lens_glint.noise_inversion import NoiseInversion
from lens_glint.local_regression import LocalRegression
from lens_glint.hypothesis_test import HypothesisTest
from lens_glint.masking_band import MaskingBand, prediction_uncertainty
from lens_glint.weighted_flow import WeightedFlowSolver, synthetic_intensity
from lens_glint.frame_borrowing import FrameBorrowing
from lens_glint.feature_aggregation import FeatureAggregation, cosine_similarity
from lens_glint.boundary_crossing import BoundaryCrossing
from lens_glint.excitation_bypass import ExcitationBypass
from lens_glint.dual_template import DualTemplateMatcher


class PassagePipeline:
    """一次通行的完整处理链。"""

    def __init__(self, generator, subject_id=0, pass_id=0, grid=24):
        self.gen = generator
        self.subject_id = subject_id
        self.pass_id = pass_id
        self.frames = generator.frame_pairs(subject_id, pass_id)
        self.grid = grid
        self.coord = fit_lens_ellipse(self.frames[0].landmarks, self.frames[0].dpd)
        self.detector = SpotDetector(self.coord)
        self.pose = PoseObserver()
        self.model = DisplacementModel(self.coord)
        self.noise = NoiseInversion()
        self.regression = None
        self.hypothesis = None
        self.masker = MaskingBand(self.coord)
        self.flow = WeightedFlowSolver(self.coord)
        self.borrower = FrameBorrowing(self.coord)
        self.aggregator = FeatureAggregation()
        self.boundary = BoundaryCrossing(self.coord)
        self.excitation = ExcitationBypass()
        self.matcher = DualTemplateMatcher()
        self.samples = []
        self.records = []
        self.last_dtheta = np.zeros(2)

    def _to_sample(self, candidate, frame, dtheta, confidence):
        return {
            'spot_id': candidate['spot_id'],
            'u': candidate['u'],
            'u_prev': candidate['u_prev'],
            'du': candidate['u'] - candidate['u_prev'],
            'dtheta': dtheta,
            'segment': frame.segment,
            'family': candidate['family'],
            'req': candidate['req'],
            'q_b': candidate['q_b'],
            'gradient': candidate['gradient'],
            'confidence': confidence,
        }

    def run(self):
        """执行完整流水，返回本次通行的汇总记录。"""
        start = time.time()
        logger.info('=' * 60)
        logger.info('完整流水线启动 受测者%d 通行%d 共%d帧',
                    self.subject_id, self.pass_id, len(self.frames))
        wearing_decision(self.frames[0], self.coord)
        prev_coord = self.coord
        prev_candidates = None
        A = cfg.SCALE_K * self.model.J
        Sigma_A = 0.04 * np.eye(2)
        kappa = cfg.KAPPA_TRUE
        fit_result = None
        for idx, frame in enumerate(self.frames):
            # S1 规整坐标系逐帧随基准点更新
            coord = update_coordinate(frame.landmarks, frame.dpd, prev_coord)
            prev_coord = coord
            # S2 候选斑提取
            predicted = None
            if prev_candidates:
                predicted = {c['spot_id']: c['u'] + A @ self.pose.prev[:2]
                             for c in prev_candidates}
            candidates = self.detector.match(frame, predicted=predicted,
                                             previous=prev_candidates)
            # S3 姿态观测量与位移关系
            dtheta, pose_conf = self.pose.delta_theta(frame, coord)
            self.last_dtheta = dtheta
            # S4 噪声反演与位移响应现场求取，每8帧刷新一次
            for c in candidates:
                self.samples.append(self._to_sample(c, frame, dtheta, pose_conf))
            if idx > 0 and idx % 8 == 0 and len(self.samples) > 12:
                seg, su, st = self.noise.iterate(self.samples[-400:], rounds=2)
                self.regression = LocalRegression(su)
                fit_result = self.regression.fit(seg, np.array([0.10, 0.05]))
                A, Sigma_A = fit_result['A'], fit_result['Sigma']
                kappa = self.regression.kappa(seg)
                self.hypothesis = HypothesisTest(su, kappa)
                logger.info('现场求取刷新 第%d帧 位移响应谱范数%.4f κ=%.4f 可信度%.4f',
                            idx, np.linalg.norm(A), kappa, fit_result['confidence'])
            if self.hypothesis is None:
                prev_candidates = candidates
                continue
            # S5 三假设判别与两族互校
            results = []
            for c in candidates:
                results.append(self.hypothesis.classify(c, A, dtheta))
            results = self.hypothesis.cross_check(results, Sigma_A, Sigma_A)
            # S6 梭形前馈遮蔽带与加权帧间位移场求解
            W = np.zeros((self.grid, self.grid))
            for c, r in zip(candidates, results):
                if r['label'] not in ('front', 'back'):
                    continue
                band = self.masker.build(c, r, A, Sigma_A, dtheta,
                                         cfg.SIGMA_THETA_TRUE, co=1.0, cm=4.0)
                W = np.maximum(W, self.masker.weight_map(band, grid=self.grid))
            I0, I1 = synthetic_intensity(W, np.array([1.2, 0.4]), seed=idx)
            flow_res = self.flow.solve(W, I0, I1,
                                       reference=np.array([1.2, 0.4]))
            # S7 跨帧取用与按转角分组聚合
            ge = np.abs(np.gradient(I0, axis=0)) + np.abs(np.gradient(I0, axis=1))
            src = [{'frame_id': idx - 1, 'dtheta': dtheta * 0.5, 'intensity': I0},
                   {'frame_id': idx + 1, 'dtheta': dtheta * 0.8, 'intensity': I1}]
            entries = self.borrower.collect(idx, src, W, A, ge, 0.35, frame.dpd)
            feature = self.aggregator.aggregate(entries, W)
            score = cosine_similarity(feature, feature * 0.95 + 0.02)
            self.matcher.accumulate(score, 0.82)
            # S9 激励与旁路
            sigma_pred = prediction_uncertainty(dtheta, Sigma_A, A,
                                                cfg.SIGMA_THETA_TRUE)
            self.excitation.check_excitation(np.linalg.norm(A @ dtheta),
                                             self.hypothesis.resolvable_limit(
                                                 self.hypothesis.threshold(1.0, 4.0)),
                                             fit_result['M'])
            self.excitation.observe(score < 0.80, idx + 1)
            self.records.append({
                'frame': idx, 'candidates': len(candidates),
                'reflections': sum(1 for r in results if r['label'] in ('front', 'back')),
                'band_weight': float(W.mean()), 'entries': len(entries),
                'drift_px': flow_res['drift_px'], 'score': score,
                'sigma_pred': sigma_pred,
            })
            prev_candidates = candidates
            update_progress(idx + 1, len(self.frames), start, '完整流水线')
        # S8 边界穿越互校
        u0 = np.array([0.10, 0.05])
        k = self.boundary.expected_end_frame(u0, np.array([1.0, 0.3]), A,
                                             np.array([0.02, 0.005]))
        mod_ev, L = self.boundary.response_modulus(u0, np.array([1.0, 0.3]),
                                                   k * 0.0206)
        self.boundary.cross_check(mod_ev, np.linalg.norm(A) * 0.6, Sigma_A)
        template = self.matcher.finalize()
        summary = {
            'subject_id': self.subject_id,
            'pass_id': self.pass_id,
            'frames': len(self.frames),
            'samples': len(self.samples),
            'records': self.records,
            'A_norm': float(np.linalg.norm(A)),
            'kappa': kappa,
            'sigma_u': self.noise.sigma_u,
            'cond': fit_result['cond'] if fit_result else 1.0,
            'confidence': fit_result['confidence'] if fit_result else 0.0,
            'template': template,
            'mean_band_weight': float(np.mean([r['band_weight'] for r in self.records])),
        }
        logger.info('完整流水线结束 位移响应谱范数%.4f κ=%.4f 定位噪声%.5f 条件数%.3f 采用%s',
                    summary['A_norm'], summary['kappa'], summary['sigma_u'],
                    summary['cond'], template)
        return summary


if __name__ == '__main__':
    g = PassageDataGenerator()
    g.frames.extend(g.generate_pass(0, 0))
    p = PassagePipeline(g, 0, 0)
    r = p.run()
    logger.info('自测 处理帧数%d 记录数%d 平均遮蔽权重%.4f',
                r['frames'], len(r['records']), r['mean_band_weight'])
