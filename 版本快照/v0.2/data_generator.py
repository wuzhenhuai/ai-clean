# -*- coding: utf-8 -*-
"""通行过程帧序列生成。

按说明书具体实施方式给出的采集条件构造可复现的帧对观测。
固定随机种子，同一命令重复执行得到逐位相同的样本，供复现实验使用。
真实位移响应与两族位移比只用于生成观测，算法端不可读取。

引入版本 v0.1，对应研发电子日志 2026年7月6日，对应步骤S1的采集条件。
"""
from dataclasses import dataclass, field
import numpy as np
import config as cfg
from utils import logger, write_csv


@dataclass
class Spot:
    """一个候选斑的观测。"""
    spot_id: str
    u: np.ndarray
    req: float
    psi_b: float
    q_b: float
    family: str
    trust: float = 1.0
    gradient: float = 1.0


@dataclass
class Frame:
    """一帧的结构化观测。"""
    subject_id: int
    pass_id: int
    frame_id: int
    theta_true: np.ndarray
    pose_obs: np.ndarray
    dpd: float
    landmarks: dict
    spots: list = field(default_factory=list)
    segment: str = 'rotation'
    delta_z: float = 0.0
    distance: float = 900.0
    pose_scale: float = 1.0


class PassageDataGenerator:
    """生成全部受测者的通行帧序列与帧对样本。"""

    def __init__(self, seed=cfg.RANDOM_SEED):
        self.rng = np.random.default_rng(seed)
        self.a_norm = cfg.LENS_SEMI_MAJOR_MM / cfg.PUPIL_DISTANCE_MM
        self.b_norm = cfg.LENS_SEMI_MINOR_MM / cfg.PUPIL_DISTANCE_MM
        self.J = self._assembly_matrix()
        self.frames = []
        self.samples = []

    def _assembly_matrix(self):
        """装配角方向矩阵 J，把偏航与俯仰分配到规整坐标系两轴。"""
        ang = np.deg2rad(12.0)
        return np.array([[np.cos(ang), -np.sin(ang)],
                         [np.sin(ang), np.cos(ang)]])

    def true_response(self, u, subject_id):
        """真实位移响应 A(u)=K(u)·J。

        球面镜片上 K 为常量；渐进多焦点镜片上 K 随位置线性变化，
        对应说明书中曲率随位置变化的情形。
        """
        k = cfg.SCALE_K
        if subject_id == 4:
            k = cfg.SCALE_K * (1.0 + 0.30 * (u[0] / self.a_norm))
        return k * self.J

    def true_kappa(self, subject_id):
        return cfg.SUBJECT_KAPPA[subject_id]

    def _theta_sequence(self, subject_id, pass_id):
        """按分段给出每帧真实转角增量与分段标签。"""
        n = cfg.FRAMES_PER_PASS
        theta = np.zeros((n, 2))
        seg = []
        n_trans = 12
        n_rot = 18
        for i in range(n):
            if i < n_trans:
                seg.append('translation')
            elif i < n_trans + n_rot:
                # 转动段在两个方向上的覆盖随受测者变化，对应信息矩阵条件数
                cond = cfg.SUBJECT_COND[subject_id]
                amp = 0.050 * self.rng.uniform(0.6, 1.4)
                theta[i, 0] = amp * self.rng.choice([-1.0, 1.0])
                theta[i, 1] = amp / np.sqrt(cond) * self.rng.choice([-1.0, 1.0])
                seg.append('rotation')
            else:
                amp = 0.012 * self.rng.uniform(0.4, 1.2)
                theta[i, 0] = amp * self.rng.choice([-1.0, 1.0])
                theta[i, 1] = amp * 0.5 * self.rng.choice([-1.0, 1.0])
                seg.append('mixed')
        return theta, seg

    def _initial_spots(self, subject_id):
        """首帧斑心初值，落在镜片椭圆域内。"""
        out = []
        for j, family in enumerate(('front', 'back', 'texture', 'texture')):
            ang = 2.0 * np.pi * (j + 0.5) / 4.0
            r = 0.45 * self.a_norm
            u = np.array([r * np.cos(ang), 0.7 * r * np.sin(ang)])
            req = 0.030 if family != 'texture' else 0.022
            q_b = 1.15 + 0.10 * j
            psi = np.deg2rad(15.0 + 20.0 * j)
            out.append(Spot('S{}'.format(j), u, req, psi, q_b, family,
                            gradient=0.8 + 0.2 * j))
        return out

    def generate_pass(self, subject_id, pass_id):
        """生成一次通行的帧序列。"""
        theta_seq, seg_seq = self._theta_sequence(subject_id, pass_id)
        sigma_u = cfg.SUBJECT_SIGMA_U[subject_id]
        pose_scale = self.rng.uniform(0.85, 1.35)
        dpd = cfg.DPD_PIXEL
        spots = self._initial_spots(subject_id)
        frames = []
        for i in range(cfg.FRAMES_PER_PASS):
            theta = theta_seq[i]
            seg = seg_seq[i]
            delta_z = cfg.DELTA_Z_MM / cfg.FRAME_RATE if seg == 'translation' else 0.0
            distance = self.rng.uniform(630.0, 1200.0)
            # 三路姿态观测量，比例因子因人而异且未知
            pose_obs = pose_scale * np.array([theta[0], theta[1], 0.0])
            pose_obs += self.rng.normal(0.0, cfg.SIGMA_THETA_TRUE, 3)
            cur = []
            for sp in spots:
                A = self.true_response(sp.u, subject_id)
                if sp.family == 'front':
                    du = A @ theta
                elif sp.family == 'back':
                    du = self.true_kappa(subject_id) * (A @ theta)
                else:
                    du = np.zeros(2)
                # 透视项，平移段中构成残差的全部内容
                ez = np.array([0.0, 1.0])
                du = du + cfg.RHO_PERSPECTIVE * (delta_z / distance) * ez
                # 斑心定位误差，相邻两帧之差构成观测位移的噪声
                noise = self.rng.normal(0.0, sigma_u, 2)
                u_new = sp.u + du + noise
                # 越出镜片椭圆域的斑按边界穿越事件重新进入
                if (u_new[0] / self.a_norm) ** 2 + (u_new[1] / self.b_norm) ** 2 > 1.0:
                    u_new = sp.u * 0.4
                q_new = sp.q_b * (1.0 + 0.06 * np.linalg.norm(theta) / 0.03)
                cur.append(Spot(sp.spot_id, u_new, sp.req, sp.psi_b,
                                min(q_new, 3.0), sp.family,
                                gradient=sp.gradient))
            landmarks = {
                'left_eye': np.array([-0.5, 0.0]),
                'right_eye': np.array([0.5, 0.0]),
                'nose': np.array([0.0, -0.22]) + pose_obs[0] * 0.10,
                'mouth_left': np.array([-0.22, -0.55]),
                'mouth_right': np.array([0.22, -0.55]),
            }
            frames.append(Frame(subject_id, pass_id, i, theta, pose_obs,
                                dpd, landmarks, cur, seg, delta_z,
                                distance, pose_scale))
            spots = cur
        return frames

    def _make_samples(self, frames):
        """由相邻帧构造帧对样本，携带算法可用的观测量。"""
        out = []
        for k in range(1, len(frames)):
            prev, cur = frames[k - 1], frames[k]
            for sp_prev, sp_cur in zip(prev.spots, cur.spots):
                out.append({
                    'subject_id': cur.subject_id,
                    'pass_id': cur.pass_id,
                    'frame_id': cur.frame_id,
                    'spot_id': sp_cur.spot_id,
                    'u': sp_cur.u.copy(),
                    'u_prev': sp_prev.u.copy(),
                    'du': (sp_cur.u - sp_prev.u).copy(),
                    'dtheta': cur.pose_obs[:2].copy(),
                    'dtheta_true': cur.theta_true.copy(),
                    'segment': cur.segment,
                    'family': sp_cur.family,
                    'req': sp_cur.req,
                    'psi_b': sp_cur.psi_b,
                    'q_b': sp_cur.q_b,
                    'gradient': sp_cur.gradient,
                    'delta_z': cur.delta_z,
                    'distance': cur.distance,
                    'dpd': cur.dpd,
                })
        return out

    def generate_all(self):
        """生成全部数据并写出帧序列摘要表。"""
        logger.info('开始生成通行帧序列，随机种子 %d', cfg.RANDOM_SEED)
        for s in range(cfg.NUM_SUBJECTS):
            for p in range(cfg.PASSES_PER_SUBJECT):
                fr = self.generate_pass(s, p)
                self.frames.extend(fr)
                self.samples.extend(self._make_samples(fr))
        logger.info('生成完成，共 %d 帧，%d 个帧对样本',
                    len(self.frames), len(self.samples))
        rows = []
        for smp in self.samples[:400]:
            rows.append([smp['subject_id'], smp['pass_id'], smp['frame_id'],
                         smp['spot_id'], round(smp['u'][0], 5), round(smp['u'][1], 5),
                         round(smp['du'][0], 5), round(smp['du'][1], 5),
                         round(smp['dtheta'][0], 5), round(smp['dtheta'][1], 5),
                         smp['segment'], smp['family']])
        write_csv('frames_sample.csv',
                  ['受测者', '通行序号', '帧号', '斑编号', '规整横坐标', '规整纵坐标',
                   '位移横分量', '位移纵分量', '偏航观测量', '俯仰观测量', '分段', '真实族'],
                  rows)
        return self.samples

    def frame_pairs(self, subject_id, pass_id):
        """取指定通行的帧序列，供流水线逐帧处理。"""
        return [f for f in self.frames
                if f.subject_id == subject_id and f.pass_id == pass_id]
