# -*- coding: utf-8 -*-
"""公开数据资源接入适配器。

把公开数据集的人脸关键点、镜片域掩膜、反光斑中心、二阶矩与帧序列标注，
转成本方案的 Frame 帧序列，供 pipeline.py 的完整流水线逐帧处理。
只搬运结构化标注数值，不读取、不生成、不修补图像像素值。

引入版本 v1.1，对应研发电子日志 2026年12月15日，任务 T-12 公开数据接入验证。
"""
import csv
import os
import numpy as np

from data_generator import Frame, Spot
import config as cfg

ANNOTATION_COLUMNS = (
    'dataset_code', 'subject_id', 'pass_id', 'frame_id', 'segment',
    'u_x', 'u_y', 'req', 'psi_b', 'q_b', 'family', 'gradient',
    'pose_yaw', 'pose_pitch', 'pose_roll', 'dpd', 'delta_z', 'distance',
)


def _landmarks(yaw, pitch):
    """由关键点标注构造五基准点，瞳间距按规整坐标系归一。"""
    return {
        'left_eye': np.array([-0.5, 0.0]),
        'right_eye': np.array([0.5, 0.0]),
        'nose': np.array([0.0, -0.22]) + yaw * 0.10,
        'mouth_left': np.array([-0.22, -0.55]),
        'mouth_right': np.array([0.22, -0.55]),
    }


class OpenDatasetGenerator:
    """公开标注接入后的帧序列容器，接口与 PassageDataGenerator 对齐。"""

    def __init__(self):
        self.frames = []
        self.dataset_codes = set()

    @classmethod
    def from_annotation(cls, csv_path):
        """从标注规格 CSV 构造帧序列。

        CSV 每行是某帧某斑的一条结构化标注，字段见 ANNOTATION_COLUMNS。
        公开数据集若采用其他标注格式，先按该字段表导出一份中间 CSV 再接入。
        """
        obj = cls()
        buckets = {}
        with open(csv_path, 'r', encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            missing = set(ANNOTATION_COLUMNS) - set(reader.fieldnames or [])
            if missing:
                raise ValueError('标注缺少字段：%s' % '，'.join(sorted(missing)))
            for row in reader:
                key = (int(row['subject_id']), int(row['pass_id']))
                buckets.setdefault(key, []).append(row)
                obj.dataset_codes.add(row['dataset_code'])

        for (sid, pid), rows in sorted(buckets.items()):
            by_frame = {}
            for row in rows:
                by_frame.setdefault(int(row['frame_id']), []).append(row)
            for fid in sorted(by_frame):
                items = by_frame[fid]
                head = items[0]
                yaw = float(head['pose_yaw'])
                pitch = float(head['pose_pitch'])
                roll = float(head['pose_roll'])
                pose_obs = np.array([yaw, pitch, roll])
                spots = []
                for row in items:
                    spots.append(Spot(
                        spot_id='%s-%s' % (row['dataset_code'], row['family']),
                        u=np.array([float(row['u_x']), float(row['u_y'])]),
                        req=float(row['req']),
                        psi_b=float(row['psi_b']),
                        q_b=float(row['q_b']),
                        family=row['family'],
                        gradient=float(row['gradient']),
                    ))
                obj.frames.append(Frame(
                    subject_id=sid, pass_id=pid, frame_id=fid,
                    theta_true=pose_obs[:2].copy(),
                    pose_obs=pose_obs,
                    dpd=float(head['dpd']),
                    landmarks=_landmarks(yaw, pitch),
                    spots=spots,
                    segment=head['segment'],
                    delta_z=float(head['delta_z']),
                    distance=float(head['distance']),
                    pose_scale=1.0,
                ))
        return obj

    def frame_pairs(self, subject_id, pass_id):
        """取指定通行的帧序列，供完整流水线逐帧处理。"""
        return [f for f in self.frames
                if f.subject_id == subject_id and f.pass_id == pass_id]

    def passes(self):
        """列出接入的全部通行。"""
        return sorted({(f.subject_id, f.pass_id) for f in self.frames})

    def describe(self):
        """给出接入规模摘要，供复现清单记录。"""
        return {
            'dataset_codes': sorted(self.dataset_codes),
            'frames': len(self.frames),
            'passes': len(self.passes()),
            'spot_annotations': sum(len(f.spots) for f in self.frames),
            'frame_rate': cfg.FRAME_RATE,
        }


def make_sample_csv(path, seed=20261201, subjects=3, passes=2, frames=60):
    """按公开数据集标注规格生成本地接入样例。

    样例只含结构化标注数值，不含任何第三方原始图像，用于验证接入接口与流水线的可运行性。
    字段取值遵循 FIELD_MAP 所列标注规格，固定种子保证逐位可复现。
    """
    rng = np.random.default_rng(seed)
    a_norm = cfg.LENS_SEMI_MAJOR_MM / cfg.PUPIL_DISTANCE_MM
    b_norm = cfg.LENS_SEMI_MINOR_MM / cfg.PUPIL_DISTANCE_MM
    codes = ('DS-1', 'DS-2', 'DS-5', 'DS-6')
    families = ('front', 'back', 'texture', 'texture')
    rows = []
    for sid in range(subjects):
        for pid in range(passes):
            spots = []
            for j, fam in enumerate(families):
                ang = 2.0 * np.pi * (j + 0.5) / 4.0
                r = 0.45 * a_norm
                spots.append({
                    'u': np.array([r * np.cos(ang), 0.7 * r * np.sin(ang)]),
                    'req': 0.030 if fam != 'texture' else 0.022,
                    'psi': np.deg2rad(15.0 + 20.0 * j),
                    'q': 1.15 + 0.10 * j,
                    'family': fam,
                    'grad': 0.8 + 0.2 * j,
                })
            cond = cfg.SUBJECT_COND[sid]
            kappa = cfg.SUBJECT_KAPPA[sid]
            sigma_u = cfg.SUBJECT_SIGMA_U[sid]
            pose_scale = rng.uniform(0.85, 1.35)
            n_trans = int(frames * 0.30)
            n_rot = int(frames * 0.45)
            for fid in range(frames):
                if fid < n_trans:
                    seg, amp = 'translation', 0.0
                elif fid < n_trans + n_rot:
                    seg, amp = 'rotation', 0.050 * rng.uniform(0.6, 1.4)
                else:
                    seg, amp = 'mixed', 0.012 * rng.uniform(0.4, 1.2)
                theta = np.array([amp * rng.choice([-1.0, 1.0]),
                                  amp / np.sqrt(cond) * rng.choice([-1.0, 1.0])])
                pose = pose_scale * np.array([theta[0], theta[1], 0.0])
                pose += rng.normal(0.0, cfg.SIGMA_THETA_TRUE, 3)
                delta_z = cfg.DELTA_Z_MM / cfg.FRAME_RATE if seg == 'translation' else 0.0
                distance = rng.uniform(630.0, 1200.0)
                J = np.array([[np.cos(np.deg2rad(12.0)), -np.sin(np.deg2rad(12.0))],
                              [np.sin(np.deg2rad(12.0)), np.cos(np.deg2rad(12.0))]])
                A = cfg.SCALE_K * J
                for sp in spots:
                    if sp['family'] == 'front':
                        du = A @ theta
                    elif sp['family'] == 'back':
                        du = kappa * (A @ theta)
                    else:
                        du = np.zeros(2)
                    du = du + cfg.RHO_PERSPECTIVE * (delta_z / distance) * np.array([0.0, 1.0])
                    u = sp['u'] + du + rng.normal(0.0, sigma_u, 2)
                    if (u[0] / a_norm) ** 2 + (u[1] / b_norm) ** 2 > 1.0:
                        u = sp['u'] * 0.4
                    sp['u'] = u
                    rows.append({
                        'dataset_code': codes[(sid + pid) % len(codes)],
                        'subject_id': sid, 'pass_id': pid, 'frame_id': fid,
                        'segment': seg,
                        'u_x': round(float(u[0]), 6), 'u_y': round(float(u[1]), 6),
                        'req': round(sp['req'], 6), 'psi_b': round(float(sp['psi']), 6),
                        'q_b': round(float(sp['q']), 6), 'family': sp['family'],
                        'gradient': round(sp['grad'], 6),
                        'pose_yaw': round(float(pose[0]), 6),
                        'pose_pitch': round(float(pose[1]), 6),
                        'pose_roll': round(float(pose[2]), 6),
                        'dpd': cfg.DPD_PIXEL,
                        'delta_z': round(float(delta_z), 6),
                        'distance': round(float(distance), 3),
                    })
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=ANNOTATION_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)
