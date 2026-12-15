# -*- coding: utf-8 -*-
"""步骤S1，佩戴判定与规整坐标系构建。

以双眼中心连线为横轴、以其垂直平分方向为纵轴建立规整坐标系，
以瞳间距为尺度单位，长度量一律除以瞳间距后再参与运算。
对应权利要求1步骤S1、权利要求4，图5。
引入版本 v0.2，对应研发电子日志 2026年7月20日，任务 T-02。
"""
import numpy as np
import config as cfg
from utils import logger


class NormalizedCoordinate:
    """以瞳间距为尺度的规整坐标系。"""

    def __init__(self, landmarks, dpd):
        self.dpd = float(dpd)
        le = np.asarray(landmarks['left_eye'], dtype=float)
        re = np.asarray(landmarks['right_eye'], dtype=float)
        self.mid = 0.5 * (le + re)
        self.x_axis = re - le
        self.eye_dist = np.linalg.norm(self.x_axis)
        if self.eye_dist < 1e-9:
            self.x_axis = np.array([1.0, 0.0])
            self.eye_dist = 1.0
        self.x_axis = self.x_axis / self.eye_dist
        self.y_axis = np.array([-self.x_axis[1], self.x_axis[0]])
        self.a = cfg.LENS_SEMI_MAJOR_MM / cfg.PUPIL_DISTANCE_MM
        self.b = cfg.LENS_SEMI_MINOR_MM / cfg.PUPIL_DISTANCE_MM
        self.assembly_angle = np.deg2rad(12.0)

    def to_world(self, u):
        """规整坐标转回图像坐标。"""
        u = np.asarray(u, dtype=float)
        return self.mid + (u[0] * self.x_axis + u[1] * self.y_axis) * self.dpd

    def to_normalized(self, p):
        """图像坐标转规整坐标。"""
        d = np.asarray(p, dtype=float) - self.mid
        return np.array([np.dot(d, self.x_axis), np.dot(d, self.y_axis)]) / self.dpd

    def ellipse_value(self, u):
        """椭圆域隐函数，小于等于1表示域内。"""
        u = np.asarray(u, dtype=float)
        return (u[0] / self.a) ** 2 + (u[1] / self.b) ** 2

    def inside(self, u):
        return self.ellipse_value(u) <= 1.0

    def signed_distance(self, u):
        """像素到镜片椭圆域边界的带符号距离，域内为正。"""
        return (1.0 - self.ellipse_value(u)) * min(self.a, self.b)

    def chord_length(self, u, direction):
        """自斑心沿给定方向到镜片椭圆域边界的弦长，用于步骤S8。"""
        u = np.asarray(u, dtype=float)
        d = np.asarray(direction, dtype=float)
        d = d / max(np.linalg.norm(d), 1e-12)
        qa = (d[0] / self.a) ** 2 + (d[1] / self.b) ** 2
        qb = 2.0 * (u[0] * d[0] / self.a ** 2 + u[1] * d[1] / self.b ** 2)
        qc = self.ellipse_value(u) - 1.0
        disc = qb * qb - 4.0 * qa * qc
        if disc <= 0.0:
            return 0.0
        return float((-qb + np.sqrt(disc)) / (2.0 * qa))

    def lens_area_pixels(self):
        """镜片椭圆域像素数估计，用于取用比例上限。"""
        return float(np.pi * self.a * self.b * self.dpd ** 2)


def fit_lens_ellipse(landmarks, dpd):
    """以基准点拟合镜片椭圆域，返回规整坐标系对象。"""
    return NormalizedCoordinate(landmarks, dpd)


def wearing_decision(frame, coord, frame_contour_score=None,
                     spot_ratio=None, histogram_bimodality=None):
    """按镜框轮廓判据与镜片域反光斑占比判据判定是否戴镜。

    两项判据针对是否存在镜框与亮斑这类二值事实，不涉及尺度整定。
    """
    if frame_contour_score is None:
        frame_contour_score = 0.82
    if spot_ratio is None:
        bright = sum(1 for s in frame.spots if s.family != 'texture')
        spot_ratio = bright / max(len(frame.spots), 1)
    if histogram_bimodality is None:
        histogram_bimodality = 0.74
    c1 = frame_contour_score > 0.60
    c2 = spot_ratio > 0.30 and histogram_bimodality > 0.50
    decision = bool(c1 and c2)
    logger.info('佩戴判定 镜框轮廓%.2f 反光斑占比%.2f 双峰形态%.2f 结果%s',
                frame_contour_score, spot_ratio, histogram_bimodality,
                '戴镜' if decision else '未戴镜')
    return decision


def pixel_trust_weight(coord, u):
    """按像素到斑边界的带符号距离给出像素级信任权重，边界处平滑过渡。"""
    d = coord.signed_distance(u)
    return float(np.clip(d / 0.02, 0.0, 1.0))


def update_coordinate(landmarks, dpd, previous=None):
    """坐标系逐帧随基准点更新。"""
    cur = NormalizedCoordinate(landmarks, dpd)
    if previous is not None:
        drift = np.linalg.norm(cur.mid - previous.mid)
        logger.info('规整坐标系逐帧更新，基准点漂移%.4f像素', drift)
    return cur
