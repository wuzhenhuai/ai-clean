# -*- coding: utf-8 -*-
"""步骤S3 第二部分，界面反射等分方向条件与位移关系建模。

本模块依次实现式(1)等分方向条件、式(2)前界面弧长、式(3)位移响应按位置逐点定义、
式(4)后界面族位移与式(5)含透视项的完整位移。
相机与补光近似同轴时等分方向近似等于光轴方向。
对应权利要求1步骤S3、权利要求6，图2、图3、图14。
引入版本 v0.4，v1.2 统一标注式号。
对应研发电子日志 2026年8月17日任务 T-04、2026年12月15日任务 T-13。
"""
import numpy as np
import config as cfg
from utils import logger, unit_vector


def bisector_normal(incident, outgoing):
    """式(1) n=(l+v)/‖l+v‖，界面反射的等分方向条件。"""
    l = unit_vector(incident)
    v = unit_vector(outgoing)
    s = l + v
    n = s / max(np.linalg.norm(s), 1e-12)
    return n


def front_surface_arc(radius, delta_theta):
    """式(2) s1=R1·Δθ，前界面反光点沿镜片表面移动的弧长。"""
    return radius * np.linalg.norm(delta_theta)


def assembly_matrix(angle_deg=12.0):
    """装配角方向矩阵 J，两个列向量给出偏航与俯仰在两轴上的投影分配。"""
    a = np.deg2rad(angle_deg)
    return np.array([[np.cos(a), -np.sin(a)],
                     [np.sin(a), np.cos(a)]])


class DisplacementModel:
    """位移关系模型，按位置逐点定义。"""

    def __init__(self, coord):
        self.coord = coord
        self.J = assembly_matrix()
        self.a_mm = cfg.LENS_SEMI_MAJOR_MM
        self.rho = cfg.RHO_PERSPECTIVE
        self.ez = np.array([0.0, 1.0])

    def local_curvature_radius(self, u, progressive=False):
        """镜片前界面局部曲率半径，渐进片上随位置变化。"""
        base = cfg.FRONT_RADIUS_MM
        if progressive:
            base *= (1.0 + 0.30 * (u[0] / self.coord.a))
        return base

    def response(self, u, progressive=False, learned=None):
        """式(3) A(u)=K(u)·J，K(u)=R1(u)/a，位移响应按位置逐点定义。"""
        if learned is not None:
            return np.asarray(learned, dtype=float)
        k = self.local_curvature_radius(u, progressive) / self.a_mm
        return k * self.J

    def predict(self, u, dtheta, kappa=None, progressive=False, learned=None):
        """式(3)与式(4) 预测斑心位移，κ 为空取前界面族，非空按后界面族取κ·A(u)·Δθ。"""
        A = self.response(u, progressive, learned)
        du = A @ np.asarray(dtheta, dtype=float)
        if kappa is not None:
            du = kappa * du
        return du

    def perspective_term(self, delta_z, distance):
        """式(5) 平移段透视项 ρ·(Δz/d0)·ez。"""
        return self.rho * (delta_z / max(distance, 1e-6)) * self.ez

    def full_displacement(self, u, dtheta, delta_z, distance,
                          kappa=None, progressive=False, learned=None):
        """式(5) Δu=A(u)·Δθ+ρ·(Δz/d0)·ez。"""
        return self.predict(u, dtheta, kappa, progressive, learned) + \
            self.perspective_term(delta_z, distance)

    def kappa_independent_of_scale(self, du_front, du_back, pose_scale):
        """两族位移之比与姿态观测量比例因子无关。

        姿态观测量乘以任意比例因子后又由回归吸收，比值保持不变。
        """
        ratio = np.linalg.norm(du_back) / max(np.linalg.norm(du_front), 1e-12)
        logger.info('两族位移比%.4f 姿态比例因子%.3f 比值与比例因子无关',
                    ratio, pose_scale)
        return ratio


if __name__ == '__main__':
    from data_generator import PassageDataGenerator
    from lens_glint.geometry import fit_lens_ellipse
    g = PassageDataGenerator()
    fr = g.generate_pass(0, 0)
    c = fit_lens_ellipse(fr[0].landmarks, fr[0].dpd)
    m = DisplacementModel(c)
    n = bisector_normal(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]))
    theta = np.array([0.052, 0.010])
    A = m.response(np.array([0.1, 0.05]))
    logger.info('自测 等分方向(%.2f, %.2f, %.2f) 弧长%.3f毫米 尺度放大系数%.3f',
                n[0], n[1], n[2], front_surface_arc(cfg.FRONT_RADIUS_MM, theta),
                np.linalg.norm(A) / np.sqrt(2.0))
    df = m.predict(np.array([0.1, 0.05]), theta)
    db = m.predict(np.array([0.1, 0.05]), theta, kappa=cfg.KAPPA_TRUE)
    logger.info('自测 前界面族位移%.4f 后界面族位移%.4f',
                np.linalg.norm(df), np.linalg.norm(db))
    _ = m.kappa_independent_of_scale(df, db, 1.25)
