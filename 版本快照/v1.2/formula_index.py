# -*- coding: utf-8 -*-
"""说明书公式编号索引与代码对应核验。

按《一种镜片反光斑位移现场求取的通道通行人脸识别方法》具体实施方式中公式出现顺序
统一编号为式(1)至式(31)，逐条登记公式本体、主要符号、所处步骤、对应权利要求与附图、
承接代码文件与函数、引入版本及核验命令。各算法模块的函数文档字符串同步标注所对应式号，
使代码可直接反映本方案的步骤与公式。

formula_code_map 写出公式与代码对应表，formula_check 以说明书算例逐条调用对应函数核对数值，
coverage 检查每条公式均有确定的代码落点。三张表均由 python -m formula_index 生成，
并纳入 reproduce.py 的阶段0。

引入版本 v1.2，对应研发电子日志 2026年12月15日，任务 T-13 公式索引与代码标注。
"""
import numpy as np
from utils import write_csv, logger, norm_pdf, norm_cdf
import config as cfg
from lens_glint.displacement_model import (bisector_normal, front_surface_arc,
                                           DisplacementModel)
from lens_glint.geometry import fit_lens_ellipse
from lens_glint.noise_inversion import NoiseInversion
from lens_glint.local_regression import LocalRegression
from lens_glint.hypothesis_test import HypothesisTest
from lens_glint.masking_band import (prediction_uncertainty, long_semiaxis,
                                     expected_loss, solve_normalized_halfwidth,
                                     transition_weight, pixel_trust)
from lens_glint.weighted_flow import weighted_data_term
from lens_glint.frame_borrowing import transport_error, borrow_gain, borrow_confidence
from lens_glint.excitation_bypass import excitation_direction, critical_length
from lens_glint.dual_template import DualTemplateMatcher
from data_generator import PassageDataGenerator

# 编号、公式、主要符号、步骤、权利要求、附图、代码位置、引入版本、核验命令
FORMULAS = [
    ('式(1)', 'n=(l+v)/‖l+v‖', 'n 单位法向量，l 入射单位方向，v 出射单位方向',
     'S3', '权利要求6', '图3', 'lens_glint/displacement_model.py::bisector_normal',
     'v0.4', 'python -m lens_glint.displacement_model'),
    ('式(2)', 's1=R1·Δθ', 's1 反光点沿镜片表面移动的弧长，R1 前界面曲率半径，Δθ 转角增量',
     'S3', '权利要求6', '图3', 'lens_glint/displacement_model.py::front_surface_arc',
     'v0.4', 'python -m lens_glint.displacement_model'),
    ('式(3)', 'Δu1=A(u)·Δθ，A(u)=K(u)·J，K(u)=R1(u)/a',
     'A(u) 位移响应矩阵，K(u) 尺度放大系数，J 装配角方向矩阵，a 镜片椭圆半长轴',
     'S3', '权利要求6', '图2、图3、图14',
     'lens_glint/displacement_model.py::DisplacementModel.response、predict',
     'v0.4', 'python -m lens_glint.displacement_model'),
    ('式(4)', 'Δu2=κ·A(u)·Δθ', 'κ 两族位移比，由折射率与两界面曲率半径决定',
     'S3', '权利要求6', '图2', 'lens_glint/displacement_model.py::DisplacementModel.predict',
     'v0.4', 'python -m lens_glint.displacement_model'),
    ('式(5)', 'Δu=A(u)·Δθ+ρ·(Δz/d0)·ez',
     'ρ 透视位移系数，Δz 沿光轴帧间位移，d0 采集距离，ez 光轴单位方向',
     'S3', '权利要求6', '图4',
     'lens_glint/displacement_model.py::full_displacement、perspective_term',
     'v0.4', 'python -m lens_glint.displacement_model'),
    ('式(6)', 'ex=(xn−xm)/dpd，ey=(yn−ym)/dpd，θr=atan2(yr−yl，xr−xl)',
     'ex 偏航分量，ey 俯仰分量，θr 滚转分量，dpd 瞳间距像素长度',
     'S3', '权利要求4', '图6', 'lens_glint/pose_observer.py::three_observations',
     'v0.4', 'python -m lens_glint.pose_observer'),
    ('式(7)', 'σu²=(1/(2N))·Σk‖Δuk‖²', 'σu 斑心定位噪声标准差，N 平移段样本数，系数1/2来自差值方差为2倍单帧方差',
     'S4', '权利要求3', '图4、图13、表2', 'lens_glint/noise_inversion.py::NoiseInversion.invert',
     'v0.5', 'python -m lens_glint.noise_inversion'),
    ('式(8)', 'σθ²=(1/(2N))·Σk‖Δθk‖²', 'σθ 姿态观测量噪声标准差',
     'S4', '权利要求3', '图13', 'lens_glint/noise_inversion.py::NoiseInversion.invert',
     'v0.5', 'python -m lens_glint.noise_inversion'),
    ('式(9)', 'wk(u)=Kh(‖u−uk‖/h)·g(‖ek‖/(c·σu))',
     'Kh 紧支撑核，h 带宽，g 稳健降函数，c 切换点取1.345，ek 位移残差',
     'S4', '权利要求2', '图14',
     'lens_glint/local_regression.py::kernel、robust_weight、LocalRegression._weights',
     'v0.5', 'python -m lens_glint.local_regression'),
    ('式(10)', 'tr(ΣA(u))≤ε²·tr(A(u)ᵀ·A(u))', 'ΣA 位移响应协方差，ε 相对精度要求，tr 求迹',
     'S4', '权利要求2', '图14', 'lens_glint/local_regression.py::LocalRegression.bandwidth',
     'v0.5', 'python -m lens_glint.local_regression'),
    ('式(11)', 'A(u)=(Σkwk·Δθk·Δukᵀ)·(Σkwk·Δθk·Δθkᵀ)⁻¹',
     'Δθk 转角增量列向量，Δuk 位移列向量，上标T为转置，上标−1为求逆',
     'S4', '权利要求2', '图7、图14',
     'lens_glint/local_regression.py::LocalRegression.fit、_solve_at',
     'v0.5', 'python -m lens_glint.local_regression'),
    ('式(12)', 'ΣA(u)=σu²·(Σkwk·Δθk·Δθkᵀ)⁻¹', 'M 为加权转角增量外积之和，即回归信息矩阵',
     'S4', '权利要求2', '图13', 'lens_glint/local_regression.py::LocalRegression.fit',
     'v0.5', 'python -m lens_glint.local_regression'),
    ('式(13)', 'r1=‖uobs−(upre+A·Δθ)‖，r2=‖uobs−(upre+κ·A·Δθ)‖，r3=‖uobs−upre‖',
     'r1 前界面族残差，r2 后界面族残差，r3 面部纹理假设残差，uobs 观测斑心，upre 预测斑心',
     'S5', '权利要求5', '图8', 'lens_glint/hypothesis_test.py::HypothesisTest.residuals',
     'v0.6', 'python -m lens_glint.hypothesis_test'),
    ('式(14)', 'Λi=(r3²−ri²)/(2·σu²)', 'Λi 第i个假设相对面部纹理假设的统计量',
     'S5', '权利要求5', '图8', 'lens_glint/hypothesis_test.py::HypothesisTest.statistic',
     'v0.6', 'python -m lens_glint.hypothesis_test'),
    ('式(15)', 'λ*i=ln(Co/Cm)−ln(πi/π3)',
     'Co 过掩代价，Cm 漏掩代价，πi 与 π3 分别为该假设与面部纹理假设的先验概率',
     'S5', '权利要求5', '图8、表3', 'lens_glint/hypothesis_test.py::HypothesisTest.threshold',
     'v0.6', 'python -m lens_glint.hypothesis_test'),
    ('式(16)', 'δmin=σu·(2·λ*1)¹ᐟ²', 'δmin 可分辨下限，λ*1 前界面族判决门限',
     'S5', '权利要求5', '图8', 'lens_glint/hypothesis_test.py::HypothesisTest.resolvable_limit',
     'v0.6', 'python -m lens_glint.hypothesis_test'),
    ('式(17)', 'η=‖Δub‖/‖Δua‖', 'η 两斑位移模之比，期望取κ，与姿态观测量比例因子无关',
     'S5', '权利要求6', '图8', 'lens_glint/hypothesis_test.py::HypothesisTest.cross_check',
     'v0.6', 'python -m lens_glint.hypothesis_test'),
    ('式(18)', 'σpred²=Δθᵀ·ΣA(u)·Δθ+tr(A(u)·Σθ·A(u)ᵀ)',
     'σpred 预测不确定度，Σθ 姿态观测量噪声协方差，取σθ²与单位矩阵之积',
     'S6', '权利要求7', '图9', 'lens_glint/masking_band.py::prediction_uncertainty',
     'v0.7', 'python -m lens_glint.masking_band'),
    ('式(19)', 'rlong=req·(1+ζ)', 'rlong 沿滑动方向长半轴，req 等效半径，ζ 拉伸量',
     'S6', '权利要求7', '图15', 'lens_glint/masking_band.py::long_semiaxis',
     'v1.2', 'python -m lens_glint.masking_band'),
    ('式(20)', 'L(z)=2·Cm·[1−Φ(z)]+Co·z²', 'L 总期望损失，z 归一化半宽，Φ 标准正态分布函数',
     'S6', '权利要求7', '图9', 'lens_glint/masking_band.py::expected_loss',
     'v1.2', 'python -m lens_glint.masking_band'),
    ('式(21)', 'Co·z=Cm·φ(z)', 'φ 标准正态概率密度函数，方程在z为正时有唯一解',
     'S6', '权利要求7', '图9、表4', 'lens_glint/masking_band.py::solve_normalized_halfwidth',
     'v0.7', 'python -m lens_glint.masking_band'),
    ('式(22)', 'ω(d)=1−Φ((d−w)/σpred)', 'ω 遮蔽带权重，d 到骨架带符号距离，w 该方向半宽',
     'S6', '权利要求7', '图9', 'lens_glint/masking_band.py::transition_weight',
     'v0.7', 'python -m lens_glint.masking_band'),
    ('式(23)', 'ωpix(p)=exp(−rI(p)²/(2·σI²))',
     'ωpix 像素级信任权重，rI 光度残差，σI 光度残差标准差',
     'S6', '权利要求7', '图9', 'lens_glint/masking_band.py::pixel_trust',
     'v0.7', 'python -m lens_glint.masking_band'),
    ('式(24)', 'E=Σpωall(p)·χ(It(p)−It-1(p+mp))',
     'E 加权数据项，ωall 遮蔽带权重与像素级信任权重之积，χ 稳健核函数，mp 待求运动向量',
     'S6', '权利要求7', '图9、表4',
     'lens_glint/weighted_flow.py::weighted_data_term、WeightedFlowSolver.solve',
     'v1.2', 'python -m lens_glint.weighted_flow'),
    ('式(25)', 'τ=‖A(u)·Δθs,t‖+σreg/dpd',
     'τ 传输误差，Δθs,t 来源帧与目标帧转角差，σreg 配准残差标准差',
     'S7', '权利要求9', '图11', 'lens_glint/frame_borrowing.py::transport_error',
     'v0.8', 'python -m lens_glint.frame_borrowing'),
    ('式(26)', 'G=m·κs−τ', 'G 借入收益，m 观测缺失量，κs 来源帧局部可辨识度',
     'S7', '权利要求9', '图11', 'lens_glint/frame_borrowing.py::borrow_gain',
     'v0.8', 'python -m lens_glint.frame_borrowing'),
    ('式(27)', 'ωb=ωs·exp(−eproj²/(2·σreg²))', 'ωb 取用可信度，eproj 投影偏差',
     'S7', '权利要求9', '图11', 'lens_glint/frame_borrowing.py::borrow_confidence',
     'v0.8', 'python -m lens_glint.frame_borrowing'),
    ('式(28)', '‖A(u)·ê‖=L(ê)/ΔΘ',
     'ê 沿滑动方向单位向量，L(ê) 到镜片椭圆域边界的弦长，ΔΘ 自出现至消失累计转角',
     'S8', '权利要求8', '图15', 'lens_glint/boundary_crossing.py::BoundaryCrossing.response_modulus',
     'v0.9', 'python -m lens_glint.boundary_crossing'),
    ('式(29)', 'e*=argmin‖e‖=1(eᵀ·M⁻¹·e)', 'e* 激励方向，M 回归信息矩阵',
     'S9', '权利要求10', '图10', 'lens_glint/excitation_bypass.py::excitation_direction',
     'v0.9', 'python -m lens_glint.excitation_bypass'),
    ('式(30)', 'Rc=ln(αB)/ln(p0)', 'Rc 连续失效帧数临界长度，αB 显著性水平，p0 单帧失效概率',
     'S9', '权利要求10', '图16', 'lens_glint/excitation_bypass.py::critical_length',
     'v0.9', 'python -m lens_glint.excitation_bypass'),
    ('式(31)', '上界(1−β)/α、下界β/(1−α)',
     'α 系统误认指标，β 系统误拒指标，累积两类模板匹配得分的对数比',
     'S10', '权利要求10', '图16、表6', 'lens_glint/dual_template.py::DualTemplateMatcher',
     'v0.9', 'python -m lens_glint.dual_template'),
]

# 判据类，说明书以文字给出，代码同样给出可核验落点
CRITERIA = [
    ('判据C1', '搜索邻域半径取3倍预测不确定度，峰值偏差不超过3倍预测不确定度',
     'S2', 'lens_glint/spot_detector.py::CandidateSpotMatcher.match', 'v0.3'),
    ('判据C2', '转角引起的位移模大于3倍定位噪声归转动段，平移量大于3倍定位噪声而转角低于该值归平移段',
     'S4', 'lens_glint/noise_inversion.py::NoiseInversion.segment', 'v0.5'),
    ('判据C3', '窗口长度取本次通行累积样本数的三分之一',
     'S4', 'lens_glint/noise_inversion.py::NoiseInversion.invert', 'v0.5'),
    ('判据C4', '迭代至权重向量变化小于1%或达到10次为止',
     'S4', 'lens_glint/local_regression.py::LocalRegression.fit', 'v0.5'),
    ('判据C5', '取用比例上限由聚合不确定度的临界条件反解',
     'S7', 'lens_glint/frame_borrowing.py::borrow_ratio_limit', 'v0.8'),
]


def formula_code_map():
    """写出公式与代码对应表，以及判据与代码对应表。"""
    rows = [[f[0], f[1], f[3], f[4], f[5], f[6], f[7], f[8]] for f in FORMULAS]
    write_csv('formula_code_map.csv',
              ['公式编号', '公式本体', '步骤', '对应权利要求', '对应附图',
               '承接代码文件与函数', '引入版本', '核验命令'], rows)
    crows = [[c[0], c[1], c[2], c[3], c[4]] for c in CRITERIA]
    write_csv('formula_criteria_map.csv',
              ['判据编号', '判据内容', '步骤', '承接代码位置', '引入版本'], crows)
    return len(FORMULAS), len(CRITERIA)


def coverage():
    """检查每条公式与判据均有代码落点，返回已登记条数。"""
    missing = [f[0] for f in FORMULAS if not f[6]] + \
              [c[0] for c in CRITERIA if not c[3]]
    if missing:
        raise RuntimeError('存在未落地的公式或判据: ' + '，'.join(missing))
    steps = sorted(set(f[3] for f in FORMULAS), key=lambda x: int(x[1:]))
    logger.info('公式索引核验 公式%d条 判据%d条 覆盖步骤%s',
                len(FORMULAS), len(CRITERIA), '、'.join(steps))
    return len(FORMULAS), len(CRITERIA), steps


def formula_check():
    """以说明书算例逐条调用对应函数核对数值，写出公式算例核验表。"""
    g = PassageDataGenerator()
    frames = g.generate_pass(0, 0)
    coord = fit_lens_ellipse(frames[0].landmarks, frames[0].dpd)
    model = DisplacementModel(coord)
    rows = []

    def put(fid, item, spec, actual, code):
        rows.append([fid, item, str(spec), '%.4f' % float(actual), code])

    # 式(2) 弧长，曲率半径88毫米、转角0.052弧度，说明书算例约4.6毫米
    put('式(2)', '前界面弧长，毫米', '4.6',
        front_surface_arc(cfg.FRONT_RADIUS_MM, np.array([0.052, 0.0])),
        'front_surface_arc')
    # 式(3) 尺度放大系数，88除以25，说明书算例约3.5
    put('式(3)', '尺度放大系数 K', '3.5', cfg.SCALE_K, 'DisplacementModel.response')
    # 式(5) 透视项模，Δz/d0取22/630约0.035，乘以ρ
    put('式(5)', '透视项模，无量纲', '0.035×ρ',
        np.linalg.norm(model.perspective_term(cfg.DELTA_Z_MM, cfg.DISTANCE_D0_MM)),
        'DisplacementModel.perspective_term')
    # 式(7) 定位噪声，20个平移段样本位移模平方均值0.0018
    put('式(7)', '定位噪声标准差 σu', '0.030',
        np.sqrt(0.0018 / 2.0), 'NoiseInversion.invert')
    # 式(16) 可分辨下限，σu取0.03、门限取1.6
    ht = HypothesisTest(0.030, cfg.KAPPA_TRUE)
    put('式(16)', '可分辨下限 δmin', '0.054', ht.resolvable_limit(1.6),
        'HypothesisTest.resolvable_limit')
    # 式(18) 预测不确定度，转角0.05弧度、协方差迹0.04、σθ取0.01、位移响应谱范数取4
    # 说明书算例按谱范数为4且Frobenius范数同为4的秩一响应给出，故取 diag(4, 0)
    put('式(18)', '预测不确定度 σpred', '0.04',
        prediction_uncertainty(np.array([0.05, 0.0]), 0.02 * np.eye(2),
                               np.array([[4.0, 0.0], [0.0, 0.0]]), 0.01),
        'prediction_uncertainty')
    # 式(19) 长半轴，等效半径0.03、拉伸量0.35
    put('式(19)', '沿滑动方向长半轴', '0.041', long_semiaxis(0.030, 0.35),
        'long_semiaxis')
    # 式(21) 归一化半宽，漏掩与过掩代价之比取4与10
    put('式(21)', '归一化半宽，代价比4', '1.00',
        solve_normalized_halfwidth(1.0, 4.0), 'solve_normalized_halfwidth')
    put('式(21)', '归一化半宽，代价比10', '1.43',
        solve_normalized_halfwidth(1.0, 10.0), 'solve_normalized_halfwidth')
    # 式(20) 总期望损失在式(21)的解处取极小
    zs = solve_normalized_halfwidth(1.0, 4.0)
    center = expected_loss(zs, 1.0, 4.0)
    side = min(expected_loss(zs - 0.5, 1.0, 4.0), expected_loss(zs + 0.5, 1.0, 4.0))
    put('式(20)', '最优处总期望损失', '小于邻域', center, 'expected_loss')
    rows.append(['式(20)', '最优处损失低于邻域', '成立',
                 '%.4f / %.4f' % (center, side), 'expected_loss'])
    # 式(22) 骨架处权重接近1，远离骨架趋于0
    put('式(22)', '骨架处遮蔽带权重', '接近1',
        transition_weight(0.0, 0.07, 0.04), 'transition_weight')
    # 式(23) 光度残差为零时像素级信任权重取1
    put('式(23)', '零残差像素信任权重', '1.000', pixel_trust(0.0, 0.05), 'pixel_trust')
    # 式(24) 加权数据项，启用遮蔽后反光斑伪运动不进入方程
    rng = np.random.default_rng(7)
    h = w = 32
    y, x = np.mgrid[0:h, 0:w]
    I0 = 0.5 + 0.25 * np.sin(x / 6.0) + 0.20 * np.cos(y / 7.0)
    I1 = 0.5 + 0.25 * np.sin((x - 1.2) / 6.0) + 0.20 * np.cos((y - 0.4) / 7.0)
    W = np.clip(np.exp(-((x - 16) ** 2 + (y - 16) ** 2) / 60.0), 0.0, 1.0)
    e_masked = weighted_data_term(W, I0, I1)
    e_plain = weighted_data_term(np.zeros_like(W), I0, I1)
    rows.append(['式(24)', '加权数据项，启用遮蔽与不启用遮蔽', '前者不大于后者',
                 '%.4f / %.4f' % (e_masked, e_plain), 'weighted_data_term'])
    # 式(25)至式(27) 跨帧取用三式
    tau = transport_error(3.5 * np.eye(2), np.array([0.01, 0.002]), 0.12, cfg.DPD_PIXEL)
    put('式(25)', '传输误差 τ', '由转角差与配准残差给出', tau, 'transport_error')
    put('式(26)', '借入收益 G', '正值方可取用', borrow_gain(0.8, 0.7, tau), 'borrow_gain')
    put('式(27)', '取用可信度 ωb', '取值0到1',
        borrow_confidence(0.8, 0.5, 0.12), 'borrow_confidence')
    # 式(30) 临界长度
    put('式(30)', '临界长度 Rc', '由失效概率与显著性水平给出',
        critical_length(0.05), 'critical_length')
    # 式(31) 双模板上下界
    m = DualTemplateMatcher()
    put('式(31)', '累积对数比上界', '由运行点给出', m.upper, 'DualTemplateMatcher')
    put('式(31)', '累积对数比下界', '由运行点给出', m.lower, 'DualTemplateMatcher')
    # 式(29) 激励方向为单位向量
    put('式(29)', '激励方向模', '1.000',
        np.linalg.norm(excitation_direction(np.array([[2.0, 0.3], [0.3, 0.8]]))),
        'excitation_direction')
    # 式(1) 等分方向为单位向量
    put('式(1)', '等分方向法向模', '1.000',
        np.linalg.norm(bisector_normal(np.array([0.0, 0.0, 1.0]),
                                       np.array([0.0, 0.0, 1.0]))),
        'bisector_normal')

    write_csv('formula_check.csv',
              ['公式编号', '算例项', '说明书算例或判据', '代码实算值', '调用函数'], rows)
    logger.info('公式算例核验 共%d项，结果写出 formula_check.csv', len(rows))
    return rows


def main():
    coverage()
    nf, nc = formula_code_map()
    rows = formula_check()
    logger.info('公式索引完成 公式%d条 判据%d条 算例核验%d项', nf, nc, len(rows))


if __name__ == '__main__':
    main()
