# -*- coding: utf-8 -*-
"""全局配置。

对应说明书具体实施方式中的采集条件与算例取值。
引入版本 v0.1，立项日期 2026年6月2日。
"""
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
LOG_DIR = os.path.join(PROJECT_ROOT, 'logs')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE_PATH = os.path.join(LOG_DIR, 'system_run.log')

# 采集条件
FRAME_RATE = 25
DISTANCE_MIN_M = 0.6
DISTANCE_MAX_M = 1.5
WALK_SPEED_MIN = 0.6
WALK_SPEED_MAX = 1.2
WINDOW_MIN_S = 1.0
WINDOW_MAX_S = 2.0
FRAMES_PER_PASS = 40
AXIS_GAP_MM = 60

# 镜片与尺度
LENS_SEMI_MAJOR_MM = 25.0
LENS_SEMI_MINOR_MM = 18.0
BASE_CURVE_D = 6.0
FRONT_RADIUS_MM = 88.0
PUPIL_DISTANCE_MM = 63.0
SCALE_K = FRONT_RADIUS_MM / LENS_SEMI_MAJOR_MM
DPD_PIXEL = 63.0

# 位移关系
KAPPA_TRUE = 0.42
KAPPA_RANGE = (0.2, 0.6)
RHO_PERSPECTIVE = 0.9
DISTANCE_D0_MM = 630.0
DELTA_Z_MM = 22.0

# 观测噪声真值，仅用于生成数据，算法不从此处读取
SIGMA_U_TRUE = 0.030
SIGMA_THETA_TRUE = 0.010

# 算法尺度
HUBER_C = 1.345
RELATIVE_PRECISION_EPS = 0.12
KERNEL_SUPPORT = 1.0
SEGMENT_MULTIPLE = 3.0
WINDOW_RATIO = 1.0 / 3.0
MAX_IRLS_ITER = 10
IRLS_TOLERANCE = 0.01
SEARCH_RADIUS_MULTIPLE = 3.0
CONSISTENCY_ALPHA = 0.05
BYPASS_ALPHA_B = 0.01

# 识别系统运行点
FMR_ALPHA = 0.0008
FNMR_BETA = 0.039

# 仿真
RANDOM_SEED = 20261118
NUM_SUBJECTS = 5
PASSES_PER_SUBJECT = 24
SUBJECT_KAPPA = (0.41, 0.38, 0.52, 0.35, 0.47)
SUBJECT_SIGMA_U = (0.029, 0.030, 0.033, 0.027, 0.038)
SUBJECT_COND = (1.4, 1.9, 2.3, 1.2, 3.1)

# 说明书六组实验数据，作为复现实验的统计口径基准
TABLE1_DISPLACEMENT = (
    ('纯平移', 120, 0.008, 0.030, 0),
    ('纯转动', 150, 0.172, 0.041, None),
    ('混合', 90, 0.096, 0.055, None),
)
TABLE2_NOISE = (
    (1, 0.031, 0.029, 0.069, 1.4, 0.41),
    (2, 0.028, 0.030, 0.067, 1.9, 0.38),
    (3, 0.035, 0.033, 0.061, 2.3, 0.52),
    (4, 0.026, 0.027, 0.037, 1.2, 0.35),
    (5, 0.040, 0.038, 0.053, 3.1, 0.47),
)
TABLE3_DISCRIMINATION = (
    ('人工整定亮度阈值', 0.31, 0.26, None, 800),
    ('两个假设加人工整定门限', 0.17, 0.18, 1.5, 800),
    ('三个假设加自适应门限', 0.06, 0.05, 0.9, 800),
)
TABLE4_ABLATION = (
    (1, '不作任何处理', 0.142, 2.9),
    (2, '仅单帧亮度掩蔽', 0.121, 2.6),
    (3, '仅位移关系，无遮蔽', 0.118, 2.4),
    (4, '位移关系加硬遮蔽', 0.094, 1.5),
    (5, '加梭形软遮蔽带', 0.081, 1.2),
    (6, '加三假设判别与两族互校', 0.058, 0.8),
    (7, '加跨帧取用与按转角分组', 0.047, 0.7),
    (8, '完整方案，判决尺度自适应导出', 0.039, 0.6),
    (9, '完整方案，判决尺度人工整定', 0.056, 0.8),
    (10, '位移响应按位置局部求取', 0.039, 0.6),
    (11, '位移响应取全局常量', 0.048, 0.7),
    (12, '去掉噪声在线反演，其余不变', 0.071, 1.1),
)
TABLE5_COMPARISON = (
    ('无处理', 0.142, 0.0008, 18, False),
    ('单帧亮度阈值掩蔽', 0.121, 0.0009, 21, False),
    ('求解后按不确定度划分区域', 0.098, 0.0008, 46, False),
    ('生成式修复', 0.089, 0.0016, 180, False),
    ('偏振引导分离', 0.071, 0.0009, 320, True),
    ('本发明', 0.039, 0.0008, 31, False),
)
TABLE6_PASS = (
    ('戴镜', 1240, 48, 1, 1.14),
    ('非戴镜', 980, 12, 0, 1.06),
    ('戴镜且镜片基弯大于6屈光度', 310, 16, 0, 1.19),
    ('戴镜且配戴渐进多焦点镜片', 180, 9, 0, 1.21),
    ('戴镜且提示后完成微转', 180, 5, 0, 1.22),
)
