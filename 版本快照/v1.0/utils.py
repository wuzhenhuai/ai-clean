# -*- coding: utf-8 -*-
"""通用工具。

日志、进度显示、正态分布函数与矩阵辅助。
引入版本 v0.1，对应研发电子日志 2026年7月6日。
"""
import logging
import math
import time
import csv
import os
import numpy as np
from config import LOG_FILE_PATH, DATA_DIR

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('lens_glint_motion')
logger.setLevel(logging.INFO)
if not logger.handlers:
    _fh = logging.FileHandler(LOG_FILE_PATH, mode='w', encoding='utf-8')
    _fh.setFormatter(formatter)
    _ch = logging.StreamHandler()
    _ch.setFormatter(formatter)
    logger.addHandler(_fh)
    logger.addHandler(_ch)


def update_progress(current, total, start_time, module_name='整体进度'):
    """控制台进度显示。"""
    progress = current / max(total, 1)
    filled = int(30 * progress)
    bar = '█' * filled + '-' * (30 - filled)
    elapsed = time.time() - start_time
    print('\r[{}] 进度: |{}| {:.1%} ({}/{})'.format(
        module_name, bar, progress, current, total), end='', flush=True)
    if progress >= 1.0:
        print()


def norm_pdf(x):
    """标准正态概率密度函数。"""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def norm_cdf(x):
    """标准正态分布函数，以误差函数实现，不依赖 scipy。"""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def safe_inv(mat, eps=1e-9):
    """带岭正则的矩阵求逆，避免样本覆盖不足时病态。"""
    m = np.asarray(mat, dtype=float)
    return np.linalg.inv(m + eps * np.eye(m.shape[0]))


def symmetric_inverse_sqrt(mat):
    """对称矩阵逆平方根，用于协方差传播。"""
    w, v = np.linalg.eigh(np.asarray(mat, dtype=float))
    w = np.maximum(w, 1e-12)
    return v @ np.diag(1.0 / np.sqrt(w)) @ v.T


def unit_vector(vec):
    """单位化向量。"""
    v = np.asarray(vec, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.array([1.0, 0.0])
    return v / n


def write_csv(name, header, rows):
    """把结果表写入 data 目录，返回绝对路径。"""
    path = os.path.join(DATA_DIR, name)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    logger.info('已写出结果表: %s', name)
    return path


def weighted_mean(values, weights):
    """加权均值。"""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if w.sum() < 1e-12:
        return float(v.mean())
    return float(np.dot(v, w) / w.sum())
