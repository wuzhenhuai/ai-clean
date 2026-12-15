# -*- coding: utf-8 -*-
"""工程主入口。

v0.1 阶段完成数据生成与分段统计，验证采集条件与分段判据可复现。
后续版本在此入口逐步接入各算法模块，v1.0 改为完整流水线编排。
引入版本 v0.1，对应研发电子日志 2026年7月6日。
"""
from data_generator import PassageDataGenerator
from utils import logger, update_progress, write_csv
import config as cfg
import numpy as np
import time


def segment_statistics(samples):
    """按运动类型统计规整坐标位移模，对应说明书表1口径。"""
    out = []
    for seg, label in (('translation', '纯平移'),
                       ('rotation', '纯转动'),
                       ('mixed', '混合')):
        vals = [np.linalg.norm(s['du']) for s in samples if s['segment'] == seg]
        if not vals:
            continue
        out.append([label, len(vals),
                    round(float(np.mean(vals)), 4),
                    round(float(np.std(vals)), 4),
                    0 if seg == 'translation' else '位移响应乘转角增量'])
        logger.info('%s段 样本%d 位移模均值%.4f 标准差%.4f',
                    label, len(vals), np.mean(vals), np.std(vals))
    return out


def main():
    start = time.time()
    logger.info('=' * 60)
    logger.info('镜片反光斑位移现场求取的通道通行人脸识别系统 版本 v0.1')
    logger.info('=' * 60)
    gen = PassageDataGenerator()
    samples = gen.generate_all()
    logger.info('阶段 1/2 分段统计')
    rows = segment_statistics(samples)
    write_csv('table1_segment_statistics.csv',
              ['运动类型', '样本帧对数', '规整位移模均值', '规整位移模标准差', '理论值'], rows)
    update_progress(2, 2, start, 'v0.1')
    logger.info('v0.1 执行完毕，结果位于 data 目录，日志位于 logs 目录')


if __name__ == '__main__':
    main()
