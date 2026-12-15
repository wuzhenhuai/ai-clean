# -*- coding: utf-8 -*-
"""步骤S10，注册侧双模板处理。

为同一用户分别维护带镜注册特征与不带镜注册特征，两类特征各自取自实拍帧，不作合成。
比对时按两类模板的匹配得分逐帧累积对数比，越过上下界时采用对应模板并终止累积。
本模块实现式(31)上界(1−β)/α与下界β/(1−α)。
对应权利要求10，图16、表6。
引入版本 v0.9，对应研发电子日志 2026年10月26日，任务 T-09。
"""
import numpy as np
import config as cfg
from utils import logger


class DualTemplateMatcher:
    """式(31) 比对决策单元，累积两类模板匹配得分的对数比并以上下界终止。"""

    def __init__(self, alpha=None, beta=None):
        self.alpha = alpha or cfg.FMR_ALPHA
        self.beta = beta or cfg.FNMR_BETA
        self.upper = (1.0 - self.beta) / self.alpha
        self.lower = self.beta / (1.0 - self.alpha)
        self.accum = 0.0
        self.decision = None

    def accumulate(self, score_glasses, score_plain):
        """式(31) 逐帧累积两类模板匹配得分的对数比。"""
        ratio = (score_glasses + 1e-6) / (score_plain + 1e-6)
        self.accum += float(np.log(ratio))
        if self.accum > self.upper:
            self.decision = '带镜模板'
        elif self.accum < self.lower:
            self.decision = '不带镜模板'
        return self.accum

    def finalize(self):
        """帧序列结束时按累积值的符号取值。"""
        if self.decision is None:
            self.decision = '带镜模板' if self.accum > 0 else '不带镜模板'
        logger.info('双模板累积对数比%.4f 上界%.2f 下界%.4f 采用%s',
                    self.accum, self.upper, self.lower, self.decision)
        return self.decision


if __name__ == '__main__':
    m = DualTemplateMatcher()
    for i in range(10):
        m.accumulate(0.86, 0.71)
    logger.info('自测 采用模板%s', m.finalize())
