# -*- coding: utf-8 -*-
"""公开数据资源接入与运行验证。

包初始化时把主工程目录挂载到模块搜索路径，使接入适配器可复用
data_generator.py 的 Frame 与 Spot 数据结构，以及 pipeline.py 的完整流水线。
引入版本 v1.1，任务 T-12。
"""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.path.normpath(os.path.join(BASE, '..', '核心代码 lens_glint_motion'))
if not os.path.isdir(CORE):
    CORE = BASE
if CORE not in sys.path:
    sys.path.insert(0, CORE)
