# -*- coding: utf-8 -*-
"""公开数据资源登记。

登记可公开获取的眼镜反光、镜片分割、多光斑跟踪与戴镜人脸评测数据集，
给出出处、许可与获取状态、规模、标注字段以及与本申请步骤的对应关系。
本模块只登记元信息与字段映射，不内置任何第三方原始图像或标注文件。

引入版本 v1.1，对应研发电子日志 2026年12月15日，任务 T-12 公开数据接入验证。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Dataset:
    """一条公开数据资源的登记项。"""
    code: str
    name: str
    source: str
    license_note: str
    scale: str
    fields: str
    steps: str
    usage: str


DATASETS = (
    Dataset(
        'DS-1', 'MeGlass 戴镜人脸评测集',
        'github.com/cleardusk/MeGlass',
        '仓库公开，数据许可需在仓库确认，接入前须核验收取条件',
        '同身份戴镜与非戴镜人脸评测集',
        '身份编号、戴镜状态、人脸图像与关键点、比对协议',
        'S1、S10、表6',
        '注册侧双模板与戴镜分组统计的评测协议参照',
    ),
    Dataset(
        'DS-2', 'OcuBench 眼镜反光去除基准',
        'github.com/NTU-AI4X/OcuFlow',
        '代码与数据发布中，接入前须确认发布状态与许可',
        '10280 合成对、732 伪对、458 真实测试图',
        '反光图与干净图成对、反光区域掩膜、测试划分',
        'S2、S6、表3',
        '候选斑提取与遮蔽带权重图的对照基准',
    ),
    Dataset(
        'DS-3', 'pbfg 眩光与眩光斑数据集',
        'github.com/cgskku/pbfg',
        'CC BY-NC-SA 4.0，非商业许可，仅作方法参照',
        '2600 眩光数据、4000 眩光斑数据',
        '物理模型生成参数、眩光与光斑标注',
        'S2、S6',
        '亮斑二阶矩与遮蔽带代价取值的参照',
    ),
    Dataset(
        'DS-4', 'nighteyes 夜间多光斑数据集',
        'github.com/vbmaq/nighteyes',
        'CC BY-NC 4.0，非商业许可，仅作方法参照',
        '夜间多光斑图像与身份保持对应标注',
        '光斑中心、星座匹配标签、帧间身份标签',
        'S2、S5、图9',
        '单峰与位置一致判据、帧间身份保持的参照',
    ),
    Dataset(
        'DS-5', 'glasses-detector 镜片分割标注',
        'github.com/mantasu/glasses-detector',
        'MIT',
        '眼镜分类、检测与镜片阴影分割数据',
        'lenses、shadows 分割掩膜、镜框位置',
        'S1、图5',
        '镜片椭圆域与佩戴判定的前级参照',
    ),
    Dataset(
        'DS-6', 'CelebA 人脸属性标注',
        'mmlab.ie.cuhk.edu.hk/projects/CelebA.html',
        '研究用途，非商业，接入前须确认使用条款',
        '202599 张人脸图像、40 项属性，含 Eyeglasses 属性',
        '人脸框、五点关键点、眼镜属性标签',
        'S1、表6',
        '戴镜与非戴镜分组统计口径的参照',
    ),
)

# 公开数据集标注字段到本方案输入的映射
FIELD_MAP = (
    ('人脸框与五点关键点、瞳间距', 'S1', '规整坐标系基准点与尺度', 'geometry.py、data_generator.py'),
    ('镜片域掩膜 lenses、shadows', 'S1', '镜片椭圆域与佩戴判定', 'geometry.py'),
    ('反光热点、glare mask、光斑中心', 'S2', '候选斑二阶矩模板与斑心', 'spot_detector.py'),
    ('帧序列与帧间身份标签', 'S2、S5', '单峰与位置一致判据、归属判别', 'spot_detector.py、hypothesis_test.py'),
    ('关键点帧间变化或头部姿态', 'S3', '三路归一化姿态观测量', 'pose_observer.py、displacement_model.py'),
    ('连续帧对与运动类型标注', 'S4', '分段判据与噪声在线反演', 'noise_inversion.py'),
    ('成对反光图与干净图', 'S6、S7', '遮蔽带权重对照、真实观测像素取用', 'masking_band.py、frame_borrowing.py'),
    ('同身份戴镜与非戴镜特征', 'S10', '注册侧双模板匹配得分对数比', 'dual_template.py'),
    ('身份标签与人工复核标注', '表3、表6', '判别样本集与端到端分组统计', 'ablation.py、dual_template.py'),
)


def summary():
    """给出登记条目数与其中许可明确可商用的条目数。"""
    usable = [d for d in DATASETS if '非商业' not in d.license_note]
    return {'total': len(DATASETS), 'noncommercial': len(DATASETS) - len(usable),
            'usable': len(usable)}


if __name__ == '__main__':
    for d in DATASETS:
        print('%s %s | %s | %s' % (d.code, d.name, d.license_note, d.steps))
    print('登记条目', summary()['total'], '，其中非商业许可', summary()['noncommercial'])
