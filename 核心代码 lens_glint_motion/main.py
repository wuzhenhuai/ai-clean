# -*- coding: utf-8 -*-
"""项目主函数，负责协调数据获取、系统运行和结果可视化。

完整复现流程含公式索引核验、消融实验与汇总输出，执行 python reproduce.py。
公式索引与代码落点对应表由 python -m formula_index 单独输出。
引入版本 v0.1，v1.0 改为三阶段编排，v1.2 补入公式索引说明。
"""
import time
from utils import logger, update_progress
from reproduce import step_data, step_pipeline, step_visualization


def main():
    try:
        start = time.time()
        logger.info('=' * 60)
        logger.info('镜片反光斑位移现场求取的通道通行人脸识别系统 v1.2.0')
        logger.info('=' * 60)

        logger.info('阶段 1/3 正在获取系统所需的输入数据')
        gen, samples, stats = step_data()
        logger.info('数据获取完成，共%d帧，%d个帧对样本', len(gen.frames), len(samples))
        update_progress(1, 3, start, '数据获取')

        logger.info('阶段 2/3 正在启动系统主处理流程')
        summaries = step_pipeline(gen)
        logger.info('系统主流程运行完成，处理%d次通行', len(summaries))
        update_progress(2, 3, start, '主处理流程')

        logger.info('阶段 3/3 正在根据运行结果生成可视化图表')
        nfig = step_visualization()
        update_progress(3, 3, start, '可视化')

        logger.info('项目所有任务执行完毕，共生成%d张图表', nfig)
        logger.info('结果表位于 data 目录，电子日志位于 logs 目录')
        logger.info('完整复现流程执行 python reproduce.py')
    except Exception as e:
        logger.error('程序运行过程中发生错误: %s', e, exc_info=True)
        print('\n错误: {}'.format(e))
        print('请检查 logs/system_run.log 获取详细错误信息。')


if __name__ == '__main__':
    main()
