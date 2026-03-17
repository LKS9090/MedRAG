# -*- coding: utf-8 -*-
import os

import logging


def dm01():
    # 配置基本的日志设置
    logging.basicConfig(level=logging.INFO)

    # 获取日志记录器
    logger = logging.getLogger("Example1")  # 日志记录器名称

    # 记录不同级别的日志
    logger.debug("这是调试信息，通常用于开发")
    logger.info("程序运行正常")
    logger.warning("注意，可能有小问题")
    logger.error("发生错误")
    logger.critical("严重错误，程序可能崩溃")


def dm02():
    # 配置日志格式
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    """    
    占位符	        含义	                                示例输出
    %(asctime)s	    日志产生的时间（自动格式化）	        2026-03-04 16:30:00,123
    %(levelname)s	日志级别名称（大写）	                DEBUG/INFO/ERROR
    %(message)s	    日志的核心内容（你手动传入的字符串）	开始执行多向量检索
    """
    logger = logging.getLogger("Example2")

    # 记录日志
    logger.debug("调试模式已开启")
    logger.info("正在处理数据")
    logger.error("数据处理失败")

def dm03():
    # 配置日志，输出到文件
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filename='app.log',  # 日志文件路径
        filemode='a',  # 'a' 表示追加，'w' 表示覆盖
        encoding='utf-8'
    )
    # 获取日志记录器
    logger = logging.getLogger("Example3")
    # 记录日志
    logger.info("程序启动")
    logger.warning("内存使用率较高")
    logger.error("无法连接数据库")

def dm04():
    def setup_logger(name, log_file='logs/app.log'):
        # 确保日志目录存在
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        # 创建日志记录器
        logger = logging.getLogger(name)
        logger.setLevel(logging.DEBUG)  # 设置最低级别

        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # 创建文件处理器
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(logging.DEBUG)

        # 定义日志格式
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(name)s - %(message)s')

        # 设置处理器格式
        console_handler.setFormatter(formatter)
        file_handler.setFormatter(formatter)

        # 添加处理器（避免重复添加）
        if not logger.handlers:
            logger.addHandler(console_handler)
            logger.addHandler(file_handler)

        return logger

if __name__ == '__main__':
    # dm01()
    # dm02()
    dm03()