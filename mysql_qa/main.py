# -*-coding:utf-8--*
# 声明 Python 文件的编码格式为 UTF-8，确保中文等特殊字符正常解析

# ======================== 添加项目路径到 sys.path ========================
import os
import sys
# 获取当前文件所在目录的绝对路径
project_root = os.path.dirname(os.path.abspath(__file__))
# 将项目根目录添加到 Python 搜索路径
sys.path.insert(0, project_root)

# ======================== 板块 1：导入依赖模块 ========================
# 导入自定义的MySQL客户端模块，用于操作MySQL数据库
from db.mysql_client import MySQLClient
# 导入自定义的Redis客户端模块，用于操作Redis缓存
from cache.redis_client import RedisClient
# 导入自定义的BM25搜索模块，用于基于BM25算法实现文本检索
from retrieval.bm25_search import BM25Search
# 导入自定义的日志模块，用于记录系统运行日志
from base import logger
# 导入Python内置的时间模块，用于计算代码执行耗时
import time
"""
这段代码实现了一个基于 MySQL 和 Redis 的问答系统（MySQLQASystem），核心逻辑是接收用户查询语句后，
通过 BM25 算法从 MySQL 数据库（结合 Redis 缓存）中检索匹配的答案；若未检索到有效答案，则返回默认提示，
并全程记录日志和查询耗时，同时支持用户输入exit退出系统，且能优雅处理异常、关闭数据库连接。
"""
# ======================== 板块2：定义核心问答系统类 ========================
class MySQLQASystem:
    # 类的初始化方法，创建类实例时自动执行，用于初始化系统依赖的资源
    def __init__(self):
        # 初始化日志对象，将自定义日志模块赋值给类的实例属性logger，供类内方法调用
        self.logger = logger
        # 初始化MySQL客户端对象，创建MySQLClient实例并赋值给实例属性mysql_client，用于后续数据库操作
        self.mysql_client = MySQLClient()
        # 初始化Redis客户端对象，创建RedisClient实例并赋值给实例属性redis_client，用于后续缓存操作
        self.redis_client = RedisClient()
        # 初始化BM25搜索对象，传入Redis和MySQL客户端实例，让BM25检索能调用缓存和数据库资源
        self.bm25_search = BM25Search(self.redis_client, self.mysql_client)

    # 定义核心查询方法，接收用户查询语句作为参数，返回对应的答案
    def query(self, query):
        # 记录查询开始时间，time.time()返回当前时间的时间戳（秒），用于后续计算耗时
        start_time = time.time()
        # 记录查询日志，使用初始化的logger对象输出INFO级别的日志，内容包含用户的查询语句
        self.logger.info(f'处理查询：{query}')
        # 执行BM25搜索：调用bm25_search的search方法，传入查询语句和匹配阈值0.85；
        # search方法返回两个值（答案和其他辅助信息），这里用_忽略第二个返回值，只接收answer（匹配到的答案）
        answer,  _ = self.bm25_search.search(query, threshold=0.85)
        # 判断是否检索到有效答案（answer非空/非None）
        if answer:
            # 若检索到答案，记录INFO级日志，内容包含匹配到的MySQL答案
            self.logger.info(f'Mysql答案：{answer}')
        else:
            # 若未检索到答案，记录INFO级日志，提示需要调用RAG系统
            self.logger.info('SQL中未找到答案，需要调用RAG系统')
            # 设置默认答案，告知用户未找到结果
            answer = 'SQL中未找到答案'
        # 计算查询处理耗时：当前时间戳减去开始时间戳，得到耗时（秒）
        process_time = time.time() - start_time
        # 记录耗时日志，保留2位小数，输出查询处理的总耗时
        self.logger.info(f'查询处理的耗时：{process_time:.2f}秒')
        # 返回最终的答案（检索到的答案或默认提示）
        return answer

# ======================== 板块3：定义主函数（程序入口） ========================
def main():
    # 创建MySQLQASystem类的实例，初始化问答系统
    mysql_qa = MySQLQASystem()
    try:
        # 打印欢迎信息，告知用户系统名称
        print('\n欢迎使用 MYSQL 问答系统')
        # 打印使用提示：输入查询语句获取答案，输入'exit'退出系统
        print("输入查询进行回答，输入 'exit' 退出。")
        # 无限循环，持续接收用户输入，直到用户输入exit
        while True:
            # 获取用户输入：打印提示语，接收用户输入并调用strip()去除首尾空格
            query = input("\n请输入查询：").strip()
            # 判断用户输入是否为'exit'（不区分大小写）
            if query.lower() == 'exit':
                # 记录退出日志，提示用户退出Mysql系统
                logger.info("退出Mysql系统")
                # 打印告别语
                print("再见")
                # 跳出循环，结束程序
                break
            # 调用问答系统的query方法，传入用户查询语句，获取答案
            answer = mysql_qa.query(query)
            # 打印最终的答案，展示给用户
            print(f'\n答案：{answer}')
    # 捕获程序运行过程中出现的所有异常
    except Exception as e:
        # 记录错误日志，输出异常信息
        logger.error(f'系统错误：{e}')
    # finally块：无论是否发生异常，都会执行，用于释放资源
    finally:
        # 关闭MySQL客户端连接，释放数据库资源，避免连接泄露
        mysql_qa.mysql_client.close()

# ======================== 板块4：程序执行入口 ========================
# 判断当前脚本是否作为主程序运行（而非被其他模块导入）
if __name__ == '__main__':
    # 调用main函数，启动问答系统
    main()