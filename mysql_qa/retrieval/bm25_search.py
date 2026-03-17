# ======================== 板块1：导入核心依赖库 ========================
# 导入 BM25 算法的Okapi实现（最常用的BM25变体）
from rank_bm25 import BM25Okapi
# 导入数值计算库（用于softmax分数归一化）
import numpy as np
# 导入系统/文件操作库（用于动态添加项目路径，解决跨目录导入）
import sys, os

"""
这段代码实现了基于 BM25 算法的问答检索功能，核心逻辑是：从 Redis/MySQL 中加载已有的问题库，
对用户输入的查询问题做分词预处理后，通过 BM25 算法计算与问题库中所有问题的相似度，
筛选出相似度超过阈值的最优匹配问题，并返回其对应的答案；同时结合 Redis 做缓存优化（减少重复查询）、
MySQL 做持久化存储、日志做运行监控，整体是 RAG（检索增强生成）系统中「检索层」的核心实现。
"""

# ======================== 板块 2：配置项目路径（解决跨目录导入） ========================
# 获取当前文件（bm25_search.py）的绝对路径，再取其所在目录（retrieval/）
current_dir = os.path.dirname(os.path.abspath(__file__))
# print(f'current_dir--》{current_dir}')  # 调试用：打印当前目录路径
# 取当前目录的上级目录（mysql_qa/），作为模块级路径
module_dir = os.path.dirname(current_dir)
# print(f'module_dir--》{module_dir}')  # 调试用：打印模块目录路径
# 将模块级路径插入 sys.path 最前面（优先查找该路径下的模块，避免同名冲突）
sys.path.insert(0, module_dir)
# 取模块目录的上级目录（项目根目录）
project_root = os.path.dirname(module_dir)
# 将项目根目录插入 sys.path 最前面（让代码能导入根目录下的所有模块）
sys.path.insert(0, project_root)

# 调试用：打印当前 sys.path，查看路径是否正确
# print(f"=== BM25 Search 调试信息 ===")
# print(f"current_dir: {current_dir}")
# print(f"module_dir: {module_dir}")
# print(f"project_root: {project_root}")
# print(f"sys.path 前 3 项：{sys.path[:3]}")

# ======================== 板块 3：导入项目内部模块 ========================
# 导入文本预处理函数（用于问题的分词、清洗等）
from utils.preprocess import preprocess_text
# 导入 MySQL 客户端（用于从数据库读取问题/答案）
from db.mysql_client import MySQLClient
# 导入 Redis 客户端（用于缓存问题/答案，提升查询速度）
from cache.redis_client import RedisClient
# 导入日志模块（用于记录运行日志：成功/失败/警告等）
from base import logger

"""
这段代码实现了基于 BM25 算法的问答检索功能，核心逻辑是：从 Redis/MySQL 中加载已有的问题库，
对用户输入的查询问题做分词预处理后，通过 BM25 算法计算与问题库中所有问题的相似度，
筛选出相似度超过阈值的最优匹配问题，并返回其对应的答案；同时结合 Redis 做缓存优化（减少重复查询）、
MySQL 做持久化存储、日志做运行监控，整体是 RAG（检索增强生成）系统中「检索层」的核心实现。
"""
# ======================== 板块4：定义BM25检索核心类 ========================
class BM25Search:
    # 类的初始化方法：接收Redis/MySQL客户端实例，初始化核心变量并加载数据
    def __init__(self, redis_client, mysql_client):
        # 初始化日志实例（用于类内打印日志）
        self.logger = logger
        # 初始化 Redis 客户端实例（赋值为类属性，供类内方法调用）
        self.redis_client = redis_client
        # 初始化 MySQL 客户端实例（赋值为类属性，供类内方法调用）
        self.mysql_client = mysql_client
        # 初始化 BM25 模型（先置空，在_load_data中实例化）
        self.bm25 = None
        # 初始化分词后的问题列表（先置空，在_load_data中赋值）
        self.questions = None
        # 初始化原始问题列表（先置空，在_load_data中赋值）
        self.original_questions = None
        # 调用数据加载方法（初始化时自动加载问题库）
        self._load_data()

    # ======================== 子板块4.1：加载问题库数据（私有化方法） ========================
    def _load_data(self):
        # 定义Redis中存储「原始问题」的key（用于缓存读取/写入）
        original_key = "qa_original_questions"
        # 定义Redis中存储「分词后问题」的key（用于缓存读取/写入）
        tokenized_key = "qa_tokenized_questions"
        # 从redis中获取原始问题（优先读缓存，速度快）
        self.original_questions = self.redis_client.get_data(original_key)
        # print(f'self.original_questions --》{self.original_questions }')  # 调试用：打印原始问题列表
        # 从redis中获取分词后的问题（优先读缓存）BM25 这类检索算法的核心是「关键词匹配」分词是为了适配 BM25 算法的 “设计逻辑”
        tokenized_questions = self.redis_client.get_data(tokenized_key)
        # print(f'self.tokenized_questions --》{tokenized_questions}')  # 调试用：打印分词后问题列表
        # 如果 Redis 中没有原始问题/分词问题（缓存未命中），从 MySQL 加载
        if not self.original_questions or not tokenized_questions:
            # 从Mysql中获取所有原始问题（持久化数据源）
            self.original_questions = self.mysql_client.fetch_questions()
            # print(f'self.original_questions--》{self.original_questions}')  # 调试用：打印从MySQL读取的原始问题
            # 如果mysql中未获取到问题（数据库为空），打印警告日志并返回
            if not self.original_questions:
                self.logger.warning("未加载问题")
                return
            """
            # self.original_questions 的实际值（从MySQL查出来的原始问题列表）
            [
                ("VMware安装时显示灰色如何解决",),   # 注意：MySQL查询结果通常是元组格式，q[0]就是取元组里的第一个值（问题文本）
                ("VMware无法启动，提示“找不到虚拟机”",),
                ("Python导入模块报ModuleNotFoundError怎么办",)
            ]
            q[0]就是取每个元组里的 “原始问题文本”（比如VMware安装时显示灰色如何解决）
            """
            # 对每个原始问题做分词预处理（生成BM25所需的分词列表）
            tokenized_questions = [preprocess_text(q[0])for q in self.original_questions]
            # print(f'tokenized_questions--》{tokenized_questions}')  # 调试用：打印分词后的问题列表
            # 把原始的问题列表存储到redis（缓存，下次直接读）
            self.redis_client.set_data(original_key,  [(q[0]) for q in self.original_questions])
            # 把分词之后的问题列表存储到redis（缓存，供BM25初始化使用）
            self.redis_client.set_data(tokenized_key, tokenized_questions)
        """
        ✅ 结论：Redis 在第一次调用后，确实存储了 MySQL 数据库里所有的原始问题（以及对应的分词问题）；
        ✅ 核心价值：后续运行代码时跳过 MySQL 查询，直接读 Redis（内存级速度），大幅提升 BM25 模型初始化效率；
        ✅ 注意点：MySQL 数据更新后，需要手动清理 Redis 缓存，才能加载最新的问题。
        """
        # 将分词后的问题列表赋值给类属性（供BM25初始化使用）
        self.questions = tokenized_questions
        # 初始化 BM25 模型（传入分词后的问题列表，构建检索索引）
        self.bm25 = BM25Okapi(self.questions)
        # 记录 BM25 初始化成功的日志（便于排查启动问题）
        self.logger.info("BM25 模型初始化完成")

    # ======================== 子板块4.2：Softmax分数归一化（私有化方法） ========================
    def _softmax(self, scores):
        # 计算softmax分数：每个score减去最大值，防止指数爆炸（np.exp大数会溢出）
        exp_scores = np.exp(scores - np.max(scores))
        """
        自定义实现能解决「数值溢出」这个关键问题，而通用 softmax 函数（比如numpy/torch的 softmax）默认不会做这个优化，直接调用会导致计算错误甚至程序崩溃。
        """
        # 返回归一化后的分数（所有分数之和为1，便于阈值判断）
        return exp_scores / exp_scores.sum()


    # ======================== 子板块4.3：核心检索方法（对外提供检索接口） ========================
    def search(self, query, threshold=0.85):
        # 校验查询参数：如果查询为空/不是字符串，记录错误日志并返回(None, False)
        if not query or not isinstance(query, str):
            # 记录无效查询的错误日志（便于定位非法调用）
            self.logger.error("无效查询")
            return None, False
        # 检查Redis缓存：如果查询过该问题，直接返回缓存的答案（避免重复计算）
        cached_answer = self.redis_client.get_answer(query)
        if cached_answer:
            return cached_answer, False
        # False表示没必要再走后续的 “生成流程”（比如调用大模型、向量检索等）—— 既浪费资源，又会导致答案重复 / 不一致
        try:
            # 对用户输入的查询问题做分词预处理（和问题库分词规则一致）
            query_tokens = preprocess_text(query)
            # 计算BM25相似度分数（每个问题与查询的匹配度）
            scores = self.bm25.get_scores(query_tokens)
            # print(f'scores--》{scores}')  # 调试用：打印原始BM25分数
            # 对原始分数做softmax归一化（转换为0-1之间的概率值）
            softmax_score = self._softmax(scores)
            # print(f'softmax_score--》{softmax_score}')  # 调试用：打印归一化后的分数
            # 获取最高分对应的索引（找到最匹配的问题下标）
            best_idx = softmax_score.argmax()
            # 根据索引获取最高归一化分数（用于阈值判断）
            best_score = softmax_score[best_idx]
            print(f'best_score--》{best_score}')  # 调试用：打印最高相似度分数
            # 检查分数是否超过阈值（0.85）：超过则认为匹配到有效问题
            if best_score >= threshold:
                # 根据索引获取最匹配的原始问题（用于查答案）
                original_question = self.original_questions[best_idx]
                # print(f'original_question--》{original_question}')  # 调试用：打印匹配到的原始问题
                # 根据原始问题从MySQL查询对应的答案
                answer = self.mysql_client.fetch_answer(original_question)
                if answer:
                    # 将查询-答案对缓存到Redis（下次查询直接返回）
                    self.redis_client.set_data(f'answer:{query}', answer)
                    # 记录搜索成功的日志（包含相似度分数，便于评估效果）
                    self.logger.info(f'搜索成功，Softamx相似度：{best_score:.3f}')
                    # 返回答案和False（False表示不需要走后续RAG生成流程）
                    return answer, False
            # 记录无可靠答案的日志（分数低于阈值）
            self.logger.info(f"未找到可靠答案，最高 Softmax 相似度: {best_score:.3f}")
            # 返回 None 和 True（True表示需要走后续RAG生成流程）
            return None, True
        except Exception as e:
            # 捕获所有异常，记录错误日志（便于排查检索失败原因）
            self.logger.error(f'搜索查询失败：{e}')
            # 返回 None 和 True（异常时也走后续RAG生成流程）
            return None, True

# ======================== 板块5：测试代码（主函数） ========================
if __name__ == "__main__":
    # 实例化Redis客户端（创建Redis连接）
    redis_client = RedisClient()
    # 实例化MySQL客户端（创建MySQL连接）
    mysql_client = MySQLClient()
    # 实例化BM25检索类（自动加载问题库并初始化BM25模型）
    bm25_search = BM25Search(redis_client, mysql_client)
    # 调用检索方法：查询指定问题，获取答案
    result =bm25_search.search(query="怎么去北京")
    # 打印检索结果（便于测试查看）
    print(result)