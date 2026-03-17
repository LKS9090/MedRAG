# 导入redis客户端库，用于和Redis数据库建立连接、执行操作
import redis
# 导入json模块，用于Python数据与JSON字符串的互相转换（序列化/反序列化）
import json
# 从自定义的base模块中导入配置类Config（读取Redis连接信息）和日志对象logger（记录日志）
from base import Config, logger

# 定义Redis客户端封装类，将Redis的常用操作（连接、存、取）封装成方法，方便调用
class RedisClient:
    # 类的初始化方法，创建实例时自动执行，主要完成Redis连接的建立
    def __init__(self):
        # 将日志对象赋值给实例属性，方便类内其他方法调用日志功能
        self.logger = logger
        try:
            # 创建Redis严格模式客户端对象，建立与Redis的连接
            self.client = redis.StrictRedis(
                # 从Config配置类中读取Redis服务器地址（如127.0.0.1）
                host=Config().REDIS_HOST,
                # 从Config配置类中读取Redis端口号（默认6379）
                port=Config().REDIS_PORT,
                # 从Config配置类中读取Redis密码（无密码则为空字符串）
                password=Config().REDIS_PASSWORD,
                # 从Config配置类中读取要使用的Redis数据库编号（如0、1）
                db=Config().REDIS_DB,
                # 关键参数：设置为True时，Redis返回的结果自动从字节串解码为字符串（无需手动decode）
                decode_responses=True
            )
            # 连接成功后，记录INFO级别的日志，方便排查问题
            self.logger.info("Redis 连接成功")
        # 捕获所有Redis相关的异常（如连接超时、密码错误、服务器未启动等）
        except redis.RedisError as e:
            # 记录ERROR级别的日志，输出具体的异常信息
            self.logger.error(f"Redis 连接失败: {e}")
            # 主动抛出异常，终止程序（避免创建出连接失败的RedisClient实例，导致后续操作报错）
            raise

    # 定义通用的数据存储方法：将任意Python数据类型存入Redis
    def set_data(self, key, value):
        try:
            # 1. json.dumps(value)：将Python数据（字典/列表/字符串等）序列化为JSON字符串
            # 2. self.client.set(key, ...)：将JSON字符串存入Redis，key为自定义的键名
            self.client.set(key, json.dumps(value))
            # 记录日志，说明成功存储的键名
            self.logger.info(f"存储数据到 Redis: {key}")
        # 捕获Redis存储过程中的异常（如网络中断、内存不足等）
        except redis.RedisError as e:
            # 记录存储失败的日志，输出具体异常信息
            self.logger.error(f"Redis 存储失败: {e}")

    # 定义通用的数据获取方法：根据键名从Redis读取数据并转回Python原生类型
    def get_data(self, key):
        try:
            # 根据键名从Redis读取数据，返回值为字符串（因decode_responses=True），不存在则返回None
            data = self.client.get(key)
            # 三元表达式：
            # - 如果data不为空（存在该键）：用json.loads将JSON字符串反序列化为Python原生类型
            # - 如果data为空（不存在该键）：返回None
            return json.loads(data) if data else None
        # 捕获Redis读取过程中的异常（如网络中断、键名不存在但触发其他错误等）
        except redis.RedisError as e:
            # 记录获取失败的日志，输出具体异常信息
            self.logger.error(f"Redis 获取失败: {e}")
            # 异常时返回None，保证方法返回值的一致性
            return None

    # 定义业务专属的查询方法：根据query拼接键名，获取对应的答案
    def get_answer(self, query):
        try:
            # 拼接键名（如query为"电影推荐"，则键名为"answer:电影推荐"），从Redis读取值
            answer = self.client.get(f"answer:{query}")
            # 如果读取到答案（answer不为空）
            if answer:
                # 记录日志，说明成功获取的查询内容
                self.logger.info(f"从 Redis 获取答案: {query}")
                # 返回读取到的答案字符串（无需反序列化，因为存入时就是纯字符串）
                return answer
            # 如果未读取到答案，返回None
            return None
        # 捕获Redis查询过程中的异常
        except redis.RedisError as e:
            # 记录查询失败的日志，输出具体异常信息
            self.logger.error(f"Redis 查询失败: {e}")
            # 异常时返回None
            return None

    # ========== 新增：删除单个键 ==========
    def delete_key(self, key):
        """
        删除Redis中指定的单个键
        :param key: 要删除的键名
        :return: 成功删除的键数量（int，1=删除成功，0=键不存在）
        """
        try:
            # delete方法返回删除成功的键数量（键存在返回1，不存在返回0）
            delete_count = self.client.delete(key)
            if delete_count == 1:
                self.logger.info(f"成功删除Redis键: {key}")
            else:
                self.logger.warning(f"Redis键不存在，删除失败: {key}")
            return delete_count
        except redis.RedisError as e:
            self.logger.error(f"Redis删除键失败: {key}, 异常: {e}")
            return 0

    # ========== 新增：批量删除键 ==========
    def batch_delete_keys(self, keys):
        """
        批量删除Redis中的多个键
        :param keys: 要删除的键名列表（如 ["key1", "key2"]）
        :return: 成功删除的键数量（int）
        """
        if not isinstance(keys, list):
            self.logger.error("批量删除失败：keys参数必须是列表类型")
            return 0
        if len(keys) == 0:
            self.logger.warning("批量删除失败：keys列表为空")
            return 0

        try:
            # 批量删除，返回成功删除的数量
            delete_count = self.client.delete(*keys)
            self.logger.info(f"批量删除Redis键完成：共传入{len(keys)}个键，成功删除{delete_count}个")
            return delete_count
        except redis.RedisError as e:
            self.logger.error(f"Redis批量删除键失败，异常: {e}")
            return 0

    # ========== 新增：删除指定前缀的所有键（实用高频场景） ==========
    def delete_keys_by_prefix(self, prefix):
        """
        删除Redis中指定前缀的所有键（如prefix="answer:" 会删除所有answer:开头的键）
        :param prefix: 键的前缀（如 "answer:"）
        :return: 成功删除的键数量（int）
        """
        try:
            # 1. 模糊匹配获取所有指定前缀的键（scan_iter避免keys命令阻塞Redis）
            # match=prefix+"*"：匹配前缀+任意字符的键
            # count=1000：每次扫描1000个键，提升效率
            keys_to_delete = []
            for key in self.client.scan_iter(match=f"{prefix}*", count=1000):
                keys_to_delete.append(key)

            if not keys_to_delete:
                self.logger.warning(f"未找到前缀为[{prefix}]的Redis键，无需删除")
                return 0

            # 2. 批量删除匹配到的键
            delete_count = self.client.delete(*keys_to_delete)
            self.logger.info(
                f"删除前缀为[{prefix}]的Redis键完成：共找到{len(keys_to_delete)}个键，成功删除{delete_count}个")
            return delete_count
        except redis.RedisError as e:
            self.logger.error(f"Redis删除前缀[{prefix}]的键失败，异常: {e}")
            return 0


if __name__ == "__main__":
    # 1. 创建RedisClient实例（建立Redis连接）
    redis_client = RedisClient()

    # 2. 先往Redis中存入几个“问题-答案”对（模拟业务中提前缓存的答案）
    # 注意：get_answer读取的是纯字符串，所以这里直接用client.set存入，而非set_data（避免JSON序列化）
    redis_client.client.set("answer:什么是Milvus", "Milvus是一款开源的向量数据库，专为相似性检索设计")
    redis_client.client.set("answer:Milvus支持哪些索引", "Milvus支持HNSW、IVF_FLAT、IVF_SQ8等多种向量索引")
    redis_client.client.set("answer:RRFRanker是什么", "RRFRanker是Milvus中用于多字段检索结果融合的重排策略")

    # 3. 调用get_answer查询答案（核心测试）
    # 场景1：查询存在的问题
    query1 = "什么是Milvus"
    answer1 = redis_client.get_answer(query1)
    print(f"\n查询[{query1}]的答案：{answer1}")

    # 场景2：查询存在的问题
    query2 = "RRFRanker是什么"
    answer2 = redis_client.get_answer(query2)
    print(f"\n查询[{query2}]的答案：{answer2}")

    # 场景3：查询不存在的问题（返回None）
    query3 = "Milvus的安装方法"
    answer3 = redis_client.get_answer(query3)
    print(f"\n查询[{query3}]的答案：{answer3}")