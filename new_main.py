# -*-coding:utf-8 -*-
from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.retrieval.bm25_search import BM25Search
from rag_qa import VectorStore, RAGSystem
from base import logger, Config
from openai import OpenAI
from llm_client import DualLLMClient  # ⭐ 新增：双模客户端
import time
import uuid
import pymysql

class IntegratedQASystem:
    """医疗集成问答系统"""
    
    def __init__(self):
        self.logger = logger
        self.config = Config()
        
        # ⭐ 初始化双模 LLM 客户端（替换原来的单一 OpenAI 客户端）
        try:
            logger.info("正在初始化双模 LLM 客户端...")
            self.llm_client = DualLLMClient(
                local_url="http://localhost:8000/v1",
                local_model="Qwen/Qwen3.5-4B",
                cloud_api_key=self.config.DASHSCOPE_API_KEY,
                cloud_base_url=self.config.DASHSCOPE_BASE_URL,
                cloud_model=self.config.LLM_MODEL
            )
            
            model_info = self.llm_client.get_model_info()
            logger.info(f"✓ LLM 客户端初始化成功：{model_info['mode']} - {model_info['model']}")
        except Exception as e:
            logger.error(f"LLM 客户端初始化失败：{e}")
            raise
        
        # MySQL、Redis、BM25 初始化
        self.mysql_client = MySQLClient()
        self.redis_client = RedisClient()
        self.bm25_search = BM25Search(self.redis_client, self.mysql_client)
        
        # 向量存储和 RAG 系统
        self.vector_store = VectorStore()
        
        # ⭐ RAG 系统使用双模 LLM 的 generate 方法
        self.rag_system = RAGSystem(self.vector_store, self.llm_client.generate)
        
        # 初始化对话历史表
        self.init_conversation_table()

    def init_conversation_table(self):
        """初始化 MySQL 对话历史表"""
        try:
            self.mysql_client.cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    session_id VARCHAR(36) NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    timestamp DATETIME NOT NULL,
                    INDEX idx_session_id (session_id)
                )
            """)
            self.mysql_client.connection.commit()
            self.logger.info("对话历史表初始化成功")
        except pymysql.MySQLError as e:
            self.logger.error(f"初始化对话历史表失败：{e}")
            raise

    def _fetch_recent_history(self, session_id):
        """获取最近 5 轮对话历史"""
        try:
            self.mysql_client.cursor.execute("""
                SELECT question, answer
                FROM conversations
                WHERE session_id = %s
                ORDER BY timestamp DESC
                LIMIT %s
            """, (session_id, 5))
            
            history = [{"question": row[0], "answer": row[1]} for row in self.mysql_client.cursor.fetchall()]
            return history[::-1]
        except pymysql.MySQLError as e:
            self.logger.error(f"获取对话历史失败：{e}")
            return []

    def get_session_history(self, session_id):
        """获取会话历史"""
        return self._fetch_recent_history(session_id)

    def update_session_history(self, session_id: str, question: str, answer: str) -> list:
        """更新会话历史到 MySQL"""
        try:
            # 插入新记录
            self.mysql_client.cursor.execute("""
                INSERT INTO conversations (session_id, question, answer, timestamp)
                VALUES (%s, %s, %s, NOW())
            """, (session_id, question, answer))
            
            # 获取更新后的历史
            history = self._fetch_recent_history(session_id)
            
            # 删除超出 5 轮的旧记录
            self.mysql_client.cursor.execute("""
                DELETE FROM conversations
                WHERE session_id = %s AND id NOT IN (
                    SELECT id FROM (
                        SELECT id
                        FROM conversations
                        WHERE session_id = %s
                        ORDER BY timestamp DESC
                        LIMIT %s
                    ) AS sub
                )
            """, (session_id, session_id, 5))
            
            self.mysql_client.connection.commit()
            self.logger.info(f"会话 {session_id} 历史更新成功")
            return history
        except pymysql.MySQLError as e:
            self.logger.error(f"更新会话历史失败：{e}")
            self.mysql_client.connection.rollback()
            raise
        except Exception as e:
            self.logger.error(f"更新会话历史意外错误：{e}")
            self.mysql_client.connection.rollback()
            raise

    def query(self, query, source_filter=None, session_id=None):
        """核心查询方法"""
        start_time = time.time()
        self.logger.info(f"处理医疗查询：'{query}' (会话 ID: {session_id})")
        
        # 获取对话历史
        history = self.get_session_history(session_id) if session_id else []
        
        # BM25 检索
        answer, need_rag = self.bm25_search.search(query, threshold=0.85)
        
        if answer:
            # MySQL 命中
            self.logger.info(f"MySQL 医疗答案：{answer[:100]}...")
            if session_id:
                self.update_session_history(session_id, query, answer)
            
            processing_time = time.time() - start_time
            self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
            yield answer, True
            
        elif need_rag:
            # RAG 流程
            self.logger.info("无可靠 MySQL 答案，回退到 RAG 医疗检索")
            collected_answer = ""
            
            for token in self.rag_system.generate_answer(
                query, 
                source_filter=source_filter, 
                # history=history  # 简化版暂不支持多轮对话
            ):
                collected_answer += token
                yield token, False
            
            if session_id:
                self.update_session_history(session_id, query, collected_answer)
            
            processing_time = time.time() - start_time
            self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
            yield "", True
        else:
            # 无答案
            self.logger.info("未找到医疗答案")
            processing_time = time.time() - start_time
            self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
            yield "未找到答案", True


def main():
    """主函数"""
    qa_system = IntegratedQASystem()
    session_id = str(uuid.uuid4())
    
    print("\n" + "="*60)
    print("欢迎使用医疗智能问答系统！")
    print("="*60)
    print(f"会话 ID: {session_id}")
    print(f"支持的学科类别：{qa_system.config.VALID_SOURCES}")
    print("\n学科说明:")
    print("  - medication_guidance: 用药指导")
    print("  - health_education: 健康科普")
    print("  - disease_consultation: 疾病咨询")
    print("  - medical_process: 就医流程")
    print("-" * 60)
    print("输入医疗问题进行问答，输入 'exit' 退出。")
    print("="*60)
    
    try:
        while True:
            query = input("\n请输入医疗问题：").strip()
            if query.lower() == "exit":
                logger.info("退出医疗问答系统")
                print("再见！祝您健康！")
                break
            
            source_filter = input(f"请输入咨询类别 ({'/'.join(qa_system.config.VALID_SOURCES)}) (直接回车默认不过滤): ").strip()
            if source_filter and source_filter not in qa_system.config.VALID_SOURCES:
                logger.warning(f"无效的咨询类别 '{source_filter}'，将不过滤")
                source_filter = None
            
            print("\n医疗建议：", end="", flush=True)
            answer = ""
            
            for token, is_complete in qa_system.query(query, source_filter=source_filter, session_id=session_id):
                if token:
                    print(token, end="", flush=True)
                    answer += token
                if is_complete:
                    print()
                    break
            
            # 打印对话历史
            history = qa_system.get_session_history(session_id)
            print(f"\n最近对话历史:")
            for idx, entry in enumerate(history, 1):
                print(f"{idx}. 问：{entry['question']}\n   答：{entry['answer'][:100]}...")
    
    except Exception as e:
        logger.error(f"系统错误：{e}")
        print(f"发生错误：{e}")
    finally:
        qa_system.mysql_client.close()


if __name__ == "__main__":
    main()