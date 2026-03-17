import os, sys
# 获取当前文件（__init__.py）的绝对路径
current_dir = os.path.abspath(__file__)
# 获取 mysql_qa 目录路径
mysql_qa_path = os.path.dirname(current_dir)
# print(f'mysql_qa_path--》{mysql_qa_path}')

# 关键：在导入任何子模块之前，先将 mysql_qa 路径添加到 sys.path
sys.path.insert(0, mysql_qa_path)

# 现在可以安全导入子模块了
from db.mysql_client import MySQLClient
from cache.redis_client import RedisClient
from retrieval.bm25_search import BM25Search