from pymilvus import MilvusClient

# 连接到 Milvus 服务
client = MilvusClient(uri="http://192.168.100.128:19530")

# 创建数据库
try:
    client.create_database("itcast")
    print("数据库 itcast 创建成功！")
except Exception as e:
    print(f"创建数据库失败：{e}")

# 列出所有数据库确认创建成功
databases = client.list_databases()
print(f"当前数据库列表：{databases}")
