# 部署指南

本文档介绍如何部署医疗智能问答系统。

## 📋 前置要求

### 系统要求
- 操作系统：Linux / macOS / Windows
- Python 版本：3.11 或更高
- CPU：4 核以上（推荐 8 核）
- 内存：16GB 以上（推荐 32GB）
- GPU：NVIDIA 显卡 8GB+ 显存（可选，用于本地模型）

### 软件依赖
- Docker 20.10+
- Docker Compose 2.0+
- Git

## 🚀 快速部署（Docker Compose）

### Step 1: 克隆项目
```bash
git clone https://github.com/your-username/medical-rag.git
cd medical-rag
```

### Step 2: 配置环境变量
```bash
# 复制配置文件模板
cp config.ini.example config.ini

# 编辑配置文件
# Windows: 使用记事本或 VSCode
# Linux/Mac: 使用 vim 或 nano
```

需要修改的配置项：
- MySQL 密码
- DashScope API Key（如果使用云端模型）

### Step 3: 启动所有服务
```bash
docker-compose up -d
```

这会启动以下容器：
- Redis（缓存）
- MySQL（数据库）
- Milvus（向量数据库）
- etcd（Milvus 依赖）
- MinIO（Milvus 依赖）
- API 服务（FastAPI）
- vLLM 服务（本地模型，可选）

### Step 4: 检查服务状态
```bash
# 查看所有容器状态
docker-compose ps

# 应该看到所有服务都是 "Up" 状态
```

### Step 5: 访问 API 文档
打开浏览器：http://localhost:8000/docs

测试健康检查接口：
```bash
curl http://localhost:8000/api/v1/health
```

## 🔧 手动部署（不使用 Docker）

### Step 1: 安装依赖服务

#### 安装 Redis
```bash
# Ubuntu/Debian
sudo apt-get install redis-server

# macOS
brew install redis

# Windows
下载安装包：https://github.com/microsoftarchive/redis/releases
```

#### 安装 MySQL
```bash
# Ubuntu/Debian
sudo apt-get install mysql-server

# macOS
brew install mysql

# Windows
下载安装包：https://dev.mysql.com/downloads/mysql/
```

创建数据库：
```sql
CREATE DATABASE medical_knowledge CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

#### 安装 Milvus
参考官方文档：https://milvus.io/docs/install_standalone-docker.md

或者使用简化版（仅开发测试）：
```bash
docker run -d \
  --name milvus-standalone \
  -p 19530:19530 \
  -p 9091:9091 \
  milvusdb/milvus:v2.3.0
```

### Step 2: 安装 Python 依赖
```bash
pip install -r requirements.txt
```

如果下载慢，使用国内镜像：
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### Step 3: 初始化数据库
```bash
# 导入 SQL 脚本
mysql -u root -p medical_knowledge < sql/init.sql
```

### Step 4: 启动本地模型服务（可选）

如果有 NVIDIA GPU，可以使用 vLLM 加速：

```bash
# 方式 1：使用 Docker
docker run --gpus all \
  -p 8001:8000 \
  -v ./models:/models \
  vllm/vllm-openai:latest \
  --model /models/Qwen3.5-4B \
  --trust-remote-code

# 方式 2：直接运行（需要安装 vLLM）
python -m vllm.entrypoints.openai.api_server \
  --model ./models/Qwen3.5-4B \
  --port 8001
```

### Step 5: 启动 API 服务
```bash
# 开发模式（自动重载）
uvicorn api:app --reload --host 0.0.0.0 --port 8000

# 生产模式（多进程）
uvicorn api:app --host 0.0.0.0 --port 8000 --workers 4
```

## ✅ 验证部署

### 测试 API 接口
```bash
# 健康检查
curl http://localhost:8000/api/v1/health

# 标准问答
curl -X POST "http://localhost:8000/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "感冒发烧吃什么药？"}'

# 流式问答
curl -X POST "http://localhost:8000/api/v1/query/stream" \
  -H "Content-Type: application/json" \
  -d '{"query": "感冒发烧吃什么药？"}'
```

### 检查日志
```bash
# Docker 方式
docker-compose logs -f api

# 或直接查看日志文件
tail -f logs/app.log
```

## 🔍 故障排查

### 问题 1: API 无法连接数据库
**症状**：启动时报 "Connection refused" 错误

**解决方案**：
1. 检查数据库服务是否运行
2. 确认 config.ini 中的连接信息正确
3. 检查防火墙设置

### 问题 2: 本地模型加载失败
**症状**：vLLM 服务启动失败或 OOM

**解决方案**：
1. 确认 GPU 显存足够（至少 8GB）
2. 使用 INT4 量化版本模型
3. 或者改用云端模型（修改 config.ini）

### 问题 3: BM25 检索结果为空
**症状**：总是走 RAG 流程，BM25 命中率低

**解决方案**：
1. 检查 faq_pairs 表是否有数据
2. 确认 question_tokens 字段已正确分词
3. 调整 bm25_threshold 阈值（降低到 0.75）

## 📊 性能优化建议

### 开发环境
- 使用本地模型（Qwen3.5-4B）
- Redis 和 MySQL 同机部署
- 关闭日志调试级别

### 生产环境
- 使用负载均衡（Nginx）
- 启用 HTTPS
- 配置监控告警（Prometheus + Grafana）
- 定期备份数据库
- 使用 APM 工具（如 Sentry）

## 🔄 更新部署

```bash
# 拉取最新代码
git pull origin main

# 重启服务
docker-compose restart api

# 或者重新构建
docker-compose up -d --build
```

## 📞 获取帮助

如果遇到问题：
1. 查看日志文件：logs/app.log
2. 检查 GitHub Issues
3. 提交 Issue 时附上错误日志
