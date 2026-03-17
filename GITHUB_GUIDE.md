# GitHub 上传指南

## 📋 准备工作

### 1. 安装 Git
- Windows: https://git-scm.com/download/win
- macOS: `brew install git`
- Linux: `sudo apt-get install git`

### 2. 配置 Git 用户信息
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### 3. 创建 GitHub 账号
访问 https://github.com 注册免费账号

---

## 🚀 上传步骤

### Step 1: 初始化 Git 仓库
```bash
cd C:\Users\L9090\PycharmProjects\LLM\Edu
git init
```

### Step 2: 添加所有文件到暂存区
```bash
git add .
```

### Step 3: 查看哪些文件会被提交（重要！）
```bash
git status
```

**✅ 应该看到的文件（小文件）：**
- ✅ `.gitignore`
- ✅ `README.md`
- ✅ `DEPLOYMENT.md`
- ✅ `requirements.txt` 或 `requirements.minimal.txt`
- ✅ `config.ini.example`
- ✅ `docker-compose.yml`
- ✅ `api.py`, `new_main.py`, `llm_client.py` 等源代码
- ✅ `base/`, `rag_qa/`, `mysql_qa/` 等目录下的 .py 文件

**❌ 不应该看到的文件（大文件）：**
- ❌ `*.bin`, `*.pt`, `*.pth` (模型权重)
- ❌ `models/` 目录
- ❌ `logs/app.log` (日志文件)
- ❌ `__pycache__/` (Python 缓存)
- ❌ `.idea/` (IDE 配置)
- ❌ 大型数据文件（>.csv, .parquet）

如果看到大文件，检查 `.gitignore` 是否正确配置。

### Step 4: 第一次提交
```bash
git commit -m "Initial commit: Medical RAG system

- Implemented three-tier cache architecture (Redis + MySQL BM25 + RAG)
- Integrated dual-mode LLM (local Qwen3.5-4B + cloud Qwen3.5-Plus)
- Added SSE-based streaming output
- Achieved 92% Faithfulness score on RAGAS evaluation
- Average latency <200ms, throughput 280 QPS"
```

### Step 5: 关联远程仓库

#### 方式 A: 使用 HTTPS（推荐新手）
```bash
# 在 GitHub 上创建新仓库（不要勾选 Initialize with README）
# 然后执行：
git remote add origin https://github.com/YOUR_USERNAME/medical-rag.git
```

#### 方式 B: 使用 SSH（更方便）
```bash
# 生成 SSH Key
ssh-keygen -t ed25519 -C "your.email@example.com"

# 将公钥添加到 GitHub
cat ~/.ssh/id_ed25519.pub
# 复制输出内容到 GitHub: Settings → SSH and GPG keys → New SSH key

# 关联远程仓库
git remote add origin git@github.com:YOUR_USERNAME/medical-rag.git
```

### Step 6: 推送到 GitHub
```bash
# 设置默认分支为 main
git branch -M main

# 推送代码
git push -u origin main
```

如果需要输入密码（HTTPS 方式）：
- 使用 GitHub Personal Access Token
- 获取方式：GitHub → Settings → Developer settings → Personal access tokens → Generate new token
- 权限：勾选 `repo`

---

## ⚠️ 常见问题

### 问题 1: 推送失败，提示文件太大
```bash
# 检查是否有大文件被意外添加
git ls-files | xargs ls -lh | sort -k 5 -rn | head -20

# 如果发现大文件，从 Git 历史中删除
git rm --cached path/to/large_file
git commit -m "Remove large file"
git push
```

### 问题 2: 不小心提交了敏感信息（密码、API Key）
```bash
# 立即撤销最后一次提交
git reset --soft HEAD~1

# 编辑文件，移除敏感信息
# 然后重新提交
git add .
git commit -m "Updated config (removed sensitive data)"
git push -f
```

**注意**：如果已经推送到 GitHub，需要：
1. 立即删除 GitHub 上的仓库
2. 重新创建仓库
3. 修改所有泄露的密码和 API Key

### 问题 3: 想更新已有的 requirements.txt
```bash
# 使用精简版
mv requirements.minimal.txt requirements.txt
git add requirements.txt
git commit -m "Use minimal requirements for deployment"
git push
```

---

## 🔄 后续更新代码

### 日常开发流程
```bash
# 1. 修改代码后，查看变更
git status

# 2. 添加变更到暂存区
git add .
# 或者只添加特定文件
git add api.py new_main.py

# 3. 提交变更
git commit -m "Fix: Improved BM25 search performance"

# 4. 推送到 GitHub
git push
```

### 编写好的 Commit Message
```bash
# 格式：<type>: <subject>

# type 类型：
feat:     新功能
fix:      修复 bug
docs:     文档更新
style:    代码格式（不影响功能）
refactor: 重构
test:     测试相关
chore:    构建/工具配置

# 示例：
git commit -m "feat: Added streaming output support"
git commit -m "fix: Resolved Redis connection issue"
git commit -m "docs: Updated README with deployment guide"
```

---

## 📊 项目统计

### 查看代码统计
```bash
# 安装 cloc 工具
# Windows: choco install cloc
# macOS: brew install cloc

# 统计代码行数
cloc .
```

### 预期结果
```
GitHub 上应该显示：
- Language: Python (~95%)
- Size: <10MB (不含大文件)
- Files: ~20-30 个 Python 文件
```

---

## 🔒 安全检查清单

在推送前，务必检查：

- [ ] 没有硬编码的密码（使用 config.ini）
- [ ] 没有 API Keys（使用占位符 `your_key_here`）
- [ ] 没有个人敏感信息
- [ ] 模型权重文件已添加到 .gitignore
- [ ] 日志文件已忽略
- [ ] __pycache__ 已忽略
- [ ] IDE 配置已忽略

运行以下命令快速检查：
```bash
# 搜索可能的敏感信息
grep -r "password.*=" --include="*.py" .
grep -r "api_key.*=" --include="*.py" .
grep -r "secret.*=" --include="*.py" .
```

如果发现，立即移除！

---

## 🎉 完成！

推送成功后：
1. 访问 https://github.com/YOUR_USERNAME/medical-rag
2. 检查 README 是否正确显示
3. 分享你的项目链接！

**面试时可以展示：**
- GitHub 仓库地址
- 完整的代码历史
- 专业的文档
- 清晰的提交记录
