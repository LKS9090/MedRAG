# Git 上传快速操作指南

## 🚀 一键上传流程（按顺序执行）

### 步骤 1: 检查文件
```powershell
python check_git_files.py
```

**目标**：确保没有大文件会被提交

---

### 步骤 2: 添加所有文件到暂存区
```powershell
git add .
```

---

### 步骤 3: 查看哪些文件会被提交
```powershell
git status
```

**✅ 应该看到的文件**（小文件）：
- `.gitignore` (新增)
- `README.md` (新增)
- `DEPLOYMENT.md` (新增)
- `config.ini.example` (新增)
- `requirements.txt` 或 `requirements.minimal.txt`
- `docker-compose.yml`
- `api.py`, `new_main.py`, `llm_client.py` 等源代码
- `base/config.py`, `base/logger.py`
- `rag_qa/core/*.py`
- `mysql_qa/retrieval/bm25_search.py`
- 等等...

**❌ 不应该看到的文件**（大文件）：
- `*.bin`, `*.pt`, `*.pth` (模型权重)
- `models/` 目录下的文件
- `logs/app.log`
- `__pycache__/` 中的文件
- `.idea/` 中的文件

如果看到大文件，执行：
```powershell
# 从 Git 缓存中移除（不删除实际文件）
git rm --cached path/to/large/file
```

---

### 步骤 4: 第一次提交
```powershell
git commit -m "Initial commit: Medical RAG system

Features:
- Three-tier cache architecture (Redis + MySQL BM25 + RAG)
- Dual-mode LLM (local Qwen3.5-4B + cloud Qwen3.5-Plus)
- SSE-based streaming output with 150ms first-token latency
- RAGAS evaluation: Faithfulness 92%, Context Recall 89%

Performance:
- Average latency: <200ms
- Throughput: 280 QPS
- Cache hit rate: >80%"
```

---

### 步骤 5: 关联远程仓库

#### 方式 A: HTTPS（推荐新手）
```powershell
# 在 GitHub 创建仓库后执行（替换为你的用户名）
git remote add origin https://github.com/YOUR_USERNAME/medical-rag.git

# 推送代码（会提示输入密码）
git push -u origin main
```

**密码问题**：
- 不要使用 GitHub 登录密码
- 使用 Personal Access Token
- 获取方式：GitHub → Settings → Developer settings → Personal access tokens → Generate new token
- 权限勾选：`repo` (全选)
- 生成的 token 就是密码

---

#### 方式 B: SSH（更方便，推荐）
```powershell
# 生成 SSH Key（如果已有可跳过）
ssh-keygen -t ed25519 -C "your.email@example.com"
# 一直按回车即可

# 查看公钥
cat ~/.ssh/id_ed25519.pub
# 或者 Windows PowerShell:
Get-Content ~/.ssh/id_ed25519.pub

# 复制输出内容，然后：
# GitHub → Settings → SSH and GPG keys → New SSH key
# 粘贴公钥内容

# 关联远程仓库
git remote add origin git@github.com:YOUR_USERNAME/medical-rag.git

# 推送代码
git push -u origin main
```

---

### 步骤 6: 验证上传成功

访问你的 GitHub 仓库：
```
https://github.com/YOUR_USERNAME/medical-rag
```

检查：
- ✅ README.md 正确显示
- ✅ 代码文件完整
- ✅ 没有大文件（仓库大小应该 <10MB）

---

## 🔄 日常更新流程

### 修改代码后的标准流程
```powershell
# 1. 查看变更
git status

# 2. 添加变更
git add .

# 3. 提交
git commit -m "fix: Improved error handling in API"

# 4. 推送
git push
```

---

## ⚠️ 常见问题解决

### 问题 1: 推送被拒绝
```powershell
# 错误信息：failed to push some refs
# 解决方法：
git pull --rebase
git push
```

### 问题 2: 需要强制推送
```powershell
# 仅在确定要覆盖远程仓库时使用
git push -f origin main
```

### 问题 3: 切换分支
```powershell
# 创建并切换到新分支
git checkout -b feature-branch

# 推送新分支
git push -u origin feature-branch
```

### 问题 4: 查看提交历史
```powershell
# 简洁版
git log --oneline

# 详细版
git log --graph --oneline --all
```

---

## 📊 项目统计

### 查看代码规模
```powershell
# 安装 cloc（可选）
choco install cloc  # Windows
brew install cloc   # macOS

# 统计代码行数
cloc .
```

**预期结果**：
```
Python: ~3000-5000 行
总文件大小：<10MB
文件数：~20-30 个
```

---

## 🔒 安全检查（推送前必做）

```powershell
# 搜索可能的敏感信息
Select-String -Pattern "password.*=" -Path *.py
Select-String -Pattern "api_key.*=" -Path *.py
Select-String -Pattern "secret.*=" -Path *.py
```

如果发现硬编码的密码或 API Key：
1. 立即删除或移到 `config.ini.example`
2. 使用占位符：`your_password_here`
3. 重新提交

---

## 🎯 面试准备

上传成功后，你可以：

1. **在简历中添加**：
   ```
   项目地址：https://github.com/YOUR_USERNAME/medical-rag
   ```

2. **面试时展示**：
   - 完整的代码历史
   - 专业的 README 文档
   - 清晰的提交记录
   - 部署指南

3. **技术亮点**：
   - 三级缓存架构
   - 双模 LLM 设计
   - 流式输出实现
   - RAGAS 评估体系

---

## ✅ 完成清单

- [ ] 已运行 `python check_git_files.py` 检查
- [ ] 已创建 `.gitignore` 文件
- [ ] 已创建 `README.md`
- [ ] 已创建 `config.ini.example`
- [ ] 已初始化 Git 仓库 (`git init`)
- [ ] 已添加所有文件 (`git add .`)
- [ ] 已检查 `git status` 无大文件
- [ ] 已提交 (`git commit -m "..."`)  
- [ ] 已在 GitHub 创建仓库
- [ ] 已关联远程仓库 (`git remote add origin ...`)
- [ ] 已推送到 GitHub (`git push -u origin main`)
- [ ] 已验证 GitHub 仓库显示正常

🎉 恭喜！你的项目已成功上传！
