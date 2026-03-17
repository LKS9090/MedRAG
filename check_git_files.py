# Git 上传检查脚本
# 运行此脚本检查哪些文件会被提交

import os
import subprocess

print("=" * 60)
print("Git 文件检查")
print("=" * 60)

# 定义大文件扩展名
LARGE_FILE_EXTENSIONS = [
    '.bin', '.pt', '.pth', '.onnx', '.h5', '.safetensors',
    '.parquet', '.feather', '.db', '.sqlite',
    '.log', '.rdb', '.aof'
]

# 定义应该忽略的目录
IGNORE_DIRS = [
    '__pycache__', 'models', 'checkpoints', 'logs',
    '.idea', '.vscode', 'venv', 'env', '.venv',
    'milvus_data', 'volumes'
]

print("\n📋 检查即将被提交的文件...\n")

# 获取 git status 输出
try:
    result = subprocess.run(
        ['git', 'status', '--short'],
        capture_output=True,
        text=True,
        encoding='utf-8'
    )
    
    files = result.stdout.strip().split('\n') if result.stdout.strip() else []
    
    if not files or files == ['']:
        print("✅ 没有未提交的变更")
    else:
        print(f"找到 {len(files)} 个待提交的文件:\n")
        
        large_files = []
        good_files = []
        
        for file in files:
            if not file.strip():
                continue
            
            # 提取文件名（去掉状态前缀）
            parts = file.strip().split(' ', 1)
            filename = parts[1] if len(parts) > 1 else parts[0]
            
            # 检查是否为大文件
            is_large = False
            reason = ""
            
            # 检查扩展名
            for ext in LARGE_FILE_EXTENSIONS:
                if filename.lower().endswith(ext):
                    is_large = True
                    reason = f"❌ 大文件扩展名 ({ext})"
                    break
            
            # 检查是否在忽略目录
            if not is_large:
                for ignore_dir in IGNORE_DIRS:
                    if ignore_dir in filename:
                        is_large = True
                        reason = f"❌ 忽略目录 ({ignore_dir})"
                        break
            
            if is_large:
                large_files.append((filename, reason))
            else:
                good_files.append(filename)
        
        # 打印结果
        if good_files:
            print("✅ 可以安全提交的文件:")
            for f in good_files[:20]:  # 只显示前 20 个
                print(f"   ✓ {f}")
            if len(good_files) > 20:
                print(f"   ... 还有 {len(good_files) - 20} 个文件")
        
        if large_files:
            print("\n⚠️  警告：以下文件不应该提交:")
            for f, r in large_files:
                print(f"   {r}: {f}")
            print("\n💡 建议：这些文件应该已经被 .gitignore 忽略了")
            print("   如果还出现，请运行：git rm --cached <filename>")
        
        print("\n" + "=" * 60)
        print(f"总结：{len(good_files)} 个好文件，{len(large_files)} 个问题文件")
        print("=" * 60)

except Exception as e:
    print(f"❌ 错误：{e}")
    print("请确保已安装 Git 并且在正确的目录")
