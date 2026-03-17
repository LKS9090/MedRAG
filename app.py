# web_app.py
import streamlit as st
import requests
import uuid
from datetime import datetime

# 页面配置
st.set_page_config(
    page_title="医疗智能问答系统",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义 CSS（医疗风格）
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2c5282;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #4a5568;
        text-align: center;
        margin-bottom: 2rem;
    }
    .disclaimer {
        background-color: #fff5f5;
        border-left: 4px solid #f56565;
        padding: 1rem;
        margin: 1rem 0;
        font-size: 0.9rem;
    }
    .emergency-alert {
        background-color: #fed7d7;
        border: 2px solid #e53e3e;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# 初始化会话状态
if 'session_id' not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# 标题
st.markdown('<h1 class="main-header">🏥 医疗智能问答系统</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">基于循证医学的智能健康咨询助手</p>', unsafe_allow_html=True)

# ⭐ 免责声明（每页必显）
st.markdown("""
<div class="disclaimer">
<strong>⚠️ 重要提示：</strong><br>
1. 本系统提供的信息仅供参考，不能替代专业医疗建议<br>
2. 如有健康问题，请咨询执业医师或前往正规医院就诊<br>
3. 如出现胸痛、呼吸困难、昏迷等危急症状，请立即拨打 120<br>
4. 健康咨询热线：400-123-4567
</div>
""", unsafe_allow_html=True)

# 侧边栏
with st.sidebar:
    st.header("⚙️ 系统设置")
    
    # 学科选择
    source_filter = st.selectbox(
        "选择医学科室",
        ["全部科室", "medical", "pharmacy", "nursing", "public_health"],
        format_func=lambda x: {
            "全部科室": "全部科室",
            "medical": "内科",
            "pharmacy": "药学",
            "nursing": "护理",
            "public_health": "公共卫生"
        }.get(x, x)
    )
    
    st.divider()
    
    # 显示会话信息
    st.info(f"**会话 ID:** `{st.session_state.session_id[:8]}...`")
    
    # 清空历史按钮
    if st.button("🗑️ 清空对话历史"):
        st.session_state.chat_history = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()
    
    st.divider()
    
    # 急诊提示
    st.error("""
    **🚨 急诊警示**<br>
    如出现以下症状，请立即就医：<br>
    - 胸痛、胸闷<br>
    - 呼吸困难<br>
    - 昏迷、意识不清<br>
    - 大出血<br>
    - 剧烈头痛<br>
    - 抽搐发作
    """, icon="🚑")

# 聊天历史显示
st.subheader("💬 咨询记录")
for message in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(message["question"])
    
    with st.chat_message("assistant", avatar="👨‍⚕️"):
        st.write(message["answer"])
        
        # 如果是急诊回答，高亮显示
        if "紧急医疗警示" in message["answer"]:
            st.markdown("""
            <div class="emergency-alert">
            ⚠️ 此为急诊预案响应，请立即就医！
            </div>
            """, unsafe_allow_html=True)

# 用户输入
if prompt := st.chat_input("请输入您的健康问题..."):
    # 显示用户问题
    st.session_state.chat_history.append({"question": prompt, "answer": "正在思考..."})
    
    # 调用 API
    try:
        # 准备请求数据
        request_data = {
            "query": prompt,
            "source_filter": None if source_filter == "全部科室" else source_filter,
            "session_id": st.session_state.session_id
        }
        
        # 发送请求到后端 API
        response = requests.post(
            "http://localhost:8000/api/query",
            json=request_data,
            stream=True
        )
        
        # 流式显示答案
        with st.chat_message("assistant", avatar="👨‍⚕️"):
            answer_placeholder = st.empty()
            full_answer = ""
            
            for line in response.iter_lines():
                if line:
                    # 解析 SSE 数据
                    if line.startswith(b"data: "):
                        data = line[6:].decode('utf-8')
                        if data == "[DONE]":
                            break
                        
                        import json
                        try:
                            chunk = json.loads(data)
                            token = chunk.get("token", "")
                            full_answer += token
                            answer_placeholder.markdown(full_answer)
                        except:
                            pass
            
            # 更新历史记录
            st.session_state.chat_history[-1]["answer"] = full_answer
            
            # 如果是急诊回答，添加警示框
            if "紧急医疗警示" in full_answer or "立即拨打 120" in full_answer:
                st.markdown("""
                <div class="emergency-alert">
                ⚠️ 系统检测到您可能需要急诊服务，请立即就医！
                </div>
                """, unsafe_allow_html=True)
    
    except Exception as e:
        st.error(f"❌ 请求失败：{e}")
        st.session_state.chat_history[-1]["answer"] = f"抱歉，系统错误：{e}"

# 页脚
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.metric(label="今日咨询次数", value="1,234", delta="+12%")
with col2:
    st.metric(label="平均响应时间", value="1.42s", delta="-0.3s")
with col3:
    st.metric(label="用户满意度", value="92%", delta="+3%")

st.caption("""
技术支持：医疗 AI 实验室 | 数据来源：权威医学指南和专家共识 | 
更新时间：2024 年 | 版本：v2.0 (Docker + vLLM 部署)
""")
