# -*- coding: utf-8 -*-
"""网页界面：上传文档 → 建知识库 → 聊天式提问，得到带引用来源的回答

运行方式：在终端执行  streamlit run app.py
"""
import os
import tempfile

import streamlit as st

from rag import load_text_file, load_pdf, split_documents, build_vectorstore, answer

st.set_page_config(page_title="RAG 文档问答助手", page_icon="📚")
st.title("🤖 AI 知识库助手")
st.caption("上传文档，然后针对内容提问，答案会标注引用来源。")

# 初始化对话历史（储物柜里没有就建一个空列表）
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# ---------- 侧边栏：上传文档 + 清空对话 ----------
with st.sidebar:
    st.header("📄 上传文档")
    uploaded = st.file_uploader("支持 PDF / TXT / Markdown", type=["pdf", "txt", "md"])

    if uploaded is not None:
        # 把上传的内容写成临时文件，因为加载函数需要"文件路径"
        suffix = os.path.splitext(uploaded.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(uploaded.getvalue())
            tmp_path = f.name

        # 按文件类型选择加载方式
        if suffix == ".pdf":
            docs = load_pdf(tmp_path)
        else:
            docs = load_text_file(tmp_path)

        # 切块 → 建库，存进 session_state
        chunks = split_documents(docs)
        st.session_state["vectorstore"] = build_vectorstore(chunks)
        st.success(f"✅ 已加载《{uploaded.name}》，切分成 {len(chunks)} 段")

    # 清空对话按钮
    if st.button("🗑️ 清空对话"):
        st.session_state["messages"] = []

# ---------- 聊天区 ----------
# 显示历史对话（气泡样式：用户和 AI 各一种气泡）
for q, a in st.session_state["messages"]:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(a)

# 底部聊天输入框
prompt = st.chat_input("输入你的问题，例如：年假有几天？")

if prompt:
    if "vectorstore" not in st.session_state:
        st.warning("请先在左侧上传文档")
    else:
        # 显示用户消息（气泡）
        with st.chat_message("user"):
            st.write(prompt)

        # 调用 RAG 生成回答（带上历史对话）
        answer_text, sources = answer(
            prompt,
            st.session_state["vectorstore"],
            history=st.session_state["messages"],
        )

        # 显示 AI 回答 + 引用来源（气泡内可展开）
        with st.chat_message("assistant"):
            st.write(answer_text)
            with st.expander("📎 查看引用来源"):
                for i, doc in enumerate(sources, 1):
                    st.markdown(f"**[资料{i}]**")
                    st.write(doc.page_content)

        # 记录这轮对话到历史
        st.session_state["messages"].append((prompt, answer_text))
