# -*- coding: utf-8 -*-
"""网页界面：上传文档 → 建知识库 → 提问，得到带引用来源的回答

运行方式：在终端执行  streamlit run app.py
"""
import os
import tempfile

import streamlit as st

# 复用 rag.py 里的函数。
# 这就是 if __name__ == "__main__" 的好处：被 import 时，rag.py 里的演示代码不会自动跑
from rag import load_text_file, load_pdf, split_documents, build_vectorstore, answer

st.set_page_config(page_title="RAG 文档问答助手", page_icon="📚")
st.title("🤖 AI 知识库助手")
st.caption("上传文档，然后针对内容提问，答案会标注引用来源。")

# ---------- 侧边栏：上传文档 ----------
with st.sidebar:
    st.header("第一步：上传文档")
    uploaded = st.file_uploader("支持 PDF / TXT / Markdown", type=["pdf", "txt", "md"])

    if uploaded is not None:
        # Streamlit 给的是"内存里的字节"，而我们的加载函数需要"文件路径"，
        # 所以先把上传的内容写成一个临时文件
        suffix = os.path.splitext(uploaded.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(uploaded.getvalue())
            tmp_path = f.name

        # 按文件类型选择加载方式（PDF 和 TXT/MD 读法不同）
        if suffix == ".pdf":
            docs = load_pdf(tmp_path)
        else:
            docs = load_text_file(tmp_path)

        # 切块 → 建库，存进 session_state（后面提问直接复用，不用重复建）
        chunks = split_documents(docs)
        st.session_state["vectorstore"] = build_vectorstore(chunks)
        st.success(f"✅ 已加载《{uploaded.name}》，切分成 {len(chunks)} 段")

# ---------- 主区：提问 ----------
st.header("第二步：提问")
# 初始化对话历史（储物柜里没有就建一个空列表）
if "messages" not in st.session_state:
    st.session_state["messages"] = []

question = st.text_input("输入你的问题", placeholder="例如：报销流程是什么？")

if question:
    if "vectorstore" not in st.session_state:
        st.warning("请先在左侧上传文档")
    else:
        answer_text, sources = answer(
            question, 
            st.session_state["vectorstore"],
            history=st.session_state["messages"],)

        st.session_state["messages"].append((question,answer_text))
        
        # 显示所有历史对话（像聊天一样）
        for q, a in st.session_state["messages"]:
            st.markdown(f"**你：** {q}")
            st.markdown(f"**AI：** {a}")
            st.divider()

        st.markdown("### 参考来源")
        for i, doc in enumerate(sources, 1):
            with st.expander(f"[资料{i}]"):
                st.write(doc.page_content)
