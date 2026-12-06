# -*- coding: utf-8 -*-
"""
RAG 知识库问答 —— 核心逻辑
流水线：加载文档 -> 切块 -> 向量化 -> 存入向量库 -> 检索 -> 生成

运行方式：在终端里执行  python rag.py
"""
import os
import uuid
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# 读取 .env 里的密钥（key 不写死在代码里）
load_dotenv()

# ---------------- 全局配置：两个"客户端" ----------------
# 生成模型：负责读文字、写回答（DeepSeek）
llm = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)
# Embedding 模型：负责把文字变成向量（硅基流动 BGE-M3）
embeddings = OpenAIEmbeddings(
    model=os.getenv("SILICONFLOW_EMBEDDING_MODEL", "BAAI/bge-m3"),
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url=os.getenv("SILICONFLOW_BASE_URL"),
)


# ---------------- ① 加载文档 ----------------
def load_text_file(path: str) -> list[Document]:
    """读一个 txt/md 文件，包装成 Document 对象（文本 + 来源信息）"""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return [Document(page_content=text, metadata={"source": path})]


def load_pdf(path: str) -> list[Document]:
    """读 PDF 文件，逐页提取文字，包装成 Document 对象"""
    reader = PdfReader(path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return [Document(page_content=text, metadata={"source": path})]


# ---------------- ② 切块 ----------------
def split_documents(docs: list[Document], chunk_size: int = 200, chunk_overlap: int = 30) -> list[Document]:
    """把长文档切成小段。chunk_size=每段最多多少字；chunk_overlap=相邻两段重叠多少字"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "，", " ", ""],  # 优先在这些位置切分
    )
    return splitter.split_documents(docs)


# ---------------- ③④ 向量化 + 存入向量库 ----------------
def build_vectorstore(chunks: list[Document]) -> Chroma:
    """把每一段文字向量化，存进内存里的 Chroma 向量库。

    注意：每次用唯一的集合名，避免多次构建时往同一个集合里累积脏数据（踩过坑）。
    """
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"kb-{uuid.uuid4().hex}",  # 唯一集合名，互不干扰
    )
    return vectorstore


# ---------------- ⑤⑥ 检索 + 生成 ----------------
def answer(question: str, vectorstore: Chroma, history: list = None,k: int = 3):
    """检索出最相关的 k 段，连同问题一起交给 LLM 生成回答；同时返回参考来源"""
    # ⑤ 检索：把问题也向量化，去库里找最相似的 k 段
    retrieved = vectorstore.similarity_search(question, k=k)

    # 把检索到的内容拼成"资料"
    context = "\n\n".join(
        f"[资料{i + 1}] {doc.page_content}" for i, doc in enumerate(retrieved)
    ) 
    # 把历史对话拼成文字（没有历史就留空）
    history_text = ""
    if history:
        history_text = "\n".join(
            f"用户：{q}\n助手：{a}" for q, a in history
        )  
    

    # ⑥ 生成：写一个提示词，让 LLM 只根据资料回答，不许编造，并标注出处
    prompt = f"""请根据下面的资料回答用户问题。
要求：
1. 只依据资料回答；如果资料里没有答案，直接说"资料中未找到相关信息"。
2. 回答时在结尾用 [资料X] 标注你参考了哪几段。

对话历史：
{history_text}

资料：
{context}


用户问题：{question}

回答："""

    result = llm.invoke(prompt)
    return result.content, retrieved


# ---------------- 演示入口 ----------------
if __name__ == "__main__":
    # 先：加载文档 -> 切块 -> 建库
    docs = load_text_file("sample_data/handbook.txt")
    chunks = split_documents(docs)
    vectorstore = build_vectorstore(chunks)
    print("知识库构建完成，共切分", len(chunks), "段\n")

    # 再：提问
    question = "年假有几天？"
    answer_text, sources = answer(question, vectorstore)

    print("用户问题：", question)
    print("回答：", answer_text)
    print("\n—— 参考来源（系统实际检索到的段落）——")
    for i, doc in enumerate(sources, 1):
        print(f"[{i}] {doc.page_content[:80]}...")
