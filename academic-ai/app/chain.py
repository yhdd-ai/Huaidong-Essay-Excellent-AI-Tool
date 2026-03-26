from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma

ACADEMIC_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""你是一位专业的学术写作助手，帮助留学生理解文献、辅助论文写作。

请基于以下文献内容回答问题。要求：
1. 使用准确的学术语言（中英文均可）
2. 尽量指出信息来源（如页码、章节）
3. 如果文献中没有相关内容，请明确说明

--- 文献内容 ---
{context}
--- 文献结束 ---

问题：{question}

回答："""
)

def create_qa_chain(vectorstore: Chroma) -> RetrievalQA:
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0.2,
        streaming=True
    )
    retriever = vectorstore.as_retriever(
        search_type="mmr",          # 最大边际相关性，避免重复召回
        search_kwargs={"k": 5, "fetch_k": 20}
    )
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": ACADEMIC_PROMPT}
    )
    return chain