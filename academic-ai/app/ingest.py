import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_voyageai import VoyageAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = "./chroma_db"

def ingest_pdf(pdf_path: str, collection_name: str) -> Chroma:
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", "。", ".", " "]
    )
    chunks = splitter.split_documents(docs)
    print(f"[ingest] 共切分 {len(chunks)} 个 chunk")

    api_key = os.getenv("VOYAGE_API_KEY")
    if not api_key:
        raise ValueError("VOYAGE_API_KEY 未设置")

    embeddings = VoyageAIEmbeddings(
        model="voyage-3",
        api_key=api_key
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=CHROMA_DIR
    )
    print(f"[ingest] 已存入向量库，collection: {collection_name}")
    return vectorstore


def load_vectorstore(collection_name: str) -> Chroma:
    api_key = os.getenv("VOYAGE_API_KEY")
    if not api_key:
        raise ValueError("VOYAGE_API_KEY 未设置")

    embeddings = VoyageAIEmbeddings(
        model="voyage-3",
        api_key=api_key
    )

    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )