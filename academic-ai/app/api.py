import os, shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.ingest import ingest_pdf, load_vectorstore
from app.chain import create_qa_chain

app = FastAPI(title="Academic AI API")
UPLOAD_DIR = "./uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── 上传 PDF ──────────────────────────────────────────
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...), user_id: str = "default"):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "只支持 PDF 文件")

    save_path = f"{UPLOAD_DIR}/{user_id}_{file.filename}"
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    vectorstore = ingest_pdf(save_path, collection_name=f"user_{user_id}")
    count = vectorstore._collection.count()
    return {"status": "ok", "filename": file.filename, "chunks": count}

# ── RAG 问答 ──────────────────────────────────────────
class AskRequest(BaseModel):
    question: str
    user_id: str = "default"

@app.post("/ask")
async def ask(req: AskRequest):
    try:
        vs = load_vectorstore(f"user_{req.user_id}")
    except Exception:
        raise HTTPException(404, "请先上传 PDF 文件")

    chain = create_qa_chain(vs)
    result = chain.invoke({"query": req.question})

    sources = [
        {"page": doc.metadata.get("page", "?"), "snippet": doc.page_content[:120]}
        for doc in result["source_documents"]
    ]
    return {"answer": result["result"], "sources": sources}