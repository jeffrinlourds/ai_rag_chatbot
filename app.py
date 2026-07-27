from fastapi import FastAPI
from pydantic import BaseModel
import platform
import time

from rag.qa_chain import get_chain

# Record application start time
START_TIME = time.time()

app = FastAPI(title="AI RAG Chatbot Backend")


class ChatRequest(BaseModel):
    message: str
    session_id: str
    memory_type: str = "buffer"


@app.post("/chat")
def chat(request: ChatRequest):
    chain = get_chain(
        session_id=request.session_id,
        memory_type=request.memory_type
    )

    response = chain.invoke({
        "query": request.message
    })

    return {
        "session_id": request.session_id,
        "reply": response["result"],
        "sources": [
            doc.metadata for doc in response.get("source_documents", [])
        ]
    }


# Existing root endpoint (unchanged)
@app.get("/")
def root():
    return {"status": "running"}


# New dedicated health endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AI RAG Chatbot Backend",
        "python_version": platform.python_version(),
        "uptime_seconds": round(time.time() - START_TIME, 2)
    }