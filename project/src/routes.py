from fastapi import APIRouter, File, UploadFile, BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from .services import process_pdf, get_session_history, build_qa_chain, ProcessingStatus, DocumentStatus
import os
import json
from datetime import datetime
import uuid

router = APIRouter()
app = FastAPI()

# Define a directory for PDF storage
PDF_DIR = "/home/sinbad/Downloads/bad/pdfs"
# Define base URL for PDF access
PDF_BASE_URL = "/pdfs"  # This should match your static files mount path

app.mount("/pdfs", StaticFiles(directory=PDF_DIR), name="pdfs")

# Pydantic Models
class ChatRequest(BaseModel):
    message: str = Field(..., description="User's message in English or Swahili")
    session_id: Optional[str] = Field(default="default", description="Session identifier")
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "what is freedom of speech",
                "session_id": "user123"
            }
        }

class DocumentInfo(BaseModel):
    name: str
    url: str

class ChatResponse(BaseModel):
    answer: str = Field(..., description="Lawguard's response")
    source_documents: Optional[List[DocumentInfo]] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "answer": "you have a right to express your opinion on the matter.",
                "source_documents": [
                    {"name": "document1.pdf", "url": "/pdfs/document1.pdf"},
                    {"name": "document2.pdf", "url": "/pdfs/document2.pdf"}
                ]
            }
        }

docs_dir = 'texts'
db_dir = 'lawguard_db'

@router.get("/")
def read_root():
    return {"message": "Welcome to LawGuard API"}


@router.post("/chat",
    tags=["Chat"],
    summary="Chat Lawguard",
    response_model=ChatResponse)
async def chat(request: ChatRequest, req: Request):
    """Non-streaming chat with lawguard."""
    try:
        history = get_session_history(request.session_id)
        chain = build_qa_chain(streaming=False)
        
        response = chain.invoke({
            "input": request.message,
            "chat_history": history.messages
        })
        
        # Extract source documents and create URLs
        source_docs = []
        document_names = list(set([
            os.path.basename(doc.metadata.get('source', ''))
            for doc in response.get('context', [])
            if doc.metadata.get('source')
        ]))
        
        # Create document info with URLs
        base_url = str(req.base_url)
        for doc_name in document_names:
            if doc_name:
                doc_url = f"{PDF_BASE_URL}/{doc_name}"
                source_docs.append(DocumentInfo(name=doc_name, url=doc_url))
        
        history.add_user_message(request.message)
        history.add_ai_message(response['answer'])
        
        return ChatResponse(
            answer=response['answer'],
            source_documents=source_docs
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


class WebSocketResponse(BaseModel):
    chunk: Optional[str] = None
    end: Optional[bool] = None
    error: Optional[str] = None
    source_documents: Optional[List[DocumentInfo]] = None

@router.websocket("/chat/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            message = data.get("message")
            session_id = data.get("session_id", "default")
            
            if not message:
                await websocket.send_json({"error": "Message required"})
                continue
            
            history = get_session_history(session_id)
            chain = build_qa_chain(streaming=True)
            
            final_chunk = None
            source_docs = []
            
            async for chunk in chain.astream({
                "input": message,
                "chat_history": history.messages
            }):
                if "answer" in chunk:
                    await websocket.send_json({
                        "chunk": chunk["answer"]
                    })
                    final_chunk = chunk
                else:
                    print("Unexpected chunk structure:", chunk)
            
            # After streaming is complete, extract source documents
            if final_chunk and "context" in final_chunk:
                document_names = list(set([
                    os.path.basename(doc.metadata.get('source', ''))
                    for doc in final_chunk.get("context", [])
                    if doc.metadata.get('source')
                ]))
                
                # Create document info with URLs
                for doc_name in document_names:
                    if doc_name:
                        doc_url = f"{PDF_BASE_URL}/{doc_name}"
                        source_docs.append({"name": doc_name, "url": doc_url})
            
            history.add_user_message(message)
            if final_chunk:
                history.add_ai_message(final_chunk.get("answer", ""))
            
            await websocket.send_json({
                "end": True,
                "source_documents": source_docs
            })
    
    except WebSocketDisconnect:
        print("WebSocket connection disconnected")
    except Exception as e:
        print("Error:", str(e))
        await websocket.send_json({"error": str(e)})

@router.get("/health",
    tags=["System"],
    summary="Health Check")
async def health_check():
    """Check system health."""
    from .services import embedding, Chroma
    try:
        db = Chroma(persist_directory=db_dir, embedding_function=embedding)
        collection = db.get()
        document_count = len(set([
            meta.get('document_id') 
            for meta in collection['metadatas'] 
            if meta and 'document_id' in meta
        ]))
        
        return {
            "status": "healthy",
            "database": "connected",
            "total_chunks": len(collection['ids']),
            "total_documents": document_count,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )