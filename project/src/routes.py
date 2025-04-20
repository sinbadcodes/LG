from fastapi import APIRouter, File, UploadFile, BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List
from services import process_pdf, get_session_history, build_qa_chain, ProcessingStatus, DocumentStatus
import os
import json
from datetime import datetime
import uuid

router = APIRouter()

# Pydantic Models
class ChatRequest(BaseModel):
    message: str = Field(..., description="User's message in English or Swahili")
    session_id: Optional[str] = Field(default="default", description="Session identifier")
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "How do I plant maize?",
                "session_id": "user123"
            }
        }

class ChatResponse(BaseModel):
    answer: str = Field(..., description="SHAMBA BOT's response")
    source_documents: Optional[List[str]] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "answer": "To plant maize, first prepare your soil well...",
                "source_documents": ["farming_guide.pdf", "maize_planting.pdf"]
            }
        }

docs_dir = 'documents'
db_dir = 'shamba_bot_db'

@router.get("/")
def read_root():
    return {"message": "Welcome to SHAMBA BOT API 🌱"}

@router.post("/upload",
    tags=["Document Management"],
    summary="Upload Agricultural Document")
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF file with agricultural content")
):
    """Upload and process agricultural PDF document."""
    if not file.filename.endswith('.pdf'):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are accepted"
        )
    
    try:
        document_id = str(uuid.uuid4())
        file_path = f"{docs_dir}/{document_id}_{file.filename}"
        
        # Save file
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        
        # Process in background
        background_tasks.add_task(process_pdf, file_path, document_id)
        
        return {
            "message": "Document upload started",
            "status": "processing",
            "document_id": document_id,
            "filename": file.filename
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@router.get("/documents/{document_id}/status",
    tags=["Document Management"],
    summary="Check Document Processing Status")
async def get_processing_status(document_id: str):
    """Get document processing status."""
    status_file = f"{docs_dir}/{document_id}_status.json"
    if not os.path.exists(status_file):
        raise HTTPException(
            status_code=404,
            detail="Document status not found"
        )
    
    with open(status_file, 'r') as f:
        return json.load(f)

@router.post("/chat",
    tags=["Chat"],
    summary="Chat with SHAMBA BOT",
    response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Non-streaming chat with SHAMBA BOT."""
    try:
        history = get_session_history(request.session_id)
        chain = build_qa_chain(streaming=False)
        
        response = chain.invoke({
            "input": request.message,
            "chat_history": history.messages
        })
        
        # Extract source documents
        source_documents = list(set([
            os.path.basename(doc.metadata.get('source', ''))
            for doc in response.get('context', [])
            if doc.metadata.get('source')
        ]))
        
        history.add_user_message(request.message)
        history.add_ai_message(response['answer'])
        
        return ChatResponse(
            answer=response['answer'],
            source_documents=source_documents
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@router.websocket("/ask/stream")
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
            
            async for chunk in chain.astream({
                "input": message,
                "chat_history": history.messages
            }):
                if "answer" in chunk:
                    await websocket.send_json({
                        "chunk": chunk["answer"]
                    })
                else:
                    print("Unexpected chunk structure:", chunk)
            
            history.add_user_message(message)
            history.add_ai_message(chunk.get("answer", ""))
            
            await websocket.send_json({"end": True})
    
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
    from services import embedding, Chroma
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