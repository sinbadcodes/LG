from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from .prompts import qa_prompt  # Import prompt from prompts.py
from enum import Enum
import os
import json
from datetime import datetime
from pydantic import BaseModel, Field
from typing import Dict, Optional, List
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Pydantic Models
class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

class ProcessingStatus(BaseModel):
    status: DocumentStatus
    message: str
    document_id: Optional[str] = None
    chunks_processed: Optional[int] = None
    error: Optional[str] = None

# Initialize LLM and embeddings
openai_api_key = os.getenv("OPENAI_API_KEY")
llm = ChatOpenAI(
    api_key=openai_api_key,
    model="gpt-4-turbo-preview",
    temperature=0.5,
)

streaming_llm = ChatOpenAI(
    api_key=openai_api_key,
    model="gpt-4-turbo-preview",
    temperature=0.5,
    streaming=True
)

embedding = OpenAIEmbeddings(
    api_key=openai_api_key,
    model="text-embedding-3-large",
    dimensions=1536
)


# Chat history storage
chat_stores = {}
docs_dir = 'texts'
db_dir = 'lawguard_db'

def get_session_history(session_id: str) -> ChatMessageHistory:
    """Get or create chat history for a session."""
    if session_id not in chat_stores:
        chat_stores[session_id] = ChatMessageHistory()
    return chat_stores[session_id]

def update_processing_status(document_id: str, status: ProcessingStatus):
    """Update document processing status."""
    status_file = f"{docs_dir}/{document_id}_status.json"
    with open(status_file, 'w') as f:
        json.dump(status.dict(), f)

async def process_pdf(file_path: str, document_id: str) -> ProcessingStatus:
    """Process PDF and generate embeddings."""
    try:
        # Update status to processing
        update_processing_status(document_id, ProcessingStatus(
            status=DocumentStatus.PROCESSING,
            message="Loading PDF document",
            document_id=document_id
        ))

        # Load PDF
        loader = PyPDFLoader(file_path)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        documents = loader.load_and_split(text_splitter)
        
        if not documents:
            raise ValueError("No content found in PDF")
            
        # Filter for agricultural content
        law_terms = [
        # English terms
        'law', 'justice', 'court', 'judge', 'jury', 'plaintiff', 'defendant', 'trial', 
        'appeal', 'verdict', 'sentence', 'crime', 'offense', 'punishment', 'bail', 
        'warrant', 'contract', 'evidence', 'testimony', 'prosecution', 'defense', 
        'attorney', 'lawyer', 'advocate', 'rights', 'freedom', 'obligation', 'duty', 
        'constitution', 'legislation', 'regulation', 'statute', 'act', 'ordinance', 
        'amendment', 'clause', 'article', 'petition', 'motion', 'injunction', 
        'litigation', 'arbitration', 'mediation', 'settlement', 'compensation',
        'damages', 'tort', 'negligence', 'liability', 'property', 'ownership', 
        'theft', 'robbery', 'assault', 'murder', 'fraud', 'corruption', 'bribery',
        'witness', 'oath', 'affidavit', 'summons', 'subpoena', 'custody', 'appeal',
        'tribunal', 'jurisdiction', 'penalty', 'probation', 'parole', 'detention',
        'incarceration', 'human rights', 'civil rights', 'criminal law', 'civil law',
        'family law', 'commercial law', 'international law', 'constitutional law',

        # Swahili terms
        'sheria', 'haki', 'mahakama', 'jaji', 'baraza', 'mlalamikaji', 'mtuhumiwa',
        'kesi', 'rufaa', 'uamuzi', 'hukumu', 'uhalifu', 'kosa', 'adhabu', 'dhamana',
        'hati ya kukamatwa', 'mkataba', 'ushahidi', 'ushuhuda', 'mashtaka', 
        'utetezi', 'wakili', 'mwanasheria', 'mtetezi', 'haki', 'uhuru', 'wajibu', 
        'katiba', 'sheria ndogo', 'kanuni', 'ibara', 'marekebisho', 'kipengele', 
        'maombi', 'ombi', 'amri', 'mgogoro', 'upatanisho', 'usaluhishi', 
        'fidia', 'madai', 'uzembe', 'uwajibikaji', 'mali', 'umiliki', 
        'wizi', 'unyang’anyi', 'shambulio', 'mauaji', 'utapeli', 'ufisadi', 
        'rushwa', 'shahidi', 'kiapo', 'taarifa ya kiapo', 'wito', 'amri ya mahakama', 
        'kuzuiliwa', 'utaratibu', 'mahakama ya rufaa', 'eneo la mamlaka', 'adhabu', 
        'uhuru wa masharti', 'uhuru wa muda', 'kifungo', 'haki za binadamu', 
        'haki za kiraia', 'sheria ya jinai', 'sheria ya kiraia', 'sheria ya familia',
        'sheria ya biashara', 'sheria ya kimataifa', 'sheria ya kikatiba'
    ]

        
        law_docs = [
            doc for doc in documents 
            if any(term in doc.page_content.lower() for term in law_terms)
        ]
        
        if not law_docs:
            raise ValueError("No agricultural content found in document")
        
        update_processing_status(document_id, ProcessingStatus(
            status=DocumentStatus.PROCESSING,
            message="Generating embeddings",
            document_id=document_id
        ))

        # Prepare texts and metadata
        texts = [doc.page_content for doc in law_docs]
        metadatas = [{
            "document_id": document_id,
            "chunk_id": i,
            "source": os.path.basename(file_path),
            "date_processed": datetime.now().isoformat()
        } for i in range(len(law_docs))]
        
        # Add to vector store
        db = Chroma(
            persist_directory=db_dir,
            embedding_function=embedding
        )
        
        # Using add_texts instead of add_documents
        db.add_texts(
            texts=texts,
            metadatas=metadatas,
            ids=[f"{document_id}_chunk_{i}" for i in range(len(texts))]
        )
        
        status = ProcessingStatus(
            status=DocumentStatus.COMPLETED,
            message="Document processed successfully",
            document_id=document_id,
            chunks_processed=len(law_docs)
        )
        update_processing_status(document_id, status)
        return status
        
    except Exception as e:
        error_status = ProcessingStatus(
            status=DocumentStatus.FAILED,
            message="Processing failed",
            document_id=document_id,
            error=str(e)
        )
        update_processing_status(document_id, error_status)
        raise e

def build_qa_chain(streaming: bool = False):
    
    db = Chroma(
        persist_directory=db_dir,
        embedding_function=embedding
    )
    retriever = db.as_retriever(
        search_kwargs={"k": 3}
    )
    
    selected_llm = streaming_llm if streaming else llm
    document_chain = create_stuff_documents_chain(selected_llm, qa_prompt)
    
    return create_retrieval_chain(retriever, document_chain)