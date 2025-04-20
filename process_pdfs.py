# process_pdfs.py
import os
import fitz  # PyMuPDF
from tqdm import tqdm
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader


PDF_DIR = "/home/sinbad/Downloads/bad/pdfs"
TXT_DIR = "/home/sinbad/Downloads/bad/texts"

def pdf_to_txt(pdf_path, txt_path):
    doc = fitz.open(pdf_path)
    with open(txt_path, "w", encoding="utf-8") as f:
        for page in doc:
            f.write(page.get_text())
    doc.close()

def batch_convert_pdfs(pdf_folder, txt_folder):
    os.makedirs(txt_folder, exist_ok=True)
    for filename in tqdm(os.listdir(pdf_folder), desc="Converting PDFs"):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(pdf_folder, filename)
            txt_path = os.path.join(txt_folder, filename.replace(".pdf", ".txt"))
            pdf_to_txt(pdf_path, txt_path)

def create_index(txt_folder):
    print("\n🔍 Creating index using LlamaIndex...")
    documents = SimpleDirectoryReader(txt_folder).load_data()
    index = VectorStoreIndex.from_documents(documents)
    return index

if __name__ == "__main__":
    batch_convert_pdfs(PDF_DIR, TXT_DIR)
    index = create_index(TXT_DIR)
    index.storage_context.persist(persist_dir="./index_data")  # Save the index
    print("✅ Index created and saved.")