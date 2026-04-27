import os
import json
import pandas as pd
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

def get_embeddings():
    provider = os.getenv("LLM_PROVIDER", "google").lower()
    if provider == "openai":
        return OpenAIEmbeddings()
    elif provider == "google":
        return GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    else:
        # Fallback to a local or default
        return OpenAIEmbeddings()

class VectorDBManager:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        self.embeddings = get_embeddings()
        self.vectorstore = None

    def initialize_db(self):
        """Load data from JSON/CSV and source_documents, then populate ChromaDB."""
        # 1. Load masters
        with open("company_master.json", "r", encoding="utf-8") as f:
            companies = json.load(f)
        
        with open("document_master.json", "r", encoding="utf-8") as f:
            documents_meta = json.load(f)

        # 2. Prepare Documents for Chroma
        all_docs = []
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

        for doc_meta in documents_meta:
            file_path = doc_meta["file_path"]
            if not os.path.exists(file_path):
                print(f"Warning: File {file_path} not found.")
                continue
            
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Create LangChain Document
            chunks = text_splitter.split_text(content)
            for i, chunk in enumerate(chunks):
                all_docs.append(Document(
                    page_content=chunk,
                    metadata={
                        "company_id": doc_meta["company_id"],
                        "document_id": doc_meta["document_id"],
                        "document_type": doc_meta["document_type"],
                        "version_date": doc_meta["version_date"],
                        "is_latest": doc_meta["is_latest"],
                        "chunk_index": i
                    }
                ))

        # 3. Create Vector Store
        print(f"Creating vector store with {len(all_docs)} chunks...")
        self.vectorstore = Chroma.from_documents(
            documents=all_docs,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        print("Vector store initialized successfully.")

    def get_vectorstore(self):
        if self.vectorstore is None:
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
        return self.vectorstore

    def query(self, company_id: str, query_text: str, k: int = 5):
        store = self.get_vectorstore()
        # Filter by company_id and optionally is_latest
        results = store.similarity_search(
            query_text,
            k=k,
            filter={"company_id": company_id}
        )
        return results

if __name__ == "__main__":
    manager = VectorDBManager()
    manager.initialize_db()
