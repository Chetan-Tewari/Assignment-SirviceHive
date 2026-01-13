"""
RAG Pipeline for AutoStream Knowledge Base
"""
import json
from typing import List, Dict
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class RAGPipeline:
    def __init__(self, knowledge_base_path: str = "knowledge_base.json"):
        """Initialize RAG pipeline with knowledge base"""
        self.knowledge_base_path = knowledge_base_path
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vectorstore = None
        self._load_knowledge_base()
    
    def _load_knowledge_base(self):
        """Load and process knowledge base"""
        # Load JSON knowledge base
        with open(self.knowledge_base_path, 'r', encoding='utf-8') as f:
            kb_data = json.load(f)
        
        # Convert to text documents
        documents = []
        
        # Add company info
        company_text = f"Company: {kb_data['company']['name']}. {kb_data['company']['description']}"
        documents.append(Document(page_content=company_text))
        
        # Add pricing info with more detail
        basic_plan = kb_data['pricing']['basic']
        basic_text = f"AutoStream Basic Plan: Price is {basic_plan['price']}. Features include: {', '.join(basic_plan['features'])}. The Basic Plan costs $29 per month and includes 10 videos per month with 720p resolution."
        documents.append(Document(page_content=basic_text))
        # Also add a simpler version for better matching
        documents.append(Document(page_content=f"Basic Plan: $29/month, 10 videos/month, 720p resolution"))
        
        pro_plan = kb_data['pricing']['pro']
        pro_text = f"AutoStream Pro Plan: Price is {pro_plan['price']}. Features include: {', '.join(pro_plan['features'])}. The Pro Plan costs $79 per month and includes unlimited videos, 4K resolution, and AI captions."
        documents.append(Document(page_content=pro_text))
        # Also add a simpler version for better matching
        documents.append(Document(page_content=f"Pro Plan: $79/month, Unlimited videos, 4K resolution, AI captions"))
        
        # Add policies
        policies_text = f"Policies: {kb_data['policies']['refund']}. {kb_data['policies']['support']}"
        documents.append(Document(page_content=policies_text))
        
        # Add features
        for feature_name, feature_desc in kb_data['features'].items():
            feature_text = f"{feature_name.replace('_', ' ').title()}: {feature_desc}"
            documents.append(Document(page_content=feature_text))
        
        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        split_docs = text_splitter.split_documents(documents)
        
        # Create vector store
        self.vectorstore = FAISS.from_documents(split_docs, self.embeddings)
    
    def retrieve(self, query: str, k: int = 3) -> List[Dict]:
        """Retrieve relevant information from knowledge base"""
        if self.vectorstore is None:
            return []
        
        docs = self.vectorstore.similarity_search(query, k=k)
        return [{"content": doc.page_content, "metadata": doc.metadata} for doc in docs]
    
    def get_context(self, query: str) -> str:
        """Get formatted context for RAG"""
        retrieved = self.retrieve(query)
        if not retrieved:
            return "No relevant information found."
        
        context_parts = [doc["content"] for doc in retrieved]
        return "\n".join(context_parts)
