"""
RAG Pipeline Module

This module integrates all components into a complete RAG (Retrieval-Augmented Generation) pipeline.
It handles the entire process from loading documents to generating responses.
"""

import os
import logging
from typing import List, Optional, Dict, Any, Union
from pathlib import Path
from dotenv import load_dotenv

from langchain.docstore.document import Document

from src.document_loader import DocumentLoader
from src.text_splitter import DocumentSplitter
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.llm import LanguageModelHandler

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RAGPipeline:
    """Class for the complete RAG pipeline."""
    
    def __init__(
        self,
        documents_dir: str = "./data",
        chroma_db_dir: str = "./chroma_db",
        embedding_model_type: str = "sentence-transformers",
        llm_model_type: str = "openai",
        openai_api_key: Optional[str] = None,
        openai_api_base: Optional[str] = None,
        huggingface_api_token: Optional[str] = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        collection_name: str = "rag_documents",
        openai_embedding_model: str = "text-embedding-3-small",
        local_embedding_model: str = "all-MiniLM-L6-v2",
        openai_llm_model: str = "gpt-3.5-turbo",
        local_llm_model: str = "google/flan-t5-base",
        temperature: float = 0.7,
        max_tokens: int = 1000
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            documents_dir: Directory containing documents.
            chroma_db_dir: Directory to store the ChromaDB vector database.
            embedding_model_type: Type of embedding model to use (openai or sentence-transformers).
            llm_model_type: Type of LLM to use (openai or huggingface).
            openai_api_key: OpenAI API key.
            openai_api_base: Custom OpenAI API base URL.
            huggingface_api_token: HuggingFace API token.
            chunk_size: Size of document chunks.
            chunk_overlap: Overlap between document chunks.
            collection_name: Name of the ChromaDB collection.
            openai_embedding_model: Name of the OpenAI embedding model.
            local_embedding_model: Name of the local embedding model.
            openai_llm_model: Name of the OpenAI LLM model.
            local_llm_model: Name of the local LLM model.
            temperature: Temperature for the LLM.
            max_tokens: Maximum number of tokens for the LLM.
        """
        # Load environment variables
        load_dotenv()
        
        # Set parameters
        self.documents_dir = documents_dir
        self.chroma_db_dir = chroma_db_dir
        self.embedding_model_type = embedding_model_type
        self.llm_model_type = llm_model_type
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.openai_api_base = openai_api_base or os.environ.get("OPENAI_API_BASE")
        self.huggingface_api_token = huggingface_api_token or os.environ.get("HUGGINGFACE_API_TOKEN")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.collection_name = collection_name
        self.openai_embedding_model = openai_embedding_model
        self.local_embedding_model = local_embedding_model
        self.openai_llm_model = openai_llm_model
        self.local_llm_model = local_llm_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Initialize components
        self.document_loader = None
        self.document_splitter = None
        self.embedding_generator = None
        self.vector_store = None
        self.llm_handler = None
        
        # Initialize the pipeline
        self._initialize_pipeline()
    
    def _initialize_pipeline(self) -> None:
        """Initialize all components of the RAG pipeline."""
        try:
            logger.info("Initializing RAG pipeline components")
            
            # Initialize document loader
            self.document_loader = DocumentLoader(documents_dir=self.documents_dir)
            
            # Initialize document splitter
            self.document_splitter = DocumentSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
            
            # Initialize embedding generator
            self.embedding_generator = EmbeddingGenerator(
                embedding_model_type=self.embedding_model_type,
                openai_model_name=self.openai_embedding_model,
                local_model_name=self.local_embedding_model,
                openai_api_key=self.openai_api_key if self.embedding_model_type == "openai" else None,
                openai_api_base=self.openai_api_base if self.embedding_model_type == "openai" else None
            )
            
            # Get the embedding model
            embedding_model = self.embedding_generator.get_embedding_model()
            
            # Initialize vector store
            self.vector_store = VectorStore(
                embedding_model=embedding_model,
                persist_directory=self.chroma_db_dir,
                collection_name=self.collection_name
            )
            
            # Initialize LLM handler
            self.llm_handler = LanguageModelHandler(
                llm_model_type=self.llm_model_type,
                openai_model_name=self.openai_llm_model,
                local_model_name=self.local_llm_model,
                openai_api_key=self.openai_api_key if self.llm_model_type == "openai" else None,
                openai_api_base=self.openai_api_base if self.llm_model_type == "openai" else None,
                huggingface_api_token=self.huggingface_api_token if self.llm_model_type == "huggingface" else None,
                anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY") if self.llm_model_type == "claude" else None,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            logger.info("RAG pipeline components initialized successfully")
        
        except Exception as e:
            logger.error(f"Error initializing RAG pipeline: {str(e)}")
            raise
    
    def ingest_documents(self) -> None:
        """
        Ingest documents into the RAG pipeline.
        
        This method loads documents, splits them into chunks, generates embeddings,
        and stores them in the vector database.
        """
        try:
            logger.info("Starting document ingestion process")
            
            # Load documents
            documents = self.document_loader.load_documents()
            logger.info(f"Loaded {len(documents)} documents")
            
            # Split documents into chunks
            split_documents = self.document_splitter.split_documents(documents)
            logger.info(f"Split documents into {len(split_documents)} chunks")
            
            # Create or load vector store
            self.vector_store.create_or_load_vector_store()
            
            # Add documents to vector store
            self.vector_store.add_documents(split_documents)
            logger.info("Documents added to vector store")
            
            # Get collection stats
            stats = self.vector_store.get_collection_stats()
            logger.info(f"Vector store collection stats: {stats}")
            
            logger.info("Document ingestion completed successfully")
        
        except Exception as e:
            logger.error(f"Error ingesting documents: {str(e)}")
            raise
    
    def query(
        self, 
        query: str, 
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None,
        system_message: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Query the RAG pipeline.
        
        Args:
            query: Query text.
            k: Number of documents to retrieve.
            filter: Filter to apply to the search.
            system_message: Optional system message for the LLM.
            
        Returns:
            Dictionary containing the query, retrieved documents, and generated response.
        """
        try:
            logger.info(f"Processing query: {query}")
            
            # Retrieve relevant documents
            relevant_docs = self.vector_store.similarity_search(
                query=query,
                k=k,
                filter=filter
            )
            logger.info(f"Retrieved {len(relevant_docs)} relevant documents")
            
            # Generate response using RAG
            response = self.llm_handler.generate_rag_response(
                query=query,
                context_docs=relevant_docs,
                system_message=system_message
            )
            logger.info("Generated response using RAG")
            
            # Prepare result
            result = {
                "query": query,
                "relevant_documents": relevant_docs,
                "response": response
            }
            
            return result
        
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            raise
    
    def query_with_sources(
        self, 
        query: str, 
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None,
        system_message: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Query the RAG pipeline and include source information.
        
        Args:
            query: Query text.
            k: Number of documents to retrieve.
            filter: Filter to apply to the search.
            system_message: Optional system message for the LLM.
            
        Returns:
            Dictionary containing the query, retrieved documents with sources, and generated response.
        """
        try:
            logger.info(f"Processing query with sources: {query}")
            
            # Retrieve relevant documents with scores
            relevant_docs_with_scores = self.vector_store.similarity_search_with_score(
                query=query,
                k=k,
                filter=filter
            )
            logger.info(f"Retrieved {len(relevant_docs_with_scores)} relevant documents with scores")
            
            # Extract documents and prepare source information
            relevant_docs = []
            sources = []
            
            for doc, score in relevant_docs_with_scores:
                relevant_docs.append(doc)
                
                # Extract source information from metadata
                source_info = {
                    "content": doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content,
                    "metadata": doc.metadata,
                    "score": score
                }
                sources.append(source_info)
            
            # Generate response using RAG
            response = self.llm_handler.generate_rag_response(
                query=query,
                context_docs=relevant_docs,
                system_message=system_message
            )
            logger.info("Generated response using RAG with sources")
            
            # Prepare result
            result = {
                "query": query,
                "relevant_documents": relevant_docs,
                "sources": sources,
                "response": response
            }
            
            return result
        
        except Exception as e:
            logger.error(f"Error processing query with sources: {str(e)}")
            raise
