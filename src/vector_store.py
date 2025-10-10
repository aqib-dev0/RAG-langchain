"""
Vector Store Module

This module handles storing and retrieving vectors using ChromaDB.
It provides functionality to create a vector database, add documents to it,
and retrieve documents based on similarity to a query.
"""

import os
import logging
from typing import List, Optional, Dict, Any, Union
from pathlib import Path

from langchain.docstore.document import Document
from langchain_chroma import Chroma
from langchain.embeddings.base import Embeddings

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class VectorStore:
    """Class for storing and retrieving vectors using ChromaDB."""
    
    def __init__(
        self, 
        embedding_model: Embeddings,
        persist_directory: str = "./chroma_db",
        collection_name: str = "rag_documents"
    ):
        """
        Initialize the VectorStore.
        
        Args:
            embedding_model: The embedding model to use.
            persist_directory: Directory to persist the vector store.
            collection_name: Name of the collection in the vector store.
        """
        self.embedding_model = embedding_model
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        
        # Create the persist directory if it doesn't exist
        if not self.persist_directory.exists():
            logger.info(f"Creating persist directory: {persist_directory}")
            self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize the vector store
        self.vector_store = None
    
    def create_or_load_vector_store(self) -> Chroma:
        """
        Create a new vector store or load an existing one.
        
        Returns:
            The vector store.
        """
        try:
            logger.info(f"Creating or loading vector store from {self.persist_directory}")
            
            # Check if the vector store already exists
            if self._vector_store_exists():
                logger.info(f"Loading existing vector store from {self.persist_directory}")
                self.vector_store = Chroma(
                    persist_directory=str(self.persist_directory),
                    embedding_function=self.embedding_model,
                    collection_name=self.collection_name
                )
            else:
                logger.info(f"Creating new vector store at {self.persist_directory}")
                self.vector_store = Chroma(
                    persist_directory=str(self.persist_directory),
                    embedding_function=self.embedding_model,
                    collection_name=self.collection_name
                )
            
            return self.vector_store
        
        except Exception as e:
            logger.error(f"Error creating or loading vector store: {str(e)}")
            raise
    
    def _vector_store_exists(self) -> bool:
        """
        Check if the vector store already exists.
        
        Returns:
            True if the vector store exists, False otherwise.
        """
        # Check if the persist directory exists and contains Chroma files
        chroma_files = list(self.persist_directory.glob("chroma-*"))
        return len(chroma_files) > 0
    
    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add.
        """
        try:
            if self.vector_store is None:
                self.create_or_load_vector_store()
            
            logger.info(f"Adding {len(documents)} documents to vector store")
            self.vector_store.add_documents(documents)
            
            # Persist the vector store
            self.vector_store.persist()
            logger.info(f"Vector store persisted to {self.persist_directory}")
        
        except Exception as e:
            logger.error(f"Error adding documents to vector store: {str(e)}")
            raise
    
    def similarity_search(
        self, 
        query: str, 
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Perform a similarity search on the vector store.
        
        Args:
            query: Query text to search for.
            k: Number of results to return.
            filter: Filter to apply to the search.
            
        Returns:
            List of Document objects similar to the query.
        """
        try:
            if self.vector_store is None:
                self.create_or_load_vector_store()
            
            logger.info(f"Performing similarity search for query: {query}")
            results = self.vector_store.similarity_search(
                query=query,
                k=k,
                filter=filter
            )
            
            logger.info(f"Found {len(results)} similar documents")
            return results
        
        except Exception as e:
            logger.error(f"Error performing similarity search: {str(e)}")
            raise
    
    def similarity_search_with_score(
        self, 
        query: str, 
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[tuple[Document, float]]:
        """
        Perform a similarity search on the vector store and return scores.
        
        Args:
            query: Query text to search for.
            k: Number of results to return.
            filter: Filter to apply to the search.
            
        Returns:
            List of tuples containing Document objects and their similarity scores.
        """
        try:
            if self.vector_store is None:
                self.create_or_load_vector_store()
            
            logger.info(f"Performing similarity search with scores for query: {query}")
            results = self.vector_store.similarity_search_with_score(
                query=query,
                k=k,
                filter=filter
            )
            
            logger.info(f"Found {len(results)} similar documents with scores")
            return results
        
        except Exception as e:
            logger.error(f"Error performing similarity search with scores: {str(e)}")
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store collection.
        
        Returns:
            Dictionary containing collection statistics.
        """
        try:
            if self.vector_store is None:
                self.create_or_load_vector_store()
            
            # Get the Chroma collection
            collection = self.vector_store._collection
            
            # Get collection count
            count = collection.count()
            
            # Get collection metadata
            metadata = {
                "collection_name": self.collection_name,
                "persist_directory": str(self.persist_directory),
                "document_count": count
            }
            
            return metadata
        
        except Exception as e:
            logger.error(f"Error getting collection stats: {str(e)}")
            raise
