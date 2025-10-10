"""
Embeddings Module

This module handles generating embeddings for document chunks.
It supports both OpenAI embeddings and local embeddings using sentence-transformers.
"""

import os
import logging
from typing import List, Optional, Dict, Any, Union

from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.embeddings.base import Embeddings

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """Class for generating embeddings for document chunks."""
    
    def __init__(
        self, 
        embedding_model_type: str = "sentence-transformers",
        openai_model_name: str = "text-embedding-3-small",
        local_model_name: str = "all-MiniLM-L6-v2",
        openai_api_key: Optional[str] = None,
        openai_api_base: Optional[str] = None
    ):
        """
        Initialize the EmbeddingGenerator.
        
        Args:
            embedding_model_type: Type of embedding model to use (openai or sentence-transformers).
            openai_model_name: Name of the OpenAI embedding model.
            local_model_name: Name of the local embedding model.
            openai_api_key: OpenAI API key (if using OpenAI embeddings).
            openai_api_base: Custom OpenAI API base URL (if using a custom endpoint).
        """
        self.embedding_model_type = embedding_model_type
        self.openai_model_name = openai_model_name
        self.local_model_name = local_model_name
        
        # Initialize the appropriate embedding model
        if embedding_model_type == "openai":
            # Use OpenAI embeddings
            if not openai_api_key:
                openai_api_key = os.environ.get("OPENAI_API_KEY")
                if not openai_api_key:
                    raise ValueError("OpenAI API key is required for OpenAI embeddings")
            
            # Check for custom API base URL
            if not openai_api_base:
                openai_api_base = os.environ.get("OPENAI_API_BASE")
            
            logger.info(f"Initializing OpenAI embeddings with model: {openai_model_name}")
            
            # Initialize with or without custom base URL
            if openai_api_base:
                logger.info(f"Using custom API base URL for embeddings: {openai_api_base}")
                self.embedding_model = OpenAIEmbeddings(
                    model=openai_model_name,
                    openai_api_key=openai_api_key,
                    openai_api_base=openai_api_base
                )
            else:
                self.embedding_model = OpenAIEmbeddings(
                    model=openai_model_name,
                    openai_api_key=openai_api_key
                )
        
        elif embedding_model_type == "sentence-transformers":
            # Use local HuggingFace embeddings
            logger.info(f"Initializing HuggingFace embeddings with model: {local_model_name}")
            self.embedding_model = HuggingFaceEmbeddings(
                model_name=local_model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )
        
        else:
            logger.warning(f"Unknown embedding model type: {embedding_model_type}. Using sentence-transformers.")
            self.embedding_model_type = "sentence-transformers"
            self.embedding_model = HuggingFaceEmbeddings(
                model_name=local_model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )
    
    def get_embedding_model(self) -> Embeddings:
        """
        Get the embedding model.
        
        Returns:
            The embedding model.
        """
        return self.embedding_model
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of texts to generate embeddings for.
            
        Returns:
            List of embeddings.
        """
        try:
            logger.info(f"Generating embeddings for {len(texts)} texts using {self.embedding_model_type}")
            embeddings = self.embedding_model.embed_documents(texts)
            logger.info(f"Generated {len(embeddings)} embeddings")
            return embeddings
        
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise
    
    def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generate embedding for a query.
        
        Args:
            query: Query text to generate embedding for.
            
        Returns:
            Query embedding.
        """
        try:
            logger.info(f"Generating query embedding using {self.embedding_model_type}")
            embedding = self.embedding_model.embed_query(query)
            return embedding
        
        except Exception as e:
            logger.error(f"Error generating query embedding: {str(e)}")
            raise
