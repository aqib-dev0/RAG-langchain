#!/usr/bin/env python3
"""
Simple RAG Example

This script demonstrates how to use the RAG pipeline programmatically.
"""

import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

# Add the parent directory to the path so we can import the src modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Main function to demonstrate the RAG pipeline."""
    # Load environment variables
    load_dotenv()
    
    # Define paths
    documents_dir = "./data"
    chroma_db_dir = "./chroma_db"
    
    # Create RAG pipeline with default settings (using sentence-transformers for embeddings and OpenAI for LLM)
    rag_pipeline = RAGPipeline(
        documents_dir=documents_dir,
        chroma_db_dir=chroma_db_dir,
        embedding_model_type="sentence-transformers",  # Use "openai" for OpenAI embeddings
        llm_model_type="openai"  # Use "huggingface" for local/free alternatives
    )
    
    # Check if we need to ingest documents
    if not Path(chroma_db_dir).exists() or not list(Path(chroma_db_dir).glob("chroma-*")):
        print("Ingesting documents...")
        rag_pipeline.ingest_documents()
        print("Documents ingested successfully!")
    else:
        print("Using existing vector store...")
    
    # Example queries
    queries = [
        "What is machine learning?",
        "Explain the concept of deep learning",
        "How does reinforcement learning work?"
    ]
    
    # Process each query
    for query in queries:
        print(f"\n\n{'='*80}")
        print(f"QUERY: {query}")
        print(f"{'='*80}")
        
        # Get response
        result = rag_pipeline.query(query=query, k=4)
        
        print("\nRESPONSE:")
        print(result["response"])
        
        # Get response with sources
        result_with_sources = rag_pipeline.query_with_sources(query=query, k=4)
        
        print("\nSOURCES:")
        for i, source in enumerate(result_with_sources["sources"]):
            print(f"\n[{i+1}] Score: {source['score']:.4f}")
            print(f"    Content: {source['content']}")
            if "source" in source["metadata"]:
                print(f"    Source: {source['metadata']['source']}")
            if "page" in source["metadata"]:
                print(f"    Page: {source['metadata']['page']}")

if __name__ == "__main__":
    main()
