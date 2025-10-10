#!/usr/bin/env python3
"""
RAG Application Main Module

This is the main entry point for the RAG application.
It provides a command-line interface for interacting with the RAG pipeline.
"""

import os
import sys
import argparse
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path
from dotenv import load_dotenv

from src.rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('rag_app.log')
    ]
)
logger = logging.getLogger(__name__)

def setup_argparse() -> argparse.ArgumentParser:
    """
    Set up command-line argument parser.
    
    Returns:
        ArgumentParser object.
    """
    parser = argparse.ArgumentParser(
        description="RAG (Retrieval-Augmented Generation) Application",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest documents
  python main.py ingest --documents_dir ./data
  
  # Query the RAG system
  python main.py query "What is machine learning?"
  
  # Query with sources
  python main.py query "What is machine learning?" --with_sources
  
  # Use local models
  python main.py query "What is machine learning?" --embedding_model sentence-transformers --llm_model huggingface
"""
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")
    
    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into the RAG system")
    ingest_parser.add_argument(
        "--documents_dir",
        type=str,
        default="./data",
        help="Directory containing documents to ingest"
    )
    ingest_parser.add_argument(
        "--chroma_db_dir",
        type=str,
        default="./chroma_db",
        help="Directory to store the ChromaDB vector database"
    )
    ingest_parser.add_argument(
        "--embedding_model",
        type=str,
        choices=["openai", "sentence-transformers"],
        default="sentence-transformers",
        help="Type of embedding model to use"
    )
    ingest_parser.add_argument(
        "--chunk_size",
        type=int,
        default=1000,
        help="Size of document chunks"
    )
    ingest_parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=200,
        help="Overlap between document chunks"
    )
    
    # Query command
    query_parser = subparsers.add_parser("query", help="Query the RAG system")
    query_parser.add_argument(
        "query",
        type=str,
        help="Query text"
    )
    query_parser.add_argument(
        "--chroma_db_dir",
        type=str,
        default="./chroma_db",
        help="Directory containing the ChromaDB vector database"
    )
    query_parser.add_argument(
        "--embedding_model",
        type=str,
        choices=["openai", "sentence-transformers"],
        default="sentence-transformers",
        help="Type of embedding model to use"
    )
    query_parser.add_argument(
        "--llm_model",
        type=str,
        choices=["openai", "claude", "huggingface"],
        default="claude",
        help="Type of LLM to use"
    )
    query_parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Number of documents to retrieve"
    )
    query_parser.add_argument(
        "--with_sources",
        action="store_true",
        help="Include source information in the response"
    )
    query_parser.add_argument(
        "--system_message",
        type=str,
        help="Optional system message for the LLM"
    )
    
    return parser

def ingest_documents(args: argparse.Namespace) -> None:
    """
    Ingest documents into the RAG system.
    
    Args:
        args: Command-line arguments.
    """
    try:
        logger.info("Starting document ingestion")
        
        # Create RAG pipeline
        rag_pipeline = RAGPipeline(
            documents_dir=args.documents_dir,
            chroma_db_dir=args.chroma_db_dir,
            embedding_model_type=args.embedding_model,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap
        )
        
        # Ingest documents
        rag_pipeline.ingest_documents()
        
        logger.info("Document ingestion completed successfully")
        print("Documents ingested successfully!")
    
    except Exception as e:
        logger.error(f"Error ingesting documents: {str(e)}")
        print(f"Error: {str(e)}")
        sys.exit(1)

def query_rag(args: argparse.Namespace) -> None:
    """
    Query the RAG system.
    
    Args:
        args: Command-line arguments.
    """
    try:
        logger.info(f"Querying RAG system: {args.query}")
        
        # Create RAG pipeline
        rag_pipeline = RAGPipeline(
            chroma_db_dir=args.chroma_db_dir,
            embedding_model_type=args.embedding_model,
            llm_model_type=args.llm_model
        )
        
        # Query the RAG system
        if args.with_sources:
            result = rag_pipeline.query_with_sources(
                query=args.query,
                k=args.k,
                system_message=args.system_message
            )
            
            # Print response
            print("\n" + "="*80)
            print("QUERY:")
            print(args.query)
            print("\n" + "="*80)
            print("RESPONSE:")
            print(result["response"])
            print("\n" + "="*80)
            print("SOURCES:")
            
            for i, source in enumerate(result["sources"]):
                print(f"\n[{i+1}] Score: {source['score']:.4f}")
                print(f"    Content: {source['content']}")
                if "source" in source["metadata"]:
                    print(f"    Source: {source['metadata']['source']}")
                if "page" in source["metadata"]:
                    print(f"    Page: {source['metadata']['page']}")
        
        else:
            result = rag_pipeline.query(
                query=args.query,
                k=args.k,
                system_message=args.system_message
            )
            
            # Print response
            print("\n" + "="*80)
            print("QUERY:")
            print(args.query)
            print("\n" + "="*80)
            print("RESPONSE:")
            print(result["response"])
        
        logger.info("Query processed successfully")
    
    except Exception as e:
        logger.error(f"Error querying RAG system: {str(e)}")
        print(f"Error: {str(e)}")
        sys.exit(1)

def main() -> None:
    """Main entry point for the RAG application."""
    try:
        # Load environment variables
        load_dotenv()
        
        # Parse command-line arguments
        parser = setup_argparse()
        args = parser.parse_args()
        
        # Execute the appropriate command
        if args.command == "ingest":
            ingest_documents(args)
        elif args.command == "query":
            query_rag(args)
        else:
            parser.print_help()
            sys.exit(1)
    
    except Exception as e:
        logger.error(f"Unhandled error: {str(e)}")
        print(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
