"""
Text Splitter Module

This module handles splitting documents into appropriate chunks for embedding and retrieval.
It provides different text splitting strategies optimized for RAG applications.
"""

import logging
from typing import List, Optional, Dict, Any

from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_text_splitters import MarkdownHeaderTextSplitter

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DocumentSplitter:
    """Class for splitting documents into chunks."""
    
    def __init__(
        self, 
        chunk_size: int = 1000, 
        chunk_overlap: int = 200,
        splitter_type: str = "recursive"
    ):
        """
        Initialize the DocumentSplitter.
        
        Args:
            chunk_size: The size of each chunk in characters.
            chunk_overlap: The overlap between chunks in characters.
            splitter_type: The type of splitter to use (recursive, character, markdown).
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter_type = splitter_type
        
        # Initialize the appropriate text splitter based on the type
        if splitter_type == "recursive":
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""],
                length_function=len
            )
        elif splitter_type == "character":
            self.text_splitter = CharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separator="\n"
            )
        elif splitter_type == "markdown":
            # First split by headers, then by chunks
            self.headers_splitter = MarkdownHeaderTextSplitter(
                headers_to_split_on=[
                    ("#", "header_1"),
                    ("##", "header_2"),
                    ("###", "header_3"),
                ]
            )
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
        else:
            logger.warning(f"Unknown splitter type: {splitter_type}. Using recursive splitter.")
            self.splitter_type = "recursive"
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of Document objects to split.
            
        Returns:
            List of Document objects after splitting.
        """
        try:
            logger.info(f"Splitting {len(documents)} documents using {self.splitter_type} splitter")
            
            if self.splitter_type == "markdown":
                # For markdown, we need to first split by headers, then by chunks
                split_docs = []
                for doc in documents:
                    # First split by headers
                    header_split_docs = self.headers_splitter.split_text(doc.page_content)
                    # Then split by chunks
                    for header_doc in header_split_docs:
                        # Preserve metadata from original document and add header metadata
                        metadata = {**doc.metadata, **header_doc.metadata}
                        header_doc.metadata = metadata
                    
                    # Further split by chunk size
                    chunk_split_docs = self.text_splitter.split_documents(header_split_docs)
                    split_docs.extend(chunk_split_docs)
            else:
                # For other splitter types, just use the text splitter directly
                split_docs = self.text_splitter.split_documents(documents)
            
            logger.info(f"Split documents into {len(split_docs)} chunks")
            
            # Add chunk index to metadata
            for i, doc in enumerate(split_docs):
                doc.metadata["chunk_index"] = i
            
            return split_docs
        
        except Exception as e:
            logger.error(f"Error splitting documents: {str(e)}")
            raise
