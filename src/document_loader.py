"""
Document Loader Module

This module handles loading documents from a local directory.
It supports PDF documents and text files, and can be extended to support other document types.
"""

import os
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain.docstore.document import Document

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DocumentLoader:
    """Class for loading documents from a directory."""
    
    def __init__(self, documents_dir: str):
        """
        Initialize the DocumentLoader.
        
        Args:
            documents_dir: Path to the directory containing documents.
        """
        self.documents_dir = Path(documents_dir)
        if not self.documents_dir.exists():
            logger.warning(f"Directory {documents_dir} does not exist. Creating it.")
            self.documents_dir.mkdir(parents=True, exist_ok=True)
    
    def load_documents(self) -> List[Document]:
        """
        Load all PDF documents and text files from the specified directory.
        
        Returns:
            List of Document objects.
        """
        try:
            logger.info(f"Loading documents from {self.documents_dir}")
            
            # Load PDF documents
            pdf_loader = DirectoryLoader(
                str(self.documents_dir),
                glob="**/*.pdf",  # Load all PDFs, including in subdirectories
                loader_cls=PyPDFLoader,
                show_progress=True
            )
            
            # Load text files
            txt_loader = DirectoryLoader(
                str(self.documents_dir),
                glob="**/*.txt",  # Load all text files, including in subdirectories
                loader_cls=TextLoader,
                show_progress=True
            )
            
            # Combine documents from both loaders
            pdf_documents = pdf_loader.load()
            txt_documents = txt_loader.load()
            documents = pdf_documents + txt_documents
            
            logger.info(f"Loaded {len(documents)} document chunks from {self.documents_dir}")
            
            return documents
        
        except Exception as e:
            logger.error(f"Error loading documents: {str(e)}")
            raise
    
    def get_document_metadata(self) -> List[Dict[str, Any]]:
        """
        Get metadata for all PDF documents and text files in the directory.
        
        Returns:
            List of dictionaries containing document metadata.
        """
        try:
            metadata_list = []
            
            # Get PDF files
            pdf_files = list(self.documents_dir.glob("**/*.pdf"))
            # Get text files
            txt_files = list(self.documents_dir.glob("**/*.txt"))
            
            # Combine all files
            all_files = pdf_files + txt_files
            
            for file in all_files:
                relative_path = file.relative_to(self.documents_dir)
                metadata = {
                    "source": str(file),
                    "filename": file.name,
                    "relative_path": str(relative_path),
                    "file_type": file.suffix[1:],  # Remove the dot from extension
                    "file_size": file.stat().st_size,
                    "last_modified": file.stat().st_mtime
                }
                metadata_list.append(metadata)
            
            return metadata_list
        
        except Exception as e:
            logger.error(f"Error getting document metadata: {str(e)}")
            raise
