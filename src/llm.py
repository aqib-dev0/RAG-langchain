"""
LLM Module

This module handles connecting to language models for generating responses.
It supports OpenAI models, Anthropic Claude models, and local/free alternatives using Hugging Face models.
"""

import os
import logging
from typing import List, Optional, Dict, Any, Union

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_community.llms import HuggingFaceHub
from langchain.llms.base import LLM
from langchain.schema import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain.docstore.document import Document

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class LanguageModelHandler:
    """Class for handling language models."""
    
    def __init__(
        self, 
        llm_model_type: str = "openai",
        openai_model_name: str = "gpt-3.5-turbo",
        claude_model_name: str = "claude-3-7-sonnet-latest",
        local_model_name: str = "google/flan-t5-base",
        openai_api_key: Optional[str] = None,
        openai_api_base: Optional[str] = None,
        anthropic_api_key: Optional[str] = None,
        huggingface_api_token: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1000
    ):
        """
        Initialize the LanguageModelHandler.
        
        Args:
            llm_model_type: Type of LLM to use (openai or huggingface).
            openai_model_name: Name of the OpenAI model.
            local_model_name: Name of the local/HuggingFace model.
            openai_api_key: OpenAI API key (if using OpenAI).
            openai_api_base: Custom OpenAI API base URL (if using a custom endpoint).
            huggingface_api_token: HuggingFace API token (if using HuggingFace Hub).
            temperature: Temperature for the LLM.
            max_tokens: Maximum number of tokens to generate.
        """
        self.llm_model_type = llm_model_type
        self.openai_model_name = openai_model_name
        self.local_model_name = local_model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Initialize the appropriate LLM
        if llm_model_type == "openai":
            # Use OpenAI
            if not openai_api_key:
                openai_api_key = os.environ.get("OPENAI_API_KEY")
                if not openai_api_key:
                    raise ValueError("OpenAI API key is required for OpenAI models")
            
            # Check for custom API base URL
            if not openai_api_base:
                openai_api_base = os.environ.get("OPENAI_API_BASE")
            
            logger.info(f"Initializing OpenAI LLM with model: {openai_model_name}")
            
            # Initialize with or without custom base URL
            if openai_api_base:
                logger.info(f"Using custom API base URL: {openai_api_base}")
                self.llm = ChatOpenAI(
                    model=openai_model_name,
                    openai_api_key=openai_api_key,
                    openai_api_base=openai_api_base,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
            else:
                self.llm = ChatOpenAI(
                    model=openai_model_name,
                    openai_api_key=openai_api_key,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
        
        elif llm_model_type == "claude":
            # Use Anthropic Claude
            # Check for OpenAI API key and custom API base URL
            if not openai_api_key:
                openai_api_key = os.environ.get("OPENAI_API_KEY")
                if not openai_api_key:
                    raise ValueError("OpenAI API key is required for Claude models with custom API base")
            
            # Check for custom API base URL (for proxy servers)
            if not openai_api_base:
                openai_api_base = os.environ.get("OPENAI_API_BASE")
                if not openai_api_base:
                    # If no custom API base, check for Anthropic API key
                    anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
                    if not anthropic_api_key:
                        raise ValueError("Either a custom API base URL or Anthropic API key is required for Claude models")
            
            logger.info(f"Initializing Claude LLM with model: {claude_model_name}")
            
            # Initialize with custom base URL if available
            if openai_api_base:
                logger.info(f"Using custom API base URL for Claude: {openai_api_base}")
                # Use OpenAI API key for custom API base URL that proxies to Claude
                self.llm = ChatOpenAI(
                    model=claude_model_name,
                    openai_api_key=openai_api_key,
                    openai_api_base=openai_api_base,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
            else:
                # Use native Anthropic API
                self.llm = ChatAnthropic(
                    model=claude_model_name,
                    anthropic_api_key=anthropic_api_key,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
        
        elif llm_model_type == "huggingface":
            # Use HuggingFace Hub
            if not huggingface_api_token:
                huggingface_api_token = os.environ.get("HUGGINGFACE_API_TOKEN")
                if not huggingface_api_token:
                    logger.warning("HuggingFace API token not provided. Some models may not be accessible.")
            
            logger.info(f"Initializing HuggingFace LLM with model: {local_model_name}")
            self.llm = HuggingFaceHub(
                repo_id=local_model_name,
                huggingfacehub_api_token=huggingface_api_token,
                model_kwargs={
                    "temperature": temperature,
                    "max_length": max_tokens
                }
            )
        
        else:
            logger.warning(f"Unknown LLM model type: {llm_model_type}. Using OpenAI.")
            
            if not openai_api_key:
                openai_api_key = os.environ.get("OPENAI_API_KEY")
                if not openai_api_key:
                    raise ValueError("OpenAI API key is required for OpenAI models")
            
            # Check for custom API base URL
            if not openai_api_base:
                openai_api_base = os.environ.get("OPENAI_API_BASE")
            
            self.llm_model_type = "openai"
            
            # Initialize with or without custom base URL
            if openai_api_base:
                self.llm = ChatOpenAI(
                    model=openai_model_name,
                    openai_api_key=openai_api_key,
                    openai_api_base=openai_api_base,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
            else:
                self.llm = ChatOpenAI(
                    model=openai_model_name,
                    openai_api_key=openai_api_key,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
    
    def get_llm(self) -> Union[ChatOpenAI, ChatAnthropic, HuggingFaceHub]:
        """
        Get the language model.
        
        Returns:
            The language model.
        """
        return self.llm
    
    def generate_response(
        self, 
        prompt: str, 
        context: Optional[str] = None,
        system_message: Optional[str] = None
    ) -> str:
        """
        Generate a response from the language model.
        
        Args:
            prompt: The prompt to send to the LLM.
            context: Optional context to include in the prompt.
            system_message: Optional system message to include.
            
        Returns:
            The generated response.
        """
        try:
            logger.info(f"Generating response using {self.llm_model_type}")
            
            if self.llm_model_type == "openai":
                # For OpenAI, we can use the chat format
                messages = []
                
                # Add system message if provided
                if system_message:
                    messages.append(SystemMessage(content=system_message))
                
                # Add context if provided
                if context:
                    full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}\n\nAnswer:"
                else:
                    full_prompt = f"Question: {prompt}\n\nAnswer:"
                
                messages.append(HumanMessage(content=full_prompt))
                
                response = self.llm.invoke(messages)
                return response.content
            
            else:
                # For other models, we use a text format
                if context:
                    if system_message:
                        full_prompt = f"{system_message}\n\nContext:\n{context}\n\nQuestion: {prompt}\n\nAnswer:"
                    else:
                        full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}\n\nAnswer:"
                else:
                    if system_message:
                        full_prompt = f"{system_message}\n\nQuestion: {prompt}\n\nAnswer:"
                    else:
                        full_prompt = f"Question: {prompt}\n\nAnswer:"
                
                response = self.llm.invoke(full_prompt)
                return response
        
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            raise
    
    def generate_rag_response(
        self, 
        query: str, 
        context_docs: List[Document],
        system_message: Optional[str] = None
    ) -> str:
        """
        Generate a response using RAG (Retrieval-Augmented Generation).
        
        Args:
            query: The query to answer.
            context_docs: List of Document objects to use as context.
            system_message: Optional system message to include.
            
        Returns:
            The generated response.
        """
        try:
            logger.info(f"Generating RAG response using {self.llm_model_type}")
            
            # Extract text from context documents
            context_text = "\n\n".join([doc.page_content for doc in context_docs])
            
            # Generate response with context
            response = self.generate_response(
                prompt=query,
                context=context_text,
                system_message=system_message
            )
            
            return response
        
        except Exception as e:
            logger.error(f"Error generating RAG response: {str(e)}")
            raise
