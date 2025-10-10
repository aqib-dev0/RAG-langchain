# RAG Application

A complete Retrieval-Augmented Generation (RAG) application built with Python and LangChain. This application can load documents, split them into chunks, generate embeddings, store them in a vector database, and answer queries based on the retrieved context.

## Features

- Document loading from local directories (supports PDF and text files)
- Document chunking with configurable size and overlap
- Embedding generation using OpenAI or local models (sentence-transformers)
- Vector storage using ChromaDB for persistence
- Query processing with relevant document retrieval
- Response generation using various LLM options (OpenAI, Claude, HuggingFace)
- Command-line interface for easy interaction
- Support for both commercial and free/local alternatives

## Project Structure

```
rag_app/
├── main.py                # Main entry point and CLI
├── .env                   # Environment variables
├── data/                  # Directory for documents
├── chroma_db/             # Vector database storage
└── src/
    ├── document_loader.py # Document loading module
    ├── embeddings.py      # Embedding generation module
    ├── llm.py             # Language model module
    ├── rag_pipeline.py    # Main RAG pipeline
    ├── text_splitter.py   # Text splitting module
    └── vector_store.py    # Vector database module
```

## Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd rag_app
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file with your API keys and configuration:
```
# API Keys
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key  # Optional for Claude models
HUGGINGFACE_API_TOKEN=your_huggingface_token  # Optional for HuggingFace models

# Optional: Custom API base URL (for proxy servers)
OPENAI_API_BASE=your_custom_api_base_url

# Default settings
DOCUMENTS_DIR=./data
CHROMA_DB_DIR=./chroma_db
EMBEDDING_MODEL=sentence-transformers
LLM_MODEL=openai
```

## Usage

### Ingesting Documents

To ingest documents into the RAG system:

```bash
python main.py ingest --documents_dir ./data
```

Options:
- `--documents_dir`: Directory containing documents to ingest (default: ./data)
- `--chroma_db_dir`: Directory to store the ChromaDB vector database (default: ./chroma_db)
- `--embedding_model`: Type of embedding model to use (choices: openai, sentence-transformers, default: sentence-transformers)
- `--chunk_size`: Size of document chunks (default: 1000)
- `--chunk_overlap`: Overlap between document chunks (default: 200)

### Querying the RAG System

To query the RAG system:

```bash
python main.py query "What is machine learning?"
```

Options:
- `--chroma_db_dir`: Directory containing the ChromaDB vector database (default: ./chroma_db)
- `--embedding_model`: Type of embedding model to use (choices: openai, sentence-transformers, default: sentence-transformers)
- `--llm_model`: Type of LLM to use (choices: openai, claude, huggingface, default: claude)
- `--k`: Number of documents to retrieve (default: 4)
- `--with_sources`: Include source information in the response
- `--system_message`: Optional system message for the LLM

### Examples

Ingest documents using sentence-transformers embeddings:
```bash
python main.py ingest --documents_dir ./data --embedding_model sentence-transformers
```

Query with OpenAI model:
```bash
python main.py query "What is RAG?" --llm_model openai
```

Query with Claude model and include sources:
```bash
python main.py query "How does RAG work?" --llm_model claude --with_sources
```

Query with HuggingFace model:
```bash
python main.py query "Explain machine learning" --llm_model huggingface
```

## Model Options

### Embedding Models

- **OpenAI**: Uses OpenAI's embedding models (requires API key)
  - Default model: text-embedding-3-small
  
- **Sentence-Transformers**: Uses local HuggingFace models
  - Default model: all-MiniLM-L6-v2
  - Runs locally, no API key required

### Language Models

- **OpenAI**: Uses OpenAI's chat models (requires API key)
  - Default model: gpt-3.5-turbo
  
- **Claude**: Uses Anthropic's Claude models (requires API key or custom API base)
  - Default model: claude-3-7-sonnet-latest
  
- **HuggingFace**: Uses models from HuggingFace Hub (some models require API token)
  - Default model: google/flan-t5-base
  - Can run locally for smaller models

## Customization

You can customize the application by:

1. Modifying the `.env` file to change default settings
2. Adding new document loaders in `document_loader.py`
3. Implementing additional embedding models in `embeddings.py`
4. Adding support for other LLMs in `llm.py`
5. Extending the RAG pipeline in `rag_pipeline.py`

## Troubleshooting

- **API Key Issues**: Ensure your API keys are correctly set in the `.env` file
- **Document Loading Errors**: Check that your documents are in a supported format
- **Embedding Errors**: Try using a different embedding model
- **LLM Errors**: Verify that you have access to the specified model
- **Vector Store Errors**: Check that the ChromaDB directory exists and is writable

## License

[MIT License](LICENSE)
