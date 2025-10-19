
## 🛠️ Installation

### Prerequisites

- Python 3.12+
- Virtual environment (recommended)


1. **Create and activate virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
Create a .env file and add the following info: 

```bash
MISTRAL_API_KEY=your_mistral_api_key_here
LANGSMITH_API_KEY=your_langsmith_api_key_here
OPENAI_API_KEY= your_openai_key  # Optional 
LANGCHAIN_TRACING_V2=true  # Optional, for LangSmith tracing
```

## 🚀 Quick Start

### 1. Build the Vector Store

First, create your vector database from your documents:

```bash
python vectore_store.py
```

### 2. Start the API Server

```bash
# Option 1: Using main.py
python main.py

# Option 2: Using fastapi dev
fastapi dev fast_api.py
```

### 3. Test the API


By directly openeing the following in your browser : 
http://localhost:8000/ask?query=%20my%20password%20stopped%20working 

Or test with curl:
```bash
curl "http://localhost:8000/ask?query=%20my%20password%20stopped%20working"
```

## 📚 API Endpoints

### GET /ask
Query the RAG system with a question.

**Parameters:**
- `query` (string): Your question

**Response:**
```json
{
  "answer": "To reset your password, click 'Forgot Password' at login...",
  "source_citation": [
    ["doc_id_1", "Password Reset"],
  ]
}
```

### GET /
Health check endpoint.

**Response:**
```json
{
  "message": "RAG API is running"
}
```

## 🔧 Configuration

### Model Configuration

The system uses the following default settings:

- **LLM Model**: `mistral-large-latest`
- **Temperature**: `0` (deterministic responses)
- **Vector Store**: FAISS with 1 retrieval documents
- **Embeddings**: Mistral AI embeddings

### Customization

You can modify these settings in `rag_engine.py`:

```python
llm = ChatMistralAI(
    model="mistral-large-latest",  # Change model here
    temperature=0,                  # Adjust creativity
)
```
Or If you prefer to use openai use this instead : 

```python
llm = ChatOpenAI(model="gpt-4o", temperature=0)
```

## 📊 Evaluation

The project includes an evaluation framework:

### Run Evaluation

```bash
python evaluation.py
```

### Evaluation Metrics

- **Correctness**: Measures factual accuracy against ground truth

### View Results

Results are automatically logged to LangSmith dashboard (if configured).

## 📦 Dependencies
See requirements.txt 

### README
Readme file is AI generated.