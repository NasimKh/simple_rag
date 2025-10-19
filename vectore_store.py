"""Ingest docs, generate embeddings, and store them in a Faiss Vector Database"""

import logging
import os

from dotenv import load_dotenv
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter

load_dotenv()
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")
os.environ["USER_AGENT"] = "myagent"
VECTOR_STORE_PATH = "vectore_store"
CSV_PATH = "documents/customer_support_kb.csv"


def load_csv_data(file_path):
    """Creates Documents from CSV File"""
    loader = CSVLoader(
        file_path=file_path,
        source_column="doc_id",
        metadata_columns=["title", "doc_id"],
        csv_args={"delimiter": ","},
    )
    docs = loader.load()
    return docs


def create_embeddings():
    """creating the embeddings"""
    embeddings = MistralAIEmbeddings(model="mistral-embed", api_key=MISTRAL_API_KEY)
    return embeddings


def create_vector_store():
    """creating the vector store"""
    embeddings = create_embeddings()
    documents = load_csv_data(CSV_PATH)
    # Since the Documents are very small there is no need to create the text splitter.
    text_splitter = CharacterTextSplitter(chunk_size=1000)
    all_splits = text_splitter.split_documents(documents)
    vector_db = FAISS.from_documents(all_splits, embeddings)
    vector_db.save_local(VECTOR_STORE_PATH)
    logging.info("vector was created successfully at %s", VECTOR_STORE_PATH)
    return vector_db


def get_retriever(vectore_db):
    """creating the retriever"""
    retriever = vectore_db.as_retriever(search_kwargs={"k": 1})
    return retriever


def vector_loader():
    """Loads the vectore store locally"""
    embeddings = create_embeddings()
    vectore_store = FAISS.load_local(
        VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True
    )
    return vectore_store


if __name__ == "__main__":
    vector_store = create_vector_store()
