"""This module is responsible for creating the endpoint and exposing
the solution via a simple FastAPI endpoint /ask?query=
"""

import logging

from fastapi import FastAPI

from rag_engine import graph_creation

app = FastAPI()
graph = graph_creation()


@app.get("/")
async def root():
    return {"message": "RAG API is running"}


@app.get("/ask")
async def answer_query(query=""):
    """Uses the graph to return the structure response with sources"""
    if query == "":
        logging.info("empty query was detected")
        return "empty query was detected."
    else:
        response = graph.invoke({"question": query})
        sources = [
            (doc.metadata["source"], doc.metadata["title"])
            for doc in response["context"]
        ]
        structured_response = {"answer": response["answer"], "source_citation": sources}
        return structured_response
