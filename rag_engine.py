"""Creating the RagPipeline"""

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph
from typing_extensions import List, TypedDict

from vectore_store import get_retriever, vector_loader

load_dotenv()
PROMPT_PATH = "prompts/prompt.txt"
VECTOR_STORE_PATH = "vectore_store"


def prompt_loader(file_path):
    """loads the prompt file"""
    with open(file_path, "r", encoding="utf-8") as file:
        template_string = file.read()
    prompt_template = PromptTemplate.from_template(template_string)
    return prompt_template


# llm = ChatMistralAI(
#     model="mistral-large-latest",
#     temperature=0,
# )
# if you prefer to use gpt-40 uncomment .
llm = ChatOpenAI(model="gpt-4o", temperature=0)

vector_store = vector_loader()
prompt = prompt_loader(PROMPT_PATH)


class State(TypedDict):
    """create a stateclass for rag ingestion"""

    question: str
    context: List[Document]
    answer: str


def retrieve(state: State):
    """Retrieval steps , Retrieves the relevant context"""
    retriever = get_retriever(vector_store)
    retrieved_docs = retriever.invoke(state["question"])
    return {"context": retrieved_docs}


def generate(state: State):
    """Adds Context to prompt and sends it to llm to get an answer."""
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    messages = prompt.invoke({"question": state["question"], "context": docs_content})
    response = llm.invoke(messages)
    return {"answer": response.content}


def graph_creation():
    """Creates graph steps."""
    graph_builder = StateGraph(State).add_sequence([retrieve, generate])
    graph_builder.add_edge(START, "retrieve")
    graph = graph_builder.compile()
    return graph
