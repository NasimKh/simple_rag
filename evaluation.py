"""Creating a simple Evaluation metric and making it traceable via langsmith"""

from langchain_openai import ChatOpenAI
from langsmith import Client, traceable
from typing_extensions import Annotated, TypedDict
import json
from rag_engine import graph_creation

CORRECTNESS_PROMPT_PATH = "prompts/correctness.txt"
DATASET_NAME = "Evaluation_future_2025-10-19"

graph = graph_creation()
client = Client()
all_responses = []


def save_responses():
    with open("response/response.json", "w", encoding="utf-8") as f:
        json.dump(all_responses, f, indent=2)


@traceable()
def rag_bot(question: str) -> dict:
    """Creating a wrapper for LLM to be evaluated"""
    response = graph.invoke({"question": question})
    return response


def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> bool:
    """An evaluator for RAG answer accuracy"""
    answers = f"""\
QUESTION: {inputs['question']}
GROUND TRUTH ANSWER: {reference_outputs['answer']}
STUDENT ANSWER: {outputs['answer']}"""
    # Run evaluator
    grade = grader_llm.invoke(
        [
            {"role": "system", "content": correctness_instructions},
            {"role": "user", "content": answers},
        ]
    )
    return grade["correct"]


def target(inputs: dict) -> dict:
    """Runs the questions through  our rag pipline and returns only the answer"""
    response = rag_bot(inputs["question"])
    entry = {"question": inputs["question"], "answer": response["answer"]}
    all_responses.append(entry)
    return {"answer": response["answer"]}


# Grade output schema
class CorrectnessGrade(TypedDict):
    """Evaulation for Rag Answer Correcness"""

    explanation: Annotated[str, ..., "Explain your reasoning for the score"]
    correct: Annotated[bool, ..., "True if the answer is correct, False otherwise."]


# Golden Datasource
examples = [
    {
        "inputs": {"question": "How do I reset my password?"},
        "outputs": {
            "answer": "To reset your password, click 'Forgot Password' at login. You will receive a reset link via email."
        },
    },
    {
        "inputs": {"question": "Where can I generate an API key? "},
        "outputs": {
            "answer": "API keys can be generated in Account Settings > Developer Tools. "
        },
    },
    {
        "inputs": {"question": "What is the daily API limit for free accounts?"},
        "outputs": {
            "answer": "Free tier accounts are limited to 1000 requests/day. Paid tiers increase the quota."
        },
    },
    {
        "inputs": {"question": "I cannot log into my account, what should I do?"},
        "outputs": {
            "answer": "If you cannot access your account, use the 'Recover Account' option. Verification via email or 2FA may be required."
        },
    },
    {
        "inputs": {"question": "My password stopped working suddenly."},
        "outputs": {
            "answer": "Corporate accounts require password changes every 90 days. Expired passwords must be reset using 'Forgot Password'."
        },
    },
]

dataset = client.create_dataset(dataset_name=DATASET_NAME)
client.create_examples(dataset_id=dataset.id, examples=examples)

with open(CORRECTNESS_PROMPT_PATH, "r", encoding="utf-8") as file:
    correctness_instructions = file.read()

# Grader LLM
grader_llm = ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(
    CorrectnessGrade, method="json_schema", strict=True
)

experiment_results = client.evaluate(
    target,
    data=DATASET_NAME,
    evaluators=[correctness],
    experiment_prefix="rag-doc-correctness",
    metadata={"version": "2025-08-19, GPT JUDGE"},
)

save_responses()
