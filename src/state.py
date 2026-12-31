from typing import TypedDict, List, Optional
from langchain_core.documents import Document


class AgentState(TypedDict):
    # input
    original_query: str

    # step 1 output
    rewritten_query: str

    # step 2 output
    retrieved_docs: List[Document]
    relevance_score: float
    retry_count: int

    # step 3 output
    final_answer: str

    # control
    is_relevant: bool