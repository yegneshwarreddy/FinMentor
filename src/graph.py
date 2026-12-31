from langgraph.graph import StateGraph, END
from src.state import AgentState
from src.nodes import rewrite_query, retrieve_and_grade, generate_answer, fallback_answer
from src.config import MAX_RETRIES


def should_retry_or_generate(state: AgentState) -> str:
    if state["is_relevant"]:
        return "generate"

    retry = state.get("retry_count", 0)
    if retry < MAX_RETRIES:
        return "rewrite"

    return "fallback"


def increment_retry(state: AgentState) -> AgentState:
    current = state.get("retry_count", 0)
    print(f"\n  [yellow]Retry {current + 1} of {MAX_RETRIES} — rewriting query...[/yellow]\n")
    return {**state, "retry_count": current + 1}


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("rewrite",   rewrite_query)
    graph.add_node("retrieve",  retrieve_and_grade)
    graph.add_node("generate",  generate_answer)
    graph.add_node("fallback",  fallback_answer)
    graph.add_node("increment", increment_retry)   # <-- new node

    graph.set_entry_point("rewrite")
    graph.add_edge("rewrite", "retrieve")

    graph.add_conditional_edges(
        "retrieve",
        should_retry_or_generate,
        {
            "generate": "generate",
            "rewrite":  "increment",   # go to increment first
            "fallback": "fallback",
        }
    )

    graph.add_edge("increment", "rewrite")   # then rewrite
    graph.add_edge("generate",  END)
    graph.add_edge("fallback",  END)

    return graph.compile()