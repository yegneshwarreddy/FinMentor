from src.graph import build_graph
from src.state import AgentState
from rich import print
from rich.panel import Panel
from rich.prompt import Prompt


def run():
    print(Panel.fit(
        "[bold green]FINMENTOR Agentic RAG[/bold green]\n"
        "[dim]Powered by LangGraph + Ollama Mistral[/dim]",
        border_style="green"
    ))

    graph = build_graph()

    while True:
        query = Prompt.ask("\n[bold cyan]Ask FINMENTOR[/bold cyan]")
        if query.lower() in ("exit", "quit", "q"):
            print("[dim]Goodbye![/dim]")
            break

        initial_state: AgentState = {
            "original_query":  query,
            "rewritten_query": "",
            "retrieved_docs":  [],
            "relevance_score": 0.0,
            "retry_count":     0,
            "is_relevant":     False,
            "final_answer":    "",
        }

        result = graph.invoke(initial_state)

        print(Panel(
            result["final_answer"],
            title="[bold green]FINMENTOR Answer[/bold green]",
            border_style="green",
            padding=(1, 2)
        ))

        print(f"[dim]Relevance score: {result['relevance_score']:.2f} | "
              f"Retries: {result['retry_count']}[/dim]")


if __name__ == "__main__":
    run()