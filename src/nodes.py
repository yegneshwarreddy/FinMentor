from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import (
    OLLAMA_BASE_URL, OLLAMA_MODEL,
    RELEVANCE_THRESHOLD, MAX_RETRIES
)
from src.retriever import get_retriever
from src.state import AgentState
from rich import print
from rich.table import Table
from rich.rule import Rule
from rich.console import Console

console = Console()
llm = ChatOllama(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL, temperature=0)
retriever = get_retriever()


# ─── NODE 1: Query Rewriter ───────────────────────────────────────────────────
def rewrite_query(state: AgentState) -> AgentState:
    console.print(Rule("[bold purple]Node 1 — Query Rewriter[/bold purple]"))

    print(f"  [dim]Input query :[/dim]  {state['original_query']}")
    print(f"  [dim]Status      :[/dim]  Sending to Mistral for rewrite...")

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a search query optimizer for a financial education vector database.

Your job: rewrite the user query into 5-8 specific keywords for vector search.

Rules:
- Output ONLY the keywords, nothing else
- No instructions, no sentences, no quotes
- Just plain keywords separated by spaces
- Include financial terms, synonyms, related concepts

Examples:
User: "what is SIP"
Output: SIP systematic investment plan mutual fund monthly instalment rupee cost averaging

User: "how does options work"  
Output: options trading call put strike price expiry premium buyer seller rights

User: "what is PE ratio"
Output: PE ratio price earnings valuation stock fundamental analysis intrinsic value"""),
        ("human", "User query: {query}\nOutput keywords:")
    ])

    chain = prompt | llm | StrOutputParser()
    rewritten = chain.invoke({"query": state["original_query"]})

    # strip quotes if Mistral adds them
    rewritten = rewritten.strip().strip('"').strip("'")

    print(f"  [dim]Output      :[/dim]  [cyan]{rewritten}[/cyan]")
    print(f"  [green]✓ Query rewrite complete[/green]\n")

    return {**state, "rewritten_query": rewritten}


# ─── NODE 2: Retrieve + Grade ─────────────────────────────────────────────────

def retrieve_and_grade(state: AgentState) -> AgentState:
    console.print(Rule("[bold cyan]Node 2 — Retrieve + Grade[/bold cyan]"))

    query = state["rewritten_query"]
    print(f"  [dim]Query used  :[/dim]  {query}")
    print(f"  [dim]Status      :[/dim]  Fetching top chunks from vector store...\n")

    docs = retriever.invoke(query)
    print(f"  [dim]Retrieved   :[/dim]  [cyan]{len(docs)}[/cyan] chunks from Chroma\n")

    grading_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are grading document relevance for a financial education assistant.

Score the chunk from 0.0 to 1.0 based on how useful it is for answering the query.

Scoring guide:
- 0.8 to 1.0 : chunk directly answers the query
- 0.6 to 0.8 : chunk is related and helpful
- 0.4 to 0.6 : chunk is partially related
- 0.0 to 0.4 : chunk is not relevant

Reply with ONLY a single float like 0.7 — no explanation, no text, just the number."""),
        ("human", "Query: {query}\n\nChunk: {chunk}\n\nScore:")
    ])

    grade_chain = grading_prompt | llm | StrOutputParser()

    # build rich table
    table = Table(
        show_header=True,
        header_style="bold dim",
        border_style="dim",
        expand=True
    )
    table.add_column("#",      width=3)
    table.add_column("Source", width=24)
    table.add_column("Preview", ratio=1)
    table.add_column("Score",  width=7, justify="right")

    scores = []
    for i, doc in enumerate(docs, 1):
        print(f"  [dim]Grading chunk {i}/{len(docs)}...[/dim]")

        raw = grade_chain.invoke({
            "query": query,
            "chunk": doc.page_content[:400]
        })

        # extract float robustly — Mistral sometimes adds extra text
        score = 0.5
        for token in raw.strip().split():
            try:
                score = float(token)
                score = max(0.0, min(1.0, score))  # clamp between 0 and 1
                break
            except ValueError:
                continue

        scores.append(score)
        source  = doc.metadata.get("source", "varsity")
        source  = source[-24:] if len(source) > 24 else source
        preview = doc.page_content[:80].replace("\n", " ") + "..."

        if score >= 0.7:
            score_str = f"[green]{score:.2f}[/green]"
        elif score >= 0.4:
            score_str = f"[yellow]{score:.2f}[/yellow]"
        else:
            score_str = f"[red]{score:.2f}[/red]"

        table.add_row(str(i), source, preview, score_str)

    console.print(table)

    avg_score   = sum(scores) / len(scores) if scores else 0.0
    is_relevant = avg_score >= RELEVANCE_THRESHOLD
    retry       = state.get("retry_count", 0)

    print(f"\n  [dim]Avg score   :[/dim]  [cyan]{avg_score:.2f}[/cyan]  (threshold: {RELEVANCE_THRESHOLD})")

    if is_relevant:
        print(f"  [green]✓ Chunks are relevant — moving to generation[/green]\n")
    else:
        if retry < MAX_RETRIES:
            print(f"  [yellow]✗ Score too low — will retry (attempt {retry + 1}/{MAX_RETRIES})[/yellow]\n")
        else:
            print(f"  [red]✗ Score too low — max retries reached, falling back[/red]\n")

    return {
        **state,
        "retrieved_docs":  docs,
        "relevance_score": avg_score,
        "is_relevant":     is_relevant,
        "retry_count":     retry
    }


# ─── NODE 3: Generate Answer ──────────────────────────────────────────────────

def generate_answer(state: AgentState) -> AgentState:
    console.print(Rule("[bold yellow]Node 3 — Generate Answer[/bold yellow]"))

    print(f"  [dim]Question    :[/dim]  {state['original_query']}")
    print(f"  [dim]Context from:[/dim]  {len(state['retrieved_docs'])} chunks")
    print(f"  [dim]Status      :[/dim]  Sending to Mistral for grounded generation...\n")

    context = "\n\n---\n\n".join([
        f"[Source: {doc.metadata.get('source', 'Varsity')}]\n{doc.page_content}"
        for doc in state["retrieved_docs"]
    ])

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are FINMENTOR AI, a financial education assistant
trained on Zerodha Varsity content for Indian markets.

Rules:
- Answer only from the provided context
- Cite the source/chapter for every key point
- If context is insufficient, say so honestly
- Keep answers clear and beginner-friendly
- Use Indian financial terminology (SIP, NAV, SEBI, NSE, BSE etc.)"""),
        ("human", """Context from Varsity:
{context}

Question: {question}

Provide a clear, cited answer:""")
    ])

    chain  = prompt | llm | StrOutputParser()
    answer = chain.invoke({
        "context":  context,
        "question": state["original_query"]
    })

    print(f"  [green]✓ Answer generated successfully[/green]\n")
    return {**state, "final_answer": answer}


# ─── FALLBACK ─────────────────────────────────────────────────────────────────

def fallback_answer(state: AgentState) -> AgentState:
    console.print(Rule("[bold red]Fallback — Insufficient Context[/bold red]"))
    print(f"  [red]Could not find relevant chunks after {MAX_RETRIES} retries.[/red]")
    print(f"  [dim]Returning honest fallback message.[/dim]\n")

    return {
        **state,
        "final_answer": (
            f"I couldn't find confident information in the Varsity docs "
            f"for: '{state['original_query']}'. "
            f"Please try rephrasing, or this topic may not be covered "
            f"in the loaded modules."
        )
    }