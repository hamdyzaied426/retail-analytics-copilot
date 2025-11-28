import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import click
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from agent.graph_hybrid import RetailAnalyticsCopilot

console = Console()


def load_questions(batch_file: str) -> List[Dict[str, Any]]:
    """Load questions from a JSONL file."""
    questions: List[Dict[str, Any]] = []
    with open(batch_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            questions.append(json.loads(line))
    return questions


def save_results(results: List[Dict[str, Any]], out_file: str) -> None:
    """Save results to a JSONL file."""
    with open(out_file, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


def format_output(question_id: str, agent_result: Dict[str, Any]) -> Dict[str, Any]:
    """Format agent result in the expected assignment shape."""
    return {
        "id": question_id,
        "final_answer": agent_result.get("final_answer"),
        "sql": agent_result.get("sql", ""),
        "confidence": agent_result.get("confidence", 0.0),
        "explanation": (agent_result.get("explanation") or "")[:200],
        "citations": agent_result.get("citations", []),
    }


@click.command()
@click.option("--batch", required=True, help="Input JSONL file with questions")
@click.option("--out", required=True, help="Output JSONL file for results")
@click.option("--db", default="data/northwind.sqlite", help="Path to SQLite database")
@click.option("--docs", default="docs", help="Path to docs directory")
@click.option(
    "--model",
    default="phi3.5:3.8b-mini-instruct-q4_K_M",
    help="Ollama model name, e.g. phi3.5:3.8b-mini-instruct-q4_K_M",
)
@click.option("--verbose", is_flag=True, help="Show detailed output for each question")
def main(batch: str, out: str, db: str, docs: str, model: str, verbose: bool) -> None:
    """
    Retail Analytics Copilot - Batch CLI.

    Reads questions from --batch (JSONL), runs the agent,
    and writes answers to --out (JSONL).
    """
    script_dir = Path(__file__).parent

    db_path = script_dir / db
    docs_path = script_dir / docs
    batch_path = Path(batch) if Path(batch).is_absolute() else script_dir / batch
    out_path = Path(out) if Path(out).is_absolute() else script_dir / out

    if not db_path.exists():
        console.print(f"[red]Error: Database not found at {db_path}[/red]")
        sys.exit(1)

    if not docs_path.exists():
        console.print(f"[red]Error: Docs directory not found at {docs_path}[/red]")
        sys.exit(1)

    if not batch_path.exists():
        console.print(f"[red]Error: Batch file not found at {batch_path}[/red]")
        sys.exit(1)

    console.print("[bold blue]Retail Analytics Copilot[/bold blue]")
    console.print(f"Database: {db_path}")
    console.print(f"Docs: {docs_path}")
    console.print(f"Model: {model}")
    console.print()

    questions = load_questions(str(batch_path))
    console.print(f"Loaded {len(questions)} questions from {batch_path}")
    console.print()

    console.print("[yellow]Initializing agent...[/yellow]")
    try:
        agent = RetailAnalyticsCopilot(
            db_path=str(db_path),
            docs_path=str(docs_path),
            model_name=model,
        )
        console.print("[green]Agent initialized successfully[/green]")
    except Exception as e:
        console.print(f"[red]Error initializing agent: {e}[/red]")
        sys.exit(1)

    console.print()

    results: List[Dict[str, Any]] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Processing questions...", total=len(questions))

        for i, q in enumerate(questions):
            question_id = q.get("id", f"q{i}")
            question_text = q.get("question", "")
            format_hint = q.get("format_hint", "str")

            progress.update(task, description=f"[{i+1}/{len(questions)}] {question_id}")

            if verbose:
                console.print(
                    f"\n[bold]Question {i+1} ({question_id}):[/bold] {question_text}"
                )

            try:
                agent_result = agent.run(
                    question=question_text,
                    format_hint=format_hint,
                )

                if verbose:
                    sql_query = agent_result.get("sql") or ""
                    console.print(
                        f"[cyan]SQL:[/cyan] {sql_query or '<no SQL (RAG-only or failed routing)>'}"
                    )

                    trace = agent_result.get("trace") or []
                    exec_msgs = [t for t in trace if t.get("node") == "executor"]
                    if exec_msgs:
                        console.print(
                            f"[magenta]DB:[/magenta] {exec_msgs[-1].get('message', '')}"
                        )

                output = format_output(question_id, agent_result)

                if verbose:
                    console.print(f"[green]Answer:[/green] {output['final_answer']}")
                    console.print(
                        f"[dim]Confidence: {output['confidence']:.2f}[/dim]"
                    )

            except Exception as e:
                console.print(f"[red]Error processing {question_id}: {e}[/red]")
                output = {
                    "id": question_id,
                    "final_answer": None,
                    "sql": "",
                    "confidence": 0.0,
                    "explanation": f"Error: {str(e)}",
                    "citations": [],
                }

            results.append(output)
            progress.advance(task)

    save_results(results, str(out_path))
    console.print()
    console.print(f"[green]Results saved to {out_path}[/green]")

    table = Table(title="Results Summary")
    table.add_column("ID", style="cyan")
    table.add_column("Answer", style="green")
    table.add_column("Confidence", justify="right")

    for r in results:
        ans = r.get("final_answer")
        answer_str = "" if ans is None else str(ans)
        short_answer = answer_str[:50] + ("..." if len(answer_str) > 50 else "")
        table.add_row(
            r["id"],
            short_answer,
            f"{r['confidence']:.2f}",
        )

    console.print(table)


if __name__ == "__main__":
    main()
