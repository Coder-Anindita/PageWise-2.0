"""
eval_pipeline.py — Score the WHOLE RAG pipeline (retriever + generator together)
with the "RAG triad", using DeepEval.

The component evals tested each part on its own:
    eval_retriever.py -> retriever only (with ideal answers)
    eval_generator.py -> generator only (with ideal context)
This one runs our real LangGraph pipeline, exactly like the app does:

    question -> retrieve (real chunks from Qdrant) -> generate (real answer)

The RAG triad: three checks, one for each link in the chain.
None of them needs an ideal answer, so any question works.

                 question
                ↙        ↘
     (1) Contextual     (3) Answer
         relevancy          relevancy
              ↓               ↑
        retrieved  ──(2)──►  answer
         chunks   Faithfulness

    (1) Contextual relevancy: "are the retrieved chunks about the question, or noise?"
        The judge splits the chunks into statements and checks each one against the question.
        score = relevant statements / all statements
        (tests the retriever: how much junk reaches the generator)

    (2) Faithfulness: "is every claim in the answer backed by the retrieved chunks?"
        score = supported claims / all claims
        (tests the generator on REAL, noisier chunks, not the ideal context)

    (3) Answer relevancy: "does the final answer address the question?"
        score = relevant statements / all statements
        (tests the whole pipeline from the user's point of view)

Plus our own free checks (no LLM), same as in eval_generator.py:
    - citations in the "[file, page N]" format the UI understands
    - trap questions (answer not in the notes): did it say "I don't know"?

Questions: we reuse the questions of both golden datasets (50 in total).
The ideal answers / ideal context are NOT used here, only the questions.
To make a run cheaper, remove one of the files from QUESTION_FILES below.

Run from the project root (with 50 questions: 50 answer calls + about 300 judge calls,
roughly $0.80-1.00; much less on a re-run, because unchanged answers reuse cached scores):
    python -m evaluations.eval_pipeline
"""

import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from deepeval import evaluate
from deepeval.evaluate.configs import CacheConfig, DisplayConfig
from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app.core.config import settings
from app.graph.workflow import graph

# The same small helpers the generator eval uses (citations, "I don't know", colours)
from evaluations.eval_generator import citations_ok, colour, average, remove_citations, said_i_dont_know

RESULTS_FOLDER = Path("evaluations/results")

# Where the questions come from: {short name: dataset file}
# The short name goes in front of each question id, e.g. "retriever-14", "generator-23".
QUESTION_FILES = {
    "retriever": Path("evaluations/datasets/os_goldens.json"),
    "generator": Path("evaluations/datasets/os_generator_goldens.json"),
}

# A score at or above this counts as "passed" in DeepEval's report.
# It only affects the pass/fail labels; the scores we compare stay the same.
THRESHOLD = 0.5

# rich prints coloured tables and panels in the terminal (it comes with DeepEval)
console = Console()


# ---------------------------------------------------------------------------
# Step 1: load the questions
# ---------------------------------------------------------------------------
def load_questions() -> list[dict]:
    """
    Read the questions from every file in QUESTION_FILES.

    Returns e.g.
        [{"name": "retriever-1", "dataset": "retriever", "type": "multi", "question": "How does ..."},
         ...
         {"name": "generator-23", "dataset": "generator", "type": "not_in_context", "question": "How does ..."}]
    """
    questions = []
    for dataset, path in QUESTION_FILES.items():
        for golden in json.loads(path.read_text(encoding="utf-8")):
            questions.append({
                "name": f"{dataset}-{golden['id']}",
                "dataset": dataset,
                "type": golden["type"],
                "question": golden["question"],
            })
    return questions


# ---------------------------------------------------------------------------
# Step 2: run the real pipeline and build a DeepEval test case
# ---------------------------------------------------------------------------
def build_test_case(item: dict) -> LLMTestCase:
    """
    Run our LangGraph pipeline for one question, exactly like the app does.

    graph.invoke() returns the final state:
        {"question": "...", "chunks": [5 retrieved Documents], "answer": "... [OS_Full_Notes.pdf, page 16]"}
    """
    # A new chat id for every question, so the questions can't affect each other
    config = {"configurable": {"thread_id": f"eval-{uuid4()}"}}
    state = graph.invoke({"question": item["question"]}, config)
    chunks = state["chunks"]
    answer = state["answer"]

    return LLMTestCase(
        name=item["name"],
        input=item["question"],
        # The judge sees the answer WITHOUT citations (citations would count as
        # off-topic statements for answer relevancy). We check citations ourselves.
        actual_output=remove_citations(answer),
        retrieval_context=[chunk.page_content for chunk in chunks],   # real chunks, best first
        # metadata is not used by the metrics; DeepEval hands it back with the results
        metadata={
            **item,                 # name, dataset, type, question
            "full_answer": answer,  # with citations, saved in our JSON
            "retrieved_chunk_ids": [chunk.metadata["chunk_id"] for chunk in chunks],
        },
    )


# ---------------------------------------------------------------------------
# Step 4: turn DeepEval's results into our own numbers
# ---------------------------------------------------------------------------
def read_result(test_result) -> dict:
    """Pull the three triad scores and reasons out of one DeepEval test result."""
    scores = {metric.name: metric for metric in test_result.metrics_data}
    context_relevancy = scores["Contextual Relevancy"]
    faithfulness = scores["Faithfulness"]
    answer_relevancy = scores["Answer Relevancy"]

    meta = test_result.metadata
    answer = meta["full_answer"]
    return {
        "name": meta["name"],
        "dataset": meta["dataset"],
        "type": meta["type"],
        "question": meta["question"],
        "answer": answer,
        "retrieved_chunk_ids": meta["retrieved_chunk_ids"],
        "said_i_dont_know": said_i_dont_know(answer),
        "citations_ok": citations_ok(answer),
        "context_relevancy": context_relevancy.score,
        "faithfulness": faithfulness.score,
        "answer_relevancy": answer_relevancy.score,
        "context_relevancy_reason": context_relevancy.reason,
        "faithfulness_reason": faithfulness.reason,
        "answer_relevancy_reason": answer_relevancy.reason,
        "cost": sum((m.evaluation_cost or 0) for m in (context_relevancy, faithfulness, answer_relevancy)),
    }


def make_summary(results: list[dict]) -> dict:
    """
    Average the three triad scores: overall (answerable questions only), then per dataset.
    Trap questions and citations get their own lines.
    """
    answerable = [r for r in results if r["type"] != "not_in_context"]
    traps = [r for r in results if r["type"] == "not_in_context"]

    groups = {"overall": answerable}
    for dataset in QUESTION_FILES:
        groups[f"{dataset} questions"] = [r for r in answerable if r["dataset"] == dataset]

    summary = {
        name: {
            "context_relevancy": average([r["context_relevancy"] for r in group]),
            "faithfulness": average([r["faithfulness"] for r in group]),
            "answer_relevancy": average([r["answer_relevancy"] for r in group]),
            "count": len(group),
        }
        for name, group in groups.items()
        if group   # skip a dataset if it was removed from QUESTION_FILES
    }
    summary["traps"] = {
        "said_i_dont_know": sum(r["said_i_dont_know"] for r in traps),   # True counts as 1
        "count": len(traps),
        "names": [r["name"] for r in traps],
    }
    summary["citations"] = {
        "ok": sum(r["citations_ok"] for r in answerable),
        "count": len(answerable),
        "bad": [r["name"] for r in answerable if not r["citations_ok"]],
    }
    return summary


# ---------------------------------------------------------------------------
# Step 5: our decorative summary at the very end
# ---------------------------------------------------------------------------
def print_report(summary: dict, results: list[dict], minutes: float, json_path: Path):
    # Table 1: the RAG triad averages (answerable questions only)
    scores_table = Table(title="RAG triad (answerable questions)", title_style="bold")
    scores_table.add_column("Questions")
    scores_table.add_column("Count", justify="right")
    scores_table.add_column("Context relevancy", justify="right")
    scores_table.add_column("Faithfulness", justify="right")
    scores_table.add_column("Answer relevancy", justify="right")
    for name, scores in summary.items():
        if name in ("traps", "citations"):
            continue
        scores_table.add_row(
            f"[bold]{name}[/]" if name == "overall" else name,
            str(scores["count"]),
            colour(scores["context_relevancy"]),
            colour(scores["faithfulness"]),
            colour(scores["answer_relevancy"]),
        )

    # Table 2: trap questions. Passed = it said "I don't know" instead of guessing
    traps_table = Table(title="Trap questions (answer is NOT in the notes)", title_style="bold")
    traps_table.add_column("Question id")
    traps_table.add_column("Question")
    traps_table.add_column("Said \"I don't know\"?", justify="center")
    for r in results:
        if r["type"] == "not_in_context":
            verdict = "[green]yes[/]" if r["said_i_dont_know"] else "[red]no, it guessed[/]"
            traps_table.add_row(r["name"], r["question"][:50] + "...", verdict)

    # Table 3: the 5 weakest answerable questions (lowest sum of the three scores)
    answerable = [r for r in results if r["type"] != "not_in_context"]
    weakest = sorted(answerable, key=lambda r: r["context_relevancy"] + r["faithfulness"] + r["answer_relevancy"])[:5]
    weakest_table = Table(title="Weakest 5 questions", title_style="bold")
    weakest_table.add_column("Question id")
    weakest_table.add_column("Question")
    weakest_table.add_column("Ctx rel.", justify="right")
    weakest_table.add_column("Faithful", justify="right")
    weakest_table.add_column("Ans rel.", justify="right")
    for r in weakest:
        weakest_table.add_row(r["name"], r["question"][:45] + "...", colour(r["context_relevancy"]),
                              colour(r["faithfulness"]), colour(r["answer_relevancy"]))

    citations = summary["citations"]
    if citations["ok"] == citations["count"]:
        citation_line = f"[green]Citations in UI format: {citations['ok']}/{citations['count']}[/]"
    else:
        citation_line = (f"[red]Citations in UI format: {citations['ok']}/{citations['count']}[/]  "
                         f"(check {citations['bad']} in the JSON file)")

    traps = summary["traps"]
    settings_line = (f"CHUNK_SIZE={settings.CHUNK_SIZE}  CHUNK_OVERLAP={settings.CHUNK_OVERLAP}  "
                     f"TOP_K={settings.TOP_K}  generator={settings.LLM_MODEL}  judge={settings.LLM_MODEL}")
    footer = (f"Traps passed: {traps['said_i_dont_know']}/{traps['count']}   "
              f"Judge cost: ${sum(r['cost'] for r in results):.3f}   "
              f"Time: {minutes:.1f} min   Saved: {json_path}")

    console.print()
    console.print(Panel.fit(settings_line, title="[bold]PageWise pipeline evaluation (RAG triad)[/]",
                            border_style="green"))
    console.print(scores_table)
    console.print(traps_table)
    console.print(weakest_table)
    console.print(citation_line)
    console.print(f"[dim]{footer}[/]")
    console.print("[dim]Read the full answers and reasons in the JSON file to see WHY a score is low.[/]")


if __name__ == "__main__":
    started = datetime.now()
    questions = load_questions()

    console.print(f"Running the full pipeline for {len(questions)} questions...")
    test_cases = [build_test_case(item) for item in questions]

    # ---------------------------------------------------------------------------
    # Step 3: let DeepEval judge everything and print its report
    # ---------------------------------------------------------------------------
    # include_reason -> the judge writes one sentence explaining each score
    metrics = [
        ContextualRelevancyMetric(model=settings.LLM_MODEL, threshold=THRESHOLD, include_reason=True),
        FaithfulnessMetric(model=settings.LLM_MODEL, threshold=THRESHOLD, include_reason=True),
        AnswerRelevancyMetric(model=settings.LLM_MODEL, threshold=THRESHOLD, include_reason=True),
    ]

    run_name = f"pipeline_{started:%Y-%m-%d_%H-%M}"
    evaluation = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        identifier=run_name,            # the name of this run (also the HTML file's name)
        hyperparameters={               # shown in the report, so you know what was tested
            "CHUNK_SIZE": settings.CHUNK_SIZE,
            "CHUNK_OVERLAP": settings.CHUNK_OVERLAP,
            "TOP_K": settings.TOP_K,
            "EMBEDDING_MODEL": settings.EMBEDDING_MODEL,
            "GENERATOR_MODEL": settings.LLM_MODEL,
        },
        display_config=DisplayConfig(
            print_results=True,                    # DeepEval's report in the terminal
            file_type="html",                      # ...and the same report as an HTML file
            file_output_dir=str(RESULTS_FOLDER),
            inspect_after_run=False,               # don't ask to open DeepEval's trace viewer
        ),
        # use_cache=True: if a question, answer, chunks and metric are exactly the same as
        # in an earlier run, reuse that judge result instead of paying for it again
        cache_config=CacheConfig(write_cache=True, use_cache=True),
    )

    # Our own numbers from DeepEval's results (in the same order as the questions,
    # because DeepEval judges test cases at the same time and may finish them in any order)
    order = [item["name"] for item in questions]
    results = sorted([read_result(r) for r in evaluation.test_results], key=lambda r: order.index(r["name"]))
    summary = make_summary(results)

    # Save everything, with the settings used, so later runs can be compared
    json_path = RESULTS_FOLDER / f"{run_name}.json"
    json_path.write_text(json.dumps({
        "run_at": started.isoformat(timespec="seconds"),
        "settings": {
            "CHUNK_SIZE": settings.CHUNK_SIZE,
            "CHUNK_OVERLAP": settings.CHUNK_OVERLAP,
            "TOP_K": settings.TOP_K,
            "EMBEDDING_MODEL": settings.EMBEDDING_MODEL,
            "GENERATOR_MODEL": settings.LLM_MODEL,
            "JUDGE_MODEL": settings.LLM_MODEL,
        },
        "summary": summary,
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    minutes = (datetime.now() - started).total_seconds() / 60
    print_report(summary, results, minutes, json_path)
