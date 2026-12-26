"""
eval_retriever.py — Score our RETRIEVER on the golden dataset, with DeepEval.

This tests only one component: the retriever (question in -> top-K chunks out).
The answer generator is NOT run here, so a bad answer can't hurt these scores.

The two metrics (both use gpt-4o as the "judge"):

    Contextual recall: "did we fetch everything the ideal answer needs?"
        The judge splits the ideal answer into statements and checks each one:
        "can this statement be found in the retrieved chunks?"  yes / no
        score = yes statements / all statements
        e.g. 3 statements, 2 found -> 0.67

    Contextual precision (ranked): "are the useful chunks at the TOP?"
        The judge looks at each retrieved chunk, in rank order:
        "is this chunk useful for answering the question?"  yes / no
        Useful chunks near the top score more than the same chunks lower down.
        e.g. yes, no, yes, no, no -> (1/1 + 2/3) / 2 = 0.83
             no, no, no, yes, yes -> (1/4 + 2/5) / 2 = 0.33

What you get at the end:
    1. DeepEval's own report in the terminal (every test case + pass rates)
    2. The same report as an HTML file in evaluations/results/
    3. Our summary panel (averages per golden type, weakest questions, cost)
    4. A JSON file in evaluations/results/ with all scores + the settings used

How to use it:
    run it -> change something (CHUNK_SIZE, TOP_K, a reranker...) -> run it again -> compare

Run from the project root (about 100 gpt-4o calls, roughly $0.20-0.30; much less on a
re-run where nothing changed, because DeepEval reuses its cached judge results):
    python -m evaluations.eval_retriever
"""

import json
from datetime import datetime
from pathlib import Path

from deepeval import evaluate
from deepeval.evaluate.configs import CacheConfig, DisplayConfig
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.test_case import LLMTestCase
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app.core.config import settings
from app.retrieval.retriever import retrieve

GOLDENS_PATH = Path("evaluations/datasets/os_goldens.json")
RESULTS_FOLDER = Path("evaluations/results")

# The generator is not part of this test, but DeepEval's LLMTestCase still needs an
# actual_output. Neither metric reads it, so we put a placeholder here.
# (Later, the pipeline eval will fill it with the real generated answer.)
NOT_GENERATED = "not generated"

# A score at or above this counts as "passed" in DeepEval's report.
# It only affects the pass/fail labels; the scores we compare stay the same.
THRESHOLD = 0.5

# rich prints coloured tables and panels in the terminal (it comes with DeepEval)
console = Console()


# ---------------------------------------------------------------------------
# Step 1: build one DeepEval test case per golden
# ---------------------------------------------------------------------------
def build_test_case(golden: dict) -> LLMTestCase:
    """
    Run OUR retriever for one golden question and wrap everything in a test case.

    metadata is not used by the metrics. DeepEval just hands it back with the
    results, so we can tell which golden each result belongs to.
    """
    chunks = retrieve(golden["question"])
    return LLMTestCase(
        name=f"golden_{golden['id']}",
        input=golden["question"],
        actual_output=NOT_GENERATED,
        expected_output=golden["ideal_answer"],
        retrieval_context=[chunk.page_content for chunk in chunks],   # in rank order: best first
        metadata={
            "id": golden["id"],
            "type": golden["type"],
            "retrieved_chunk_ids": [chunk.metadata["chunk_id"] for chunk in chunks],
        },
    )


# ---------------------------------------------------------------------------
# Step 3: turn DeepEval's results into our own numbers
# ---------------------------------------------------------------------------
def read_result(test_result) -> dict:
    """
    Pull the two scores and reasons out of one DeepEval test result.

    test_result.metrics_data is a list with one entry per metric, e.g.
        [MetricData(name="Contextual Recall", score=1.0, reason="..."),
         MetricData(name="Contextual Precision", score=0.83, reason="...")]
    """
    scores = {metric.name: metric for metric in test_result.metrics_data}
    recall = scores["Contextual Recall"]
    precision = scores["Contextual Precision"]
    return {
        **test_result.metadata,   # id, type, retrieved_chunk_ids
        "question": test_result.input,
        "recall": recall.score,
        "precision": precision.score,
        "recall_reason": recall.reason,
        "precision_reason": precision.reason,
        "cost": (recall.evaluation_cost or 0) + (precision.evaluation_cost or 0),
    }


def average(numbers: list[float]) -> float:
    return round(sum(numbers) / len(numbers), 3)


def make_summary(results: list[dict]) -> dict:
    """Average recall and precision: overall, then per golden type."""
    groups = {"overall": results}
    for golden_type in ["single", "multi", "rephrased"]:
        groups[golden_type] = [r for r in results if r["type"] == golden_type]

    return {
        name: {
            "recall": average([r["recall"] for r in group]),
            "precision": average([r["precision"] for r in group]),
            "count": len(group),
        }
        for name, group in groups.items()
    }


# ---------------------------------------------------------------------------
# Step 4: our decorative summary at the very end
# ---------------------------------------------------------------------------
def colour(score: float) -> str:
    """Green for good, yellow for okay, red for bad. "[green]0.95[/]" is rich's colour syntax."""
    if score >= 0.8:
        return f"[green]{score:.2f}[/]"
    if score >= THRESHOLD:
        return f"[yellow]{score:.2f}[/]"
    return f"[red]{score:.2f}[/]"


def print_report(summary: dict, results: list[dict], minutes: float, json_path: Path):
    # Table 1: the averages
    scores_table = Table(title="Average scores", title_style="bold")
    scores_table.add_column("Golden type")
    scores_table.add_column("Count", justify="right")
    scores_table.add_column("Recall", justify="right")
    scores_table.add_column("Precision", justify="right")
    for name, scores in summary.items():
        scores_table.add_row(
            f"[bold]{name}[/]" if name == "overall" else name,
            str(scores["count"]),
            colour(scores["recall"]),
            colour(scores["precision"]),
        )

    # Table 2: the 5 weakest goldens (lowest recall + precision together)
    weakest = sorted(results, key=lambda r: r["recall"] + r["precision"])[:5]
    weakest_table = Table(title="Weakest 5 questions", title_style="bold")
    weakest_table.add_column("#", justify="right")
    weakest_table.add_column("Type")
    weakest_table.add_column("Question")
    weakest_table.add_column("Recall", justify="right")
    weakest_table.add_column("Precision", justify="right")
    for r in weakest:
        weakest_table.add_row(str(r["id"]), r["type"], r["question"][:55] + "...",
                              colour(r["recall"]), colour(r["precision"]))

    settings_line = (f"CHUNK_SIZE={settings.CHUNK_SIZE}  CHUNK_OVERLAP={settings.CHUNK_OVERLAP}  "
                     f"TOP_K={settings.TOP_K}  judge={settings.LLM_MODEL}")
    footer = (f"Judge cost: ${sum(r['cost'] for r in results):.3f}   "
              f"Time: {minutes:.1f} min   Saved: {json_path}")

    console.print()
    console.print(Panel.fit(settings_line, title="[bold]PageWise retriever evaluation[/]", border_style="cyan"))
    console.print(scores_table)
    console.print(weakest_table)
    console.print(f"[dim]{footer}[/]")


if __name__ == "__main__":
    started = datetime.now()
    goldens = json.loads(GOLDENS_PATH.read_text(encoding="utf-8"))

    console.print(f"Retrieving chunks for {len(goldens)} goldens...")
    test_cases = [build_test_case(golden) for golden in goldens]

    # ---------------------------------------------------------------------------
    # Step 2: let DeepEval judge all test cases and print its report
    # ---------------------------------------------------------------------------
    # include_reason -> the judge writes one sentence explaining each score
    recall_metric = ContextualRecallMetric(model=settings.LLM_MODEL, threshold=THRESHOLD, include_reason=True)
    precision_metric = ContextualPrecisionMetric(model=settings.LLM_MODEL, threshold=THRESHOLD, include_reason=True)

    run_name = f"retriever_{started:%Y-%m-%d_%H-%M}"
    evaluation = evaluate(
        test_cases=test_cases,
        metrics=[recall_metric, precision_metric],
        identifier=run_name,            # the name of this run (also the HTML file's name)
        hyperparameters={               # shown in the report, so you know what was tested
            "CHUNK_SIZE": settings.CHUNK_SIZE,
            "CHUNK_OVERLAP": settings.CHUNK_OVERLAP,
            "TOP_K": settings.TOP_K,
            "EMBEDDING_MODEL": settings.EMBEDDING_MODEL,
        },
        display_config=DisplayConfig(
            print_results=True,                    # DeepEval's report in the terminal
            file_type="html",                      # ...and the same report as an HTML file
            file_output_dir=str(RESULTS_FOLDER),
            inspect_after_run=False,               # don't ask to open DeepEval's trace viewer
        ),
        # use_cache=True: if a test case and metric are exactly the same as in an earlier
        # run, reuse that judge result instead of paying for it again
        cache_config=CacheConfig(write_cache=True, use_cache=True),
    )

    # Our own numbers from DeepEval's results (sorted by golden id, because DeepEval
    # judges test cases at the same time and may finish them in any order)
    results = sorted([read_result(r) for r in evaluation.test_results], key=lambda r: r["id"])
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
            "JUDGE_MODEL": settings.LLM_MODEL,
        },
        "summary": summary,
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    minutes = (datetime.now() - started).total_seconds() / 60
    print_report(summary, results, minutes, json_path)
