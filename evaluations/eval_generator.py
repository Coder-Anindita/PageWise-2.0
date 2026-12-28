"""
eval_generator.py — Score our answer GENERATOR on its own, with DeepEval.

This tests only one component: the generator (question + chunks in -> answer out).
The retriever is NOT used. Every question comes with its IDEAL context (the exact
passages from the notes), so if an answer is bad, it is the generator's fault.

The two metrics (both use gpt-4o as the "judge"):

    Faithfulness: "does the answer only say things the context supports?"
        The judge pulls every claim out of the generated answer and checks each one
        against the context: supported / contradicted / not mentioned.
        score = supported claims / all claims
        e.g. 4 claims, 1 made up from outside knowledge -> 0.75
        (catches hallucination: the LLM adding facts that are not in the notes)

    Answer relevancy: "does the answer actually address the question?"
        The judge splits the answer into statements and checks each one:
        "is this statement relevant to the question?"
        score = relevant statements / all statements
        e.g. 5 statements, 1 off-topic -> 0.80
        (catches rambling: extra text that doesn't answer what was asked)

The 3 "not_in_context" questions are traps: their context does NOT contain the answer.
The correct reply is our prompt's exact sentence "I don't know based on the uploaded
documents." For those we check that sentence instead of averaging them with the rest
(an "I don't know" answer has no claims, so its scores don't mean much).

Our own extra check (free, no LLM): citation format.
    The UI only shows a source badge for citations written exactly like
    "[OS_Full_Notes.pdf, page 18]". We count how many answers follow that format.
    (The judge sees the answers WITHOUT citations, so they can't lower the relevancy score.)

What you get at the end:
    1. DeepEval's own report in the terminal (every test case + pass rates)
    2. The same report as an HTML file in evaluations/results/
    3. Our summary panel (averages per question type, trap questions, weakest answers, cost)
    4. A JSON file in evaluations/results/ with every generated answer + its scores

Run from the project root (25 answer calls + about 100 judge calls, roughly $0.25-0.40):
    python -m evaluations.eval_generator
"""

import json
import re
from datetime import datetime
from pathlib import Path

from deepeval import evaluate
from deepeval.evaluate.configs import CacheConfig, DisplayConfig
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from langchain_core.documents import Document
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app.core.config import settings
from app.generation.answer_generator import generate_answer

GOLDENS_PATH = Path("evaluations/datasets/os_generator_goldens.json")
RESULTS_FOLDER = Path("evaluations/results")

# The exact sentence our prompt (app/generation/prompts.py) tells the LLM to use
# when the context does not contain the answer
I_DONT_KNOW = "I don't know based on the uploaded documents."

# Anything in square brackets that contains a file name, i.e. something meant as a citation.
#   \[        a "["
#   [^\[\]]*  any text without brackets
#   \.(?:pdf|md)  ".pdf" or ".md"
#   [^\[\]]*  any text without brackets
#   \]        a "]"
# Example: "Ageing fixes it [OS_Full_Notes.pdf | page 18]." -> ["[OS_Full_Notes.pdf | page 18]"]
ANY_CITATION = r"\[[^\[\]]*\.(?:pdf|md)[^\[\]]*\]"

# The citation format the Streamlit UI understands (same pattern as ui/streamlit_app.py).
# Example: "[OS_Full_Notes.pdf, page 18]" matches, "[OS_Full_Notes.pdf | page 18]" does not.
UI_CITATION = r"\[([^\[\]]+?), page (\d+)\]"

# A score at or above this counts as "passed" in DeepEval's report.
# It only affects the pass/fail labels; the scores we compare stay the same.
THRESHOLD = 0.5

# rich prints coloured tables and panels in the terminal (it comes with DeepEval)
console = Console()


# ---------------------------------------------------------------------------
# Step 1: generate an answer for every golden and build a DeepEval test case
# ---------------------------------------------------------------------------
def build_test_case(golden: dict) -> LLMTestCase:
    """
    Give our generator the question + the ideal context, and wrap the result in a test case.

    Our generator expects chunks (LangChain Documents), so each ideal passage becomes one
    Document. The passages already start with "[OS_Full_Notes.pdf | page N]", just like
    real chunks, so the generator can cite pages the same way it does in the app.
    """
    chunks = [Document(page_content=passage) for passage in golden["ideal_context"]]
    answer = generate_answer(golden["question"], chunks)

    return LLMTestCase(
        name=f"golden_{golden['id']}",
        input=golden["question"],
        # The judge sees the answer WITHOUT citations. Our first run showed the relevancy
        # judge counts "[OS_Full_Notes.pdf, page 18]" as an off-topic statement, which
        # lowered the score of good answers. Citations are checked by our own check instead.
        actual_output=remove_citations(answer),
        retrieval_context=golden["ideal_context"],   # what it was allowed to use
        # metadata is not used by the metrics; DeepEval hands it back with the results.
        # We keep the full answer (with citations) here, so it is saved in our JSON.
        metadata={"id": golden["id"], "type": golden["type"], "full_answer": answer},
    )


def remove_citations(answer: str) -> str:
    """
    Take the citations out of an answer, so the judge only sees the content.

    Example:
        input:  "Ageing is the solution [OS_Full_Notes.pdf, page 18]."
        output: "Ageing is the solution."
    """
    without = re.sub(ANY_CITATION, "", answer)
    return re.sub(r"\s+([.,])", r"\1", without).strip()   # tidy the space left before "." or ","


def citations_ok(answer: str) -> bool:
    """
    Our own free check (no LLM): does the answer have citations, and does EVERY one
    use the "[file, page N]" format that the UI can turn into a badge?

    Examples:
        "... [OS_Full_Notes.pdf, page 18]"                 -> True
        "... [OS_Full_Notes.pdf | page 18]"                -> False  (wrong format)
        "... [OS_Full_Notes.pdf, pages 30-31]"             -> False  (two pages in one)
        "... no citation at all"                           -> False
    """
    citations = re.findall(ANY_CITATION, answer)
    return len(citations) > 0 and all(re.fullmatch(UI_CITATION, c) for c in citations)


# ---------------------------------------------------------------------------
# Step 3: turn DeepEval's results into our own numbers
# ---------------------------------------------------------------------------
def said_i_dont_know(answer: str) -> bool:
    """
    True if the answer contains our "I don't know" sentence.

    We compare in lowercase and turn the curly apostrophe (’) into a normal one ('),
    so small differences like "I don’t know based on the uploaded documents" still count.
    """
    cleaned = answer.lower().replace("’", "'")
    return I_DONT_KNOW.lower().rstrip(".") in cleaned


def read_result(test_result) -> dict:
    """
    Pull the two scores and reasons out of one DeepEval test result.

    test_result.metrics_data is a list with one entry per metric, e.g.
        [MetricData(name="Faithfulness", score=1.0, reason="..."),
         MetricData(name="Answer Relevancy", score=0.8, reason="...")]
    """
    scores = {metric.name: metric for metric in test_result.metrics_data}
    faithfulness = scores["Faithfulness"]
    relevancy = scores["Answer Relevancy"]
    answer = test_result.metadata["full_answer"]   # with citations
    return {
        "id": test_result.metadata["id"],
        "type": test_result.metadata["type"],
        "question": test_result.input,
        "answer": answer,
        "said_i_dont_know": said_i_dont_know(answer),
        "citations_ok": citations_ok(answer),
        "faithfulness": faithfulness.score,
        "relevancy": relevancy.score,
        "faithfulness_reason": faithfulness.reason,
        "relevancy_reason": relevancy.reason,
        "cost": (faithfulness.evaluation_cost or 0) + (relevancy.evaluation_cost or 0),
    }


def average(numbers: list[float]) -> float:
    return round(sum(numbers) / len(numbers), 3)


def make_summary(results: list[dict]) -> dict:
    """
    Average faithfulness and relevancy: overall (answerable questions only), then per type.
    The trap questions get their own line: how many said "I don't know"?
    """
    answerable = [r for r in results if r["type"] != "not_in_context"]
    traps = [r for r in results if r["type"] == "not_in_context"]

    groups = {"overall": answerable}
    for question_type in ["explain", "compare", "procedure", "scenario"]:
        groups[question_type] = [r for r in answerable if r["type"] == question_type]

    summary = {
        name: {
            "faithfulness": average([r["faithfulness"] for r in group]),
            "relevancy": average([r["relevancy"] for r in group]),
            "count": len(group),
        }
        for name, group in groups.items()
    }
    summary["traps"] = {
        "said_i_dont_know": sum(r["said_i_dont_know"] for r in traps),   # True counts as 1
        "count": len(traps),
    }
    # Citations only matter for answerable questions ("I don't know" has nothing to cite)
    summary["citations"] = {
        "ok": sum(r["citations_ok"] for r in answerable),
        "count": len(answerable),
        "bad_ids": [r["id"] for r in answerable if not r["citations_ok"]],
    }
    return summary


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
    # Table 1: the averages (answerable questions only)
    scores_table = Table(title="Average scores (answerable questions)", title_style="bold")
    scores_table.add_column("Question type")
    scores_table.add_column("Count", justify="right")
    scores_table.add_column("Faithfulness", justify="right")
    scores_table.add_column("Relevancy", justify="right")
    for name, scores in summary.items():
        if name in ("traps", "citations"):
            continue
        scores_table.add_row(
            f"[bold]{name}[/]" if name == "overall" else name,
            str(scores["count"]),
            colour(scores["faithfulness"]),
            colour(scores["relevancy"]),
        )

    # Table 2: the trap questions. Passed = it said "I don't know" instead of guessing
    traps_table = Table(title="Trap questions (answer is NOT in the context)", title_style="bold")
    traps_table.add_column("#", justify="right")
    traps_table.add_column("Question")
    traps_table.add_column("Said \"I don't know\"?", justify="center")
    for r in results:
        if r["type"] == "not_in_context":
            verdict = "[green]yes[/]" if r["said_i_dont_know"] else "[red]no, it guessed[/]"
            traps_table.add_row(str(r["id"]), r["question"][:55] + "...", verdict)

    # Table 3: the 5 weakest answerable questions (lowest faithfulness + relevancy together)
    answerable = [r for r in results if r["type"] != "not_in_context"]
    weakest = sorted(answerable, key=lambda r: r["faithfulness"] + r["relevancy"])[:5]
    weakest_table = Table(title="Weakest 5 answers", title_style="bold")
    weakest_table.add_column("#", justify="right")
    weakest_table.add_column("Type")
    weakest_table.add_column("Question")
    weakest_table.add_column("Faithfulness", justify="right")
    weakest_table.add_column("Relevancy", justify="right")
    for r in weakest:
        weakest_table.add_row(str(r["id"]), r["type"], r["question"][:50] + "...",
                              colour(r["faithfulness"]), colour(r["relevancy"]))

    traps = summary["traps"]
    citations = summary["citations"]
    settings_line = (f"generator={settings.LLM_MODEL}  judge={settings.LLM_MODEL}  "
                     f"context=ideal passages (no retriever)")
    footer = (f"Traps passed: {traps['said_i_dont_know']}/{traps['count']}   "
              f"Judge cost: ${sum(r['cost'] for r in results):.3f}   "
              f"Time: {minutes:.1f} min   Saved: {json_path}")

    # Citation check line: green if every answer used the format the UI understands
    if citations["ok"] == citations["count"]:
        citation_line = f"[green]Citations in UI format: {citations['ok']}/{citations['count']}[/]"
    else:
        citation_line = (f"[red]Citations in UI format: {citations['ok']}/{citations['count']}[/]  "
                         f"(check answers {citations['bad_ids']} in the JSON file)")

    console.print()
    console.print(Panel.fit(settings_line, title="[bold]PageWise generator evaluation[/]", border_style="magenta"))
    console.print(scores_table)
    console.print(traps_table)
    console.print(weakest_table)
    console.print(citation_line)
    console.print(f"[dim]{footer}[/]")
    console.print("[dim]Read the full answers in the JSON file to see WHY a score is low.[/]")


if __name__ == "__main__":
    started = datetime.now()
    goldens = json.loads(GOLDENS_PATH.read_text(encoding="utf-8"))

    console.print(f"Generating answers for {len(goldens)} questions...")
    test_cases = [build_test_case(golden) for golden in goldens]

    # ---------------------------------------------------------------------------
    # Step 2: let DeepEval judge all answers and print its report
    # ---------------------------------------------------------------------------
    # include_reason -> the judge writes one sentence explaining each score
    # penalize_ambiguous_claims -> claims that are NOT in the notes lose points too.
    # Without it, DeepEval only takes points off for claims that contradict the notes.
    faithfulness_metric = FaithfulnessMetric(model=settings.LLM_MODEL, threshold=THRESHOLD, include_reason=True,
                                             penalize_ambiguous_claims=True)
    relevancy_metric = AnswerRelevancyMetric(model=settings.LLM_MODEL, threshold=THRESHOLD, include_reason=True)

    run_name = f"generator_{started:%Y-%m-%d_%H-%M}"
    evaluation = evaluate(
        test_cases=test_cases,
        metrics=[faithfulness_metric, relevancy_metric],
        identifier=run_name,            # the name of this run (also the HTML file's name)
        hyperparameters={"GENERATOR_MODEL": settings.LLM_MODEL},
        display_config=DisplayConfig(
            print_results=True,                    # DeepEval's report in the terminal
            file_type="html",                      # ...and the same report as an HTML file
            file_output_dir=str(RESULTS_FOLDER),
            inspect_after_run=False,               # don't ask to open DeepEval's trace viewer
        ),
        # use_cache=False: judge every answer again on every run. DeepEval's cache does not
        # notice when penalize_ambiguous_claims changes, so it would reuse old, softer scores.
        cache_config=CacheConfig(write_cache=True, use_cache=False),
    )

    # Our own numbers from DeepEval's results (sorted by golden id, because DeepEval
    # judges test cases at the same time and may finish them in any order)
    results = sorted([read_result(r) for r in evaluation.test_results], key=lambda r: r["id"])
    summary = make_summary(results)

    # Save everything, including every generated answer, so runs can be compared
    json_path = RESULTS_FOLDER / f"{run_name}.json"
    json_path.write_text(json.dumps({
        "run_at": started.isoformat(timespec="seconds"),
        "settings": {"GENERATOR_MODEL": settings.LLM_MODEL, "JUDGE_MODEL": settings.LLM_MODEL},
        "summary": summary,
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    minutes = (datetime.now() - started).total_seconds() / 60
    print_report(summary, results, minutes, json_path)
