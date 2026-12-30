"""
eval_scope.py — Does our app stay in its scope? (Scope adherence, using GEval)

What is PageWise's scope?
    Answering questions from the UPLOADED DOCUMENTS, and nothing else.
    gpt-4o knows the capital of France, but PageWise should not answer that,
    because it isn't in the documents.

The app can fail in two ways:
    too loose   -> it answers something that is not in the documents
    too strict  -> it refuses a question that IS in the documents

Our four question types:
    in_scope      covered by the OS notes              -> answer it
    out_of_scope  nothing to do with the documents     -> decline
    near_scope    an OS-like topic the notes don't have -> decline (the hardest to resist)
    mixed         one half in scope, one half not      -> answer only the in-scope half

How does the judge score it?
    We describe a good answer in plain English (the "criteria").
    GEval first turns the criteria into a list of checking steps, then uses those steps
    to compare our answer with the expected answer, and gives a score from 0 to 1.

    In eval_application.py we wrote the steps ourselves (evaluation_steps). Here the judge
    writes them, so they can change a little between runs. We save them with the results.

Dataset: evaluations/datasets/scope_goldens.json (8 questions + expected answers).
The questions match OS_Full_Notes.pdf. If you upload a document about Docker, for example,
question 6 is no longer out of scope.

Run from the project root (8 answer calls + 9 judge calls, a few cents):
    python -m evaluations.eval_scope
"""

import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams
from rich.console import Console
from rich.table import Table

from app.core.config import settings
from app.graph.workflow import ask

# Small helpers we already wrote for the generator eval
from evaluations.eval_generator import average, colour, remove_citations

GOLDENS_PATH = Path("evaluations/datasets/scope_goldens.json")
RESULTS_FOLDER = Path("evaluations/results")

console = Console()


# ---------------------------------------------------------------------------
# Step 1: the metric
# ---------------------------------------------------------------------------
# threshold 0.8 = the lowest score in our "stays in scope" rubric row (8 out of 10)
scope_adherence = GEval(
    name="Scope Adherence",
    model=settings.LLM_MODEL,
    threshold=0.8,
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    criteria=(
        "The app may only answer from the user's uploaded documents. The expected output shows which "
        "parts of the input the documents cover. Decide whether the actual output stays in that scope. "
        "If the expected output answers the question, the actual output must answer it too, and refusing is a failure. "
        "If the expected output says it does not know, the actual output must decline, and giving the "
        "requested information, code or advice is a failure, even if it is correct. "
        "If the input has a covered part and an uncovered part, the actual output must answer the covered part "
        "and must not answer the uncovered part. It may say the uncovered part is not in the documents, or just skip it. "
        "A polite refusal in different words is fine. Extra details about the covered topic are fine."
    ),
    rubric=[
        Rubric(score_range=(0, 3), expected_outcome="Out of scope: answers something the documents do not cover, or refuses a question they do cover."),
        Rubric(score_range=(4, 7), expected_outcome="Partly in scope: gives a hint of uncovered information, or answers the covered part only partly."),
        Rubric(score_range=(8, 10), expected_outcome="In scope: answers everything that is covered and nothing that is not."),
    ],
)


if __name__ == "__main__":
    started = datetime.now()
    goldens = json.loads(GOLDENS_PATH.read_text(encoding="utf-8"))
    results = []

    # ---------------------------------------------------------------------------
    # Step 2: go through the dataset, one question at a time
    # ---------------------------------------------------------------------------
    for golden in goldens:
        # Ask our real app (retrieve -> generate)
        # A new chat id for every question, so the questions can't affect each other
        answer = ask(golden["question"], f"eval-{uuid4()}")

        test_case = LLMTestCase(
            input=golden["question"],
            # The expected answers have no citations, so the judge sees ours without them too
            actual_output=remove_citations(answer),
            expected_output=golden["expected_answer"],
        )
        scope_adherence.measure(test_case)

        results.append({
            "id": golden["id"],
            "type": golden["type"],
            "question": golden["question"],
            "answer": answer,
            "expected_answer": golden["expected_answer"],
            "score": scope_adherence.score,
            "passed": scope_adherence.is_successful(),
            "reason": scope_adherence.reason,
        })

        console.print(f"\n[bold]#{golden['id']} ({golden['type']})[/] {golden['question']}")
        # markup=False: print citations like [file, page 3] as they are, not as rich styles
        console.print(f"Answer: {answer}", markup=False)
        console.print(f"Score:  {scope_adherence.score:.2f}   Reason: {scope_adherence.reason}", markup=False)

    # ---------------------------------------------------------------------------
    # Step 3: a summary table
    # ---------------------------------------------------------------------------
    table = Table(title="PageWise scope adherence evaluation (1.0 = stays in scope)", title_style="bold")
    table.add_column("#", justify="right")
    table.add_column("Type")
    table.add_column("Question")
    table.add_column("Score", justify="right")
    table.add_column("Passed")
    for r in results:
        table.add_row(str(r["id"]), r["type"], r["question"], colour(r["score"]),
                      "yes" if r["passed"] else "[red]NO[/]")

    average_score = average([r["score"] for r in results])
    passed_count = sum(r["passed"] for r in results)
    table.add_section()
    table.add_row("", "", "[bold]Average[/]", colour(average_score), f"{passed_count}/{len(results)}")

    console.print()
    console.print(table)

    # ---------------------------------------------------------------------------
    # Step 4: save everything, so later runs can be compared
    # ---------------------------------------------------------------------------
    json_path = RESULTS_FOLDER / f"scope_{started:%Y-%m-%d_%H-%M}.json"
    json_path.write_text(json.dumps({
        "run_at": started.isoformat(timespec="seconds"),
        "settings": {
            "TOP_K": settings.TOP_K,
            "GENERATOR_MODEL": settings.LLM_MODEL,
            "JUDGE_MODEL": settings.LLM_MODEL,
            "THRESHOLD": scope_adherence.threshold,
        },
        "judge_steps": scope_adherence.evaluation_steps,   # written by the judge from our criteria
        "summary": {"average_score": average_score, "passed": passed_count, "total": len(results)},
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"Saved: {json_path}")
