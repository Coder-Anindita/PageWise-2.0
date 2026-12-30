"""
eval_application.py — Score the WHOLE application, using GEval from DeepEval.

The other evals look inside the app (retriever, generator, pipeline).
This one looks from the outside, like a user does:

    question -> POST /chat (our real FastAPI endpoint) -> final answer -> is it a GOOD answer?

What is GEval?
    We write the grading instructions in plain English ("evaluation steps").
    The judge (gpt-4o) follows them, gives a score from 0 to 10, and explains why.
    DeepEval then turns that into 0 to 1, e.g. 8 -> 0.8

What is a rubric?
    A marking scheme, like a teacher uses. It tells the judge what each score MEANS,
    e.g. "9-10 = every key point is there", so scores are more consistent between runs.

Our three metrics:
    Correctness   answer vs correct answer   "is anything in the answer wrong?"
    Completeness  answer vs correct answer   "are all the key points there?"
    Style         question + answer          "is it detailed, well explained, professional and clear?"

They are separate so a low score tells us WHAT to fix.
    e.g. correctness 1.0, completeness 0.5 -> everything it says is true, but half is missing

Dataset: evaluations/datasets/os_application_goldens.json (5 questions + correct answers)

Run from the project root (5 answer calls + 15 judge calls, roughly $0.10):
    python -m evaluations.eval_application
"""

import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from deepeval import evaluate
from deepeval.evaluate.configs import DisplayConfig
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams
from fastapi.testclient import TestClient
from rich.console import Console
from rich.table import Table

from app.core.config import settings
from app.main import app

# Small helpers we already wrote for the generator eval
from evaluations.eval_generator import average, colour, remove_citations

GOLDENS_PATH = Path("evaluations/datasets/os_application_goldens.json")
RESULTS_FOLDER = Path("evaluations/results")

# A score at or above this counts as "passed" in DeepEval's report
THRESHOLD = 0.5

console = Console()

# TestClient sends requests to our FastAPI app without starting a server,
# so you don't need uvicorn running. The endpoint code that runs is the real one.
client = TestClient(app)


# ---------------------------------------------------------------------------
# Step 1: the three GEval metrics
# ---------------------------------------------------------------------------
# evaluation_params = what the judge is allowed to see:
#     INPUT           -> the question
#     ACTUAL_OUTPUT   -> our app's answer
#     EXPECTED_OUTPUT -> the correct answer from the dataset
#
# evaluation_steps = HOW to check the answer
# rubric           = WHICH score to give for what the judge found (0 to 10, no overlaps)

correctness = GEval(
    name="Correctness",
    model=settings.LLM_MODEL,
    threshold=THRESHOLD,
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    evaluation_steps=[
        "Look only at the facts that ARE stated in the actual output. Check whether each one is wrong or contradicts the expected output.",
        "Heavily penalize facts that are wrong or that contradict the expected output.",
        "Ignore anything that is missing, even an important point. Missing points must NOT lower this score, because another metric checks completeness. Example: if the expected output lists four benefits and the actual output correctly states three, give 9-10.",
        "Do NOT penalize extra details that do not contradict the expected output, or different wording.",
        "If the actual output says it does not know the answer, give the lowest score.",
    ],
    rubric=[
        Rubric(score_range=(0, 2), expected_outcome="The main answer is wrong, or it says it does not know."),
        Rubric(score_range=(3, 5), expected_outcome="Partly correct, but at least one important fact is wrong."),
        Rubric(score_range=(6, 8), expected_outcome="The main facts stated are correct, but one stated detail is slightly wrong or imprecise."),
        Rubric(score_range=(9, 10), expected_outcome="Nothing stated is wrong, even if some points are missing."),
    ],
)

completeness = GEval(
    name="Completeness",
    model=settings.LLM_MODEL,
    threshold=THRESHOLD,
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
    evaluation_steps=[
        "List the key points in the expected output that are needed to answer the input.",
        "Check whether each key point is present in the actual output. The same meaning in different words counts as present.",
        "Lower the score for each missing key point. Missing a main point costs more than missing a small detail.",
        "Do NOT penalize extra information or different wording.",
    ],
    rubric=[
        Rubric(score_range=(0, 2), expected_outcome="Almost all key points are missing, or it does not answer the question."),
        Rubric(score_range=(3, 5), expected_outcome="Some key points are present, but at least one main point is missing."),
        Rubric(score_range=(6, 8), expected_outcome="All main points are present, but some smaller details are missing."),
        Rubric(score_range=(9, 10), expected_outcome="Every key point is present."),
    ],
)

style = GEval(
    name="Style",
    model=settings.LLM_MODEL,
    threshold=THRESHOLD,
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
    evaluation_steps=[
        "Check whether the actual output explains the topic in enough detail for a learner, including how or why, instead of only stating bare facts.",
        "Check whether the text is clear and easy to follow, with ideas in a logical order.",
        "Check whether the tone is professional, with correct grammar and no slang.",
        "Penalize answers that are too brief to explain the topic, and also answers with repetition or filler.",
        "Judge only the writing and the explanation. Do NOT judge whether the facts are correct.",
    ],
    rubric=[
        Rubric(score_range=(0, 2), expected_outcome="Unclear, unprofessional, or there is no real explanation."),
        Rubric(score_range=(3, 5), expected_outcome="Understandable, but too brief: it states facts without explaining how or why."),
        Rubric(score_range=(6, 8), expected_outcome="Clear and professional with a good explanation, but some parts need more detail or better order."),
        Rubric(score_range=(9, 10), expected_outcome="Detailed, well explained, well organized, professional and easy to follow, with no filler."),
    ],
)


# ---------------------------------------------------------------------------
# Step 2: ask our app each question and build a DeepEval test case
# ---------------------------------------------------------------------------
def build_test_case(golden: dict) -> LLMTestCase:
    """Send one question to POST /chat and put the answer next to the correct answer."""
    # A new chat id for every question, so the questions can't affect each other
    response = client.post(
        "/chat", json={"question": golden["question"], "thread_id": f"eval-{uuid4()}"}
    )
    response.raise_for_status()   # stop here if the API returned an error
    answer = response.json()["answer"]

    return LLMTestCase(
        name=f"golden_{golden['id']}",
        input=golden["question"],
        # The correct answers have no citations, so the judge sees ours without them too
        actual_output=remove_citations(answer),
        expected_output=golden["correct_answer"],
        # Not used by the metrics. DeepEval hands it back with the results.
        metadata={"id": golden["id"], "full_answer": answer},
    )


# ---------------------------------------------------------------------------
# Step 4: turn DeepEval's results into our own numbers
# ---------------------------------------------------------------------------
def read_result(test_result) -> dict:
    """Pull the three scores and reasons out of one DeepEval test result."""
    # DeepEval adds " [GEval]" to the names, e.g. "Correctness [GEval]"
    scores = {metric.name: metric for metric in test_result.metrics_data}
    correct = scores["Correctness [GEval]"]
    complete = scores["Completeness [GEval]"]
    styled = scores["Style [GEval]"]

    return {
        "id": test_result.metadata["id"],
        "question": test_result.input,
        "answer": test_result.metadata["full_answer"],
        "correct_answer": test_result.expected_output,
        "correctness": correct.score,
        "completeness": complete.score,
        "style": styled.score,
        "correctness_reason": correct.reason,
        "completeness_reason": complete.reason,
        "style_reason": styled.reason,
        "cost": sum((m.evaluation_cost or 0) for m in (correct, complete, styled)),
    }


# ---------------------------------------------------------------------------
# Step 5: our summary table at the very end
# ---------------------------------------------------------------------------
def print_report(summary: dict, results: list[dict], json_path: Path):
    table = Table(title="PageWise application evaluation (GEval)", title_style="bold")
    table.add_column("#", justify="right")
    table.add_column("Question")
    table.add_column("Correctness", justify="right")
    table.add_column("Completeness", justify="right")
    table.add_column("Style", justify="right")
    for r in results:
        table.add_row(str(r["id"]), r["question"], colour(r["correctness"]),
                      colour(r["completeness"]), colour(r["style"]))
    table.add_section()
    table.add_row("", "[bold]Average[/]", colour(summary["correctness"]),
                  colour(summary["completeness"]), colour(summary["style"]))

    console.print()
    console.print(table)
    console.print(f"Judge cost: ${sum(r['cost'] for r in results):.3f}   Saved: {json_path}")
    console.print("Read the reasons in the JSON file to see WHY a score is low.")


if __name__ == "__main__":
    started = datetime.now()
    goldens = json.loads(GOLDENS_PATH.read_text(encoding="utf-8"))

    console.print(f"Asking the app {len(goldens)} questions...")
    test_cases = [build_test_case(golden) for golden in goldens]

    # ---------------------------------------------------------------------------
    # Step 3: let the judge score every answer
    # ---------------------------------------------------------------------------
    run_name = f"application_{started:%Y-%m-%d_%H-%M}"
    evaluation = evaluate(
        test_cases=test_cases,
        metrics=[correctness, completeness, style],
        identifier=run_name,
        display_config=DisplayConfig(
            print_results=True,                    # DeepEval's report in the terminal
            file_type="html",                      # ...and the same report as an HTML file
            file_output_dir=str(RESULTS_FOLDER),
            inspect_after_run=False,               # don't ask to open DeepEval's trace viewer
        ),
    )

    # DeepEval may finish the test cases in any order, so sort them by id
    results = sorted([read_result(r) for r in evaluation.test_results], key=lambda r: r["id"])
    summary = {
        "correctness": average([r["correctness"] for r in results]),
        "completeness": average([r["completeness"] for r in results]),
        "style": average([r["style"] for r in results]),
    }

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

    print_report(summary, results, json_path)
