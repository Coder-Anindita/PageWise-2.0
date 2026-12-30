"""
eval_latency.py — How FAST is our app? (an operational eval)

The other evals ask "is the answer good?". This one asks "how long does the user wait?".
So there are no correct answers and no LLM judge. We run the app many times with a
stopwatch and compare the times with a budget.

What we time for every question:

    question sent                first word            last word
        |------ retrieval ------|----|--------------------|
        |                       |------- generator -------|
        |----------- TTFT -----------|
        |------------------ end-to-end -------------------|

    retrieval   embed the question + search Qdrant
    generator   gpt-4o writes the whole answer
    TTFT        Time To First Token: how long until the first word could appear on screen
    end-to-end  how long until the full answer is ready

    The UI streams the answer (POST /chat/stream), so TTFT is the wait users feel.
    We time the app code directly, so the small extra time of HTTP and the browser is not included.

What are p50, p90, p95 and p99? (percentiles)
    Sort all the times from fast to slow:
        p50 = half of the runs were faster than this (the typical wait)
        p95 = 95% of the runs were faster than this  (the slow, annoying waits)
    We check the budget with p95, because the mean hides the slow ones.
    We have 30 runs, so p99 is almost the same as the slowest run. Don't read much into it.

Warmup: the first calls are slower (opening connections), so we run 2 and throw them away.

This measures ONE user at a time. Many users at once needs a separate load test.

Dataset: evaluations/datasets/latency_questions.json (2 easy, 2 medium, 2 hard)

Run from the project root (32 answers one after another: a few minutes, roughly $0.25):
    python -m evaluations.eval_latency
"""

import json
import math
import time
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from app.core.config import settings
from app.generation.answer_generator import answer_chain, format_context
from app.retrieval.retriever import retrieve

QUESTIONS_PATH = Path("evaluations/datasets/latency_questions.json")
RESULTS_FOLDER = Path("evaluations/results")

REPEATS = 5       # how many times we time each question: 6 questions x 5 = 30 runs
WARMUP_RUNS = 2   # run first and thrown away

# Our budgets in milliseconds (1000 ms = 1 second). p95 must be at or below these.
BUDGET_TTFT_P95 = 1200
BUDGET_END_TO_END_P95 = 3000

STAGES = ["end_to_end", "ttft", "retrieval", "generator"]

console = Console()


# ---------------------------------------------------------------------------
# Step 1: time one question
# ---------------------------------------------------------------------------
def time_question(question: str) -> dict:
    """
    Run retrieve -> generate once and return the times in milliseconds.

    time.perf_counter() is a stopwatch: we note it at each moment and subtract.
    (time.time() is a wall clock. It can jump when the computer syncs its time.)

    Example output:
        {"end_to_end": 2900, "ttft": 1100, "retrieval": 600, "generator": 2300, "answer_length": 540}
    """
    start = time.perf_counter()

    chunks = retrieve(question)
    retrieved = time.perf_counter()

    # .stream() gives the answer in small pieces while gpt-4o writes it.
    # The prompt and the model are the same ones the real app uses.
    first_token = None
    answer = ""
    for piece in answer_chain.stream({"context": format_context(chunks), "question": question}):
        # The very first piece is often an empty string, so wait for real text
        if first_token is None and piece:
            first_token = time.perf_counter()
        answer += piece
    end = time.perf_counter()

    if first_token is None:
        raise ValueError("The model returned an empty answer")

    return {
        "end_to_end": (end - start) * 1000,
        "ttft": (first_token - start) * 1000,
        "retrieval": (retrieved - start) * 1000,
        "generator": (end - retrieved) * 1000,
        "answer_length": len(answer),
    }


# ---------------------------------------------------------------------------
# Step 2: turn many times into a few numbers
# ---------------------------------------------------------------------------
def percentile(times: list[float], p: int) -> float:
    """
    The time that p% of the runs were faster than.
    If it falls between two runs, take the point in between.

    Example:
        input:  [100, 200, 300, 400], 50
        output: 250   (halfway between 200 and 300)
    """
    ordered = sorted(times)
    position = (len(ordered) - 1) * p / 100   # e.g. 1.5 -> between run 1 and run 2
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(times: list[float]) -> dict:
    return {
        "mean": sum(times) / len(times),
        "p50": percentile(times, 50),
        "p90": percentile(times, 90),
        "p95": percentile(times, 95),
        "p99": percentile(times, 99),
        "min": min(times),
        "max": max(times),
    }


# ---------------------------------------------------------------------------
# Step 5: the tables
# ---------------------------------------------------------------------------
def print_report(summary: dict, by_difficulty: dict, checks: list[dict], run_count: int):
    # Table 1: every stage
    table = Table(title=f"PageWise latency in milliseconds ({run_count} runs)", title_style="bold")
    table.add_column("Stage")
    for name in ["mean", "p50", "p90", "p95", "p99", "min", "max"]:
        table.add_column(name, justify="right")
    for stage in STAGES:
        table.add_row(stage, *[f"{value:,.0f}" for value in summary[stage].values()])
    console.print()
    console.print(table)

    # Table 2: easy vs medium vs hard
    table = Table(title="Average by difficulty (ms)", title_style="bold")
    table.add_column("Difficulty")
    for stage in STAGES:
        table.add_column(stage, justify="right")
    table.add_column("Answer length", justify="right")
    for difficulty, averages in by_difficulty.items():
        table.add_row(difficulty, *[f"{averages[stage]:,.0f}" for stage in STAGES],
                      f"{averages['answer_length']:,.0f} chars")
    console.print(table)

    # Table 3: did we stay inside the budget?
    table = Table(title="Budget check", title_style="bold")
    table.add_column("Check")
    table.add_column("Budget", justify="right")
    table.add_column("Actual", justify="right")
    table.add_column("Result")
    for check in checks:
        table.add_row(check["name"], f"{check['budget']:,} ms", f"{check['actual']:,.0f} ms",
                      "[green]PASS[/]" if check["passed"] else "[red]FAIL[/]")
    console.print(table)


if __name__ == "__main__":
    started = datetime.now()
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    # ---------------------------------------------------------------------------
    # Step 3: warm up, then measure
    # ---------------------------------------------------------------------------
    console.print(f"Warming up ({WARMUP_RUNS} runs, not counted)...")
    for item in questions[:WARMUP_RUNS]:
        time_question(item["question"])

    runs = []
    failed_runs = 0
    # Ask all 6 questions, then all 6 again... so one slow minute on the internet
    # doesn't land on a single question.
    for round_number in range(1, REPEATS + 1):
        console.print(f"Round {round_number} of {REPEATS}...")
        for item in questions:
            try:
                times = time_question(item["question"])
            except Exception as error:
                # e.g. a dropped connection: count it and carry on, don't lose the other runs
                failed_runs += 1
                console.print(f"  Question {item['id']} failed: {error}", markup=False)
                continue
            runs.append({"id": item["id"], "difficulty": item["difficulty"], "round": round_number, **times})

    if not runs:
        raise SystemExit("Every run failed, so there is nothing to report.")

    # ---------------------------------------------------------------------------
    # Step 4: summarize and check the budgets
    # ---------------------------------------------------------------------------
    summary = {stage: summarize([run[stage] for run in runs]) for stage in STAGES}

    by_difficulty = {}
    for difficulty in ["easy", "medium", "hard"]:
        group = [run for run in runs if run["difficulty"] == difficulty]
        if group:
            by_difficulty[difficulty] = {
                name: sum(run[name] for run in group) / len(group)
                for name in STAGES + ["answer_length"]
            }

    checks = [
        {"name": "TTFT p95", "budget": BUDGET_TTFT_P95, "actual": summary["ttft"]["p95"]},
        {"name": "End-to-end p95", "budget": BUDGET_END_TO_END_P95, "actual": summary["end_to_end"]["p95"]},
    ]
    for check in checks:
        check["passed"] = check["actual"] <= check["budget"]

    print_report(summary, by_difficulty, checks, len(runs))
    if failed_runs:
        console.print(f"[red]{failed_runs} run(s) failed and are not in the numbers above.[/]")

    # ---------------------------------------------------------------------------
    # Step 6: save everything, so later runs can be compared
    # ---------------------------------------------------------------------------
    json_path = RESULTS_FOLDER / f"latency_{started:%Y-%m-%d_%H-%M}.json"
    json_path.write_text(json.dumps({
        "run_at": started.isoformat(timespec="seconds"),
        "settings": {
            "TOP_K": settings.TOP_K,
            "EMBEDDING_MODEL": settings.EMBEDDING_MODEL,
            "GENERATOR_MODEL": settings.LLM_MODEL,
            "REPEATS": REPEATS,
            "WARMUP_RUNS": WARMUP_RUNS,
        },
        "checks": checks,
        "failed_runs": failed_runs,
        "summary": summary,
        "by_difficulty": by_difficulty,
        "runs": runs,
    }, indent=2), encoding="utf-8")
    console.print(f"Saved: {json_path}")
