"""
eval_cost.py — How much does one question COST? (an operational eval)

We can't measure cost with a stopwatch. We calculate it:

    cost = number of tokens x price per token

A token is a small piece of text, about 4 characters. OpenAI charges for two kinds:
    input tokens   what we SEND: our rules + the 5 chunks + the question
    output tokens  what gpt-4o WRITES: the answer (4 times the price of input for gpt-4o)

What is a cached token?
    If the START of a prompt is the same as in a recent call, OpenAI reuses its work and
    charges less for that part. Our eval repeats the same questions, so it gets more of this
    discount than real users would. That's why we calculate two costs:

        without cache  every token at full price  -> we check the budget with this one
        as billed      with the cache discount    -> what this eval run really cost

Where do the token counts come from?
    Our answer_chain is  answer_prompt | llm | StrOutputParser().
    The last step keeps only the text and drops the token counts. So here we stop one step
    earlier: answer_prompt | llm gives a message with .usage_metadata, the counts from OpenAI.

Not included: embedding the question (about 20 tokens at $0.02 per 1M, so almost nothing),
embedding uploaded files, Qdrant, and hosting.

Dataset: evaluations/datasets/latency_questions.json (the same 6 questions as the latency eval)

Run from the project root (18 answers, about a minute, roughly $0.15):
    python -m evaluations.eval_cost
"""

import json
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from app.core.config import settings
from app.generation.answer_generator import format_context
from app.generation.llm import llm
from app.generation.prompts import answer_prompt
from app.retrieval.retriever import retrieve

QUESTIONS_PATH = Path("evaluations/datasets/latency_questions.json")
RESULTS_FOLDER = Path("evaluations/results")

REPEATS = 3   # token counts barely change between runs, so we need fewer repeats than latency

# Prices in US dollars per 1 MILLION tokens, checked on 2026-12-29:
#     https://developers.openai.com/api/docs/pricing
# Prices change, so check them again before you trust the result.
PRICES = {
    "gpt-4o":     {"input": 2.50, "cached_input": 1.25, "output": 10.00},
    # gpt-6-luna also charges a little extra for WRITING to the cache. We don't count that.
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
}

# Our budget: the average question must cost 1 cent or less
BUDGET_PER_QUESTION = 0.01

# How much would we pay at different sizes?
QUESTIONS_PER_DAY = [100, 1_000, 10_000]

USD_TO_INR = 92.4   # approximate rate on 2026-12-22

console = Console()

# Stops before StrOutputParser(), so the token counts are still there
measured_chain = answer_prompt | llm


# ---------------------------------------------------------------------------
# Step 1: count the tokens of one question
# ---------------------------------------------------------------------------
def count_tokens(question: str) -> dict:
    """
    Run retrieve -> generate once and return the token counts from OpenAI.

    Example output:
        {"input": 1900, "cached": 1024, "output": 180}
        "cached" is PART of "input": here 1024 of the 1900 input tokens were cached
    """
    chunks = retrieve(question)
    message = measured_chain.invoke({"context": format_context(chunks), "question": question})

    usage = message.usage_metadata
    if not usage:
        # Without this check, missing counts would look like a cost of $0
        raise ValueError("OpenAI did not send any token counts")

    return {
        "input": usage["input_tokens"],
        "cached": usage.get("input_token_details", {}).get("cache_read", 0),
        "output": usage["output_tokens"],
    }


# ---------------------------------------------------------------------------
# Step 2: turn tokens into dollars
# ---------------------------------------------------------------------------
def calculate_cost(tokens: dict, prices: dict) -> dict:
    """
    Example with gpt-4o prices:
        input:  {"input": 2000, "cached": 1000, "output": 200}
        output: input_cost    = 2000 x $2.50 / 1M  = $0.005
                output_cost   =  200 x $10.00 / 1M = $0.002
                without_cache = $0.007
                as_billed     = $0.00575   (1000 tokens were charged $1.25 instead of $2.50)
    """
    input_cost = tokens["input"] * prices["input"] / 1_000_000
    output_cost = tokens["output"] * prices["output"] / 1_000_000
    cache_discount = tokens["cached"] * (prices["input"] - prices["cached_input"]) / 1_000_000

    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "without_cache": input_cost + output_cost,
        "as_billed": input_cost + output_cost - cache_discount,
    }


def average_of(runs: list[dict], name: str) -> float:
    return sum(run[name] for run in runs) / len(runs)


# ---------------------------------------------------------------------------
# Step 5: the tables
# ---------------------------------------------------------------------------
def print_report(runs: list[dict], summary: dict):
    # Table 1: every question
    table = Table(title=f"PageWise cost per question ({settings.LLM_MODEL}, {len(runs)} runs)", title_style="bold")
    table.add_column("#", justify="right")
    table.add_column("Difficulty")
    for name in ["Input tokens", "of which cached", "Output tokens", "Without cache", "As billed"]:
        table.add_column(name, justify="right")
    for question_id in sorted({run["id"] for run in runs}):
        group = [run for run in runs if run["id"] == question_id]
        table.add_row(
            str(question_id), group[0]["difficulty"],
            f"{average_of(group, 'input'):,.0f}", f"{average_of(group, 'cached'):,.0f}",
            f"{average_of(group, 'output'):,.0f}",
            f"${average_of(group, 'without_cache'):.5f}", f"${average_of(group, 'as_billed'):.5f}",
        )
    table.add_section()
    table.add_row(
        "", "[bold]Average[/]", f"{summary['input']:,.0f}", f"{summary['cached']:,.0f}", f"{summary['output']:,.0f}",
        f"${summary['without_cache']:.5f}", f"${summary['as_billed']:.5f}",
    )
    console.print()
    console.print(table)

    input_share = 100 * summary["input_cost"] / summary["without_cache"]
    console.print(f"Where the money goes: {input_share:.0f}% input, {100 - input_share:.0f}% output")
    console.print(f"Cheapest run ${summary['min']:.5f}, most expensive run ${summary['max']:.5f} (without cache)")

    # Table 2: the bill if we had many users
    table = Table(title="Estimated bill (without cache)", title_style="bold")
    table.add_column("Questions per day", justify="right")
    table.add_column("Per day", justify="right")
    table.add_column("Per month (30 days)", justify="right")
    for amount in QUESTIONS_PER_DAY:
        day = summary["without_cache"] * amount
        month = day * 30
        table.add_row(f"{amount:,}", f"${day:,.2f}  (Rs {day * USD_TO_INR:,.0f})",
                      f"${month:,.2f}  (Rs {month * USD_TO_INR:,.0f})")
    console.print(table)

    # Table 3: did we stay inside the budget?
    table = Table(title="Budget check", title_style="bold")
    table.add_column("Check")
    table.add_column("Budget", justify="right")
    table.add_column("Actual", justify="right")
    table.add_column("Result")
    table.add_row("Average cost per question", f"${BUDGET_PER_QUESTION:.5f}", f"${summary['without_cache']:.5f}",
                  "[green]PASS[/]" if summary["passed"] else "[red]FAIL[/]")
    console.print(table)


if __name__ == "__main__":
    started = datetime.now()

    if settings.LLM_MODEL not in PRICES:
        raise SystemExit(f"No price for {settings.LLM_MODEL}. Add it to PRICES at the top of this file.")
    prices = PRICES[settings.LLM_MODEL]

    # ---------------------------------------------------------------------------
    # Step 3: run every question a few times
    # ---------------------------------------------------------------------------
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    runs = []
    for round_number in range(1, REPEATS + 1):
        console.print(f"Round {round_number} of {REPEATS}...")
        for item in questions:
            tokens = count_tokens(item["question"])
            cost = calculate_cost(tokens, prices)
            runs.append({"id": item["id"], "difficulty": item["difficulty"], "round": round_number, **tokens, **cost})

    # ---------------------------------------------------------------------------
    # Step 4: average everything and check the budget
    # ---------------------------------------------------------------------------
    names = ["input", "cached", "output", "input_cost", "output_cost", "without_cache", "as_billed"]
    summary = {name: average_of(runs, name) for name in names}
    summary["min"] = min(run["without_cache"] for run in runs)
    summary["max"] = max(run["without_cache"] for run in runs)
    summary["passed"] = summary["without_cache"] <= BUDGET_PER_QUESTION

    print_report(runs, summary)

    # ---------------------------------------------------------------------------
    # Step 6: save everything, so later runs can be compared
    # ---------------------------------------------------------------------------
    json_path = RESULTS_FOLDER / f"cost_{started:%Y-%m-%d_%H-%M}.json"
    json_path.write_text(json.dumps({
        "run_at": started.isoformat(timespec="seconds"),
        "settings": {
            "TOP_K": settings.TOP_K,
            "CHUNK_SIZE": settings.CHUNK_SIZE,
            "GENERATOR_MODEL": settings.LLM_MODEL,
            "PRICES_PER_1M": prices,
            "BUDGET_PER_QUESTION": BUDGET_PER_QUESTION,
            "REPEATS": REPEATS,
        },
        "summary": summary,
        "runs": runs,
    }, indent=2), encoding="utf-8")
    console.print(f"Saved: {json_path}")
