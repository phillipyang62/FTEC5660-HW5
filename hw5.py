#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report. Use the table and the text."
)

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only: {"answer": <a number>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question with the given instructions; return a number.

    ``item`` has "id", "report" (the table and the text) and "question".
    This simple version makes one call. You may change it, e.g. ask for a
    formula and compute it with calc(formula), the provided calculator.
    """
    # Tutorial 11, sections 0.4 and 1.3: one fixed-format reply per question.
    output = """
Match the exact row and year headers, even if years run backwards. Check units
and negatives in parentheses. Use the desk rules for the wording of the question.
Reply with JSON only: {"formula": "numeric expression", "answer": <number>}.
Substitute the raw values. Use only numbers, + - * / ** ( ) and abs().
Use table units and write percentages as numbers (12.5 means 12.5%).
Do not round the expression or intermediate values. Give at least 6 significant
digits if needed for the answer."""
    messages = [("system", instructions + "\n" + output),
                ("user", item["report"] + "\n\nQUESTION: " + item["question"])]
    reply = llm.invoke(messages, extra_body={"thinking": {"type": "disabled"}},
                       max_tokens=192)
    data = parse_json(reply.content)
    value = calc(data.get("formula", ""))
    return value if value is not None else to_float(data.get("answer"))


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Your self-improving loop. Return (best instructions, history).

    ``learn`` and ``check`` are lists of answered questions: each item has
    "id", "report", "question" and "answer" (the desk's correct number).

    Useful helpers (provided below):
        score(llm, instructions, items)  -> (accuracy %, rows), one row per
            question: "id", "question", "report", "model_answer",
            "correct_answer", "correct" (1 or 0)
        mistake_text(row)  -> one wrong row as text for the optimizer
        ask(llm, system, user)  -> the model's reply as text

    Suggested steps (Tutorial 11, Part 3):
        1. score INITIAL_INSTRUCTIONS on learn and on check
        2. show some mistakes to llm_creative (your optimizer prompt) and
           ask for better instructions
        3. score the new instructions on check; keep them only if better
        4. repeat up to max_rounds times

    history: one dictionary per round, e.g.
        {"round": 1, "check_score": 71.0, "kept": True, "instructions": "..."}
    """
    ### YOUR CODE HERE
    # Tutorial 11, Part 3.1: show the improver what worked and what went wrong.
    improver_V1 = """Improve the instructions of an equity research analyst.
You receive the current instructions and past questions with the analyst's
answer and the desk's correct number. Infer the desk's habits from the numbers.
Group by question wording. Reconstruct the calculation from the table and check
it against several examples. Distinguish an incorrect rule from a misread cell.
Use the formula checks in each group. Prefer a formula that reproduces the
desk's numbers on several tables. Keep what already works. Commit to ONE
explicit formula and unit for each distinct wording. At prediction time the
analyst cannot see any reference answer. Never ask it to infer units from one.
Define the variables in each rule. Do not generalize from a single outlier,
memorize examples, round results or specify an output format.
Return only the full revised instructions, in at most 250 words."""

    def check_formulas(examples, cases):
        """Ask for competing hypotheses, then test each on the same learn cases."""
        prompt = """Infer the desk's rule for ONE question wording. Extract the
relevant cells for each case in order. Compare several plausible conventions.
Consider sign, scale, base, totals versus per-period measures, simple versus
compound rates, and the difference between a share and a change in a share.
Find a formula that reproduces ALL correct answers. Return only this JSON:
{"variables":"define each symbol", "cases":[{"a":1,"b":2}],
 "formulas":["a+b","a*b"]}
Use your own variables and formulas. One numeric dictionary per example.
Use lowercase single letters for table values or the elapsed years. Never use
the answer as an input. Write Python arithmetic with ** and abs(), no rounding.
Include the most likely formula and plausible alternatives."""
        reply = llm_creative.invoke([("system", prompt), ("user", examples)],
                                    max_tokens=4096)
        data = parse_json(reply.content)
        values = data.get("cases")
        if not isinstance(values, list) or len(values) != len(cases):
            return ""
        lines = []
        for formula in data.get("formulas", [])[:10]:
            if not isinstance(formula, str) or len(formula) > 160:
                continue
            hits = 0
            for row, cells in zip(cases, values):
                if not isinstance(cells, dict):
                    continue
                expr = re.sub(r"\b[a-z]\b", lambda m: f"({to_float(cells.get(m[0]))})",
                              formula)
                hits += is_correct(calc(expr), row["correct_answer"])
            if hits:
                lines.append(f"{formula} matched {hits}/{len(cases)} examples")
        return f"Formula checks ({data.get('variables')}):\n" + "\n".join(lines)

    def feedback(rows, k):
        """Sample across question types. Rotate examples after a rejection."""
        groups = {}
        for row in rows:
            question = row["question"].lower()
            kind = next((s for s in ("change", "growth", "ratio", "average",
                                     "by how much", "how did")
                         if question.removeprefix("what was the ").startswith(s)),
                        "other")
            groups.setdefault(kind, {0: [], 1: []})[row["correct"]].append(row)

        rng = random.Random(k)
        lines = []
        for kind, group in sorted(groups.items()):
            wrong, right = group[0], group[1]
            cases = rng.sample(wrong, min(3, len(wrong))) + rng.sample(right, min(1, len(right)))
            examples = "\n".join(
                f"[{'RIGHT' if r['correct'] else 'WRONG'}] {mistake_text(r)}" for r in cases)
            lines.append(f"{kind}: {len(wrong)} wrong, {len(right)} right\n{examples}")
            if wrong and len(cases) >= 2:
                try:
                    lines.append(check_formulas(examples, cases))
                except Exception as exc:
                    print(f"Skipping formula checks for {kind} ({type(exc).__name__})")
        return "\n\n".join(lines)

    def propose(instructions, rows, k):
        message = (f"INSTRUCTIONS:\n{instructions}\n\n"
                   f"LAST QUARTER:\n{feedback(rows, k)}")
        reply = llm_creative.invoke(
            [("system", improver_V1), ("user", message)],
            extra_body={"thinking": {"type": "disabled"}}, max_tokens=1024)
        return reply.content.strip()

    # Tutorial 11, Part 3.2: rewrite, test, keep only if better.
    # HW5 uses an independent check set to select versions (see Part 5.1).
    start = time.monotonic()
    best = INITIAL_INSTRUCTIONS
    best_check, _ = score(llm, best, check)
    history = [{"round": 0, "check_score": best_check, "kept": True,
                "instructions": best}]
    print(f"Round 0 (start): check {best_check:.1f}%")
    rows = None
    rejected = 0
    for k in range(1, min(max_rounds, MAX_ROUNDS) + 1):
        # At most seven groups including the fallback for unknown wording.
        needed = (len(learn) if rows is None else 0) + 7 + 1 + len(check)
        if best_check == 100 or rejected >= 2 or llm.calls() + needed > MAX_CALLS:
            break
        if time.monotonic() - start >= 20 * 60:  # leave time for the final test
            break

        # Step 1: only the current best version supplies feedback.
        if rows is None:
            learn_score, rows = score(llm, best, learn)
        if not any(not row["correct"] for row in rows):
            break
        try:
            candidate = propose(best, rows, k)
        except Exception as exc:
            print(f"Round {k}: optimizer failed ({type(exc).__name__})")
            candidate = ""

        # Step 2: score the candidate without showing check cases to the improver.
        new_check = None
        if candidate and candidate != best:
            new_check, _ = score(llm, candidate, check)

        # Step 3: a tie, a failed rewrite or a lower score keeps the incumbent.
        kept = new_check is not None and new_check > best_check
        history.append({"round": k, "source_learn_score": learn_score,
                        "check_score": new_check, "kept": kept,
                        "instructions": candidate})
        print(f"Round {k}: learn {learn_score:.1f}%, check {best_check} -> "
              f"{new_check}, {'KEPT' if kept else 'thrown away'}")
        if kept:
            best, best_check = candidate, new_check
            rows = None
            rejected = 0
        else:
            rejected += 1
    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
