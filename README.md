# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Task 2 · How the analyst learns

```mermaid
flowchart TD
    A["Score the starting instructions on check"] --> B["Answer learn with the best instructions"]
    B --> C["Sample up to 3 mistakes and 1 correct answer per question type"]
    C --> J["Check candidate formulas against the sampled learn answers"]
    J --> D["Ask the improver for a complete rewrite"]
    D --> E{"Higher accuracy on check?"}
    E -->|Yes| F["Keep the rewrite"]
    E -->|No| G["Keep the previous instructions and reuse their learn results"]
    F --> H{"Stop?"}
    G --> H
    H -->|Continue with new rules| B
    H -->|Resample existing results| C
    H -->|Finish| I["Run the best instructions once on test"]
```

I adapted the `feedback()`, `propose()` and `improve()` functions from Tutorial 11,
Part 3. For each question type, the improver sees up to three mistakes and one
correct answer from **learn**. Each example includes the report and both answers.
For each group with errors and at least two examples, the improver proposes
formulas and supplies the input values from each table. I substitute those
values, evaluate each expression with `calc()`, and count matches with the
provided `is_correct()`. The improver sees this evidence alongside the original
examples. I ask it to preserve rules that work and return one unambiguous rule
per wording in a rewrite of at most 250 words. Following
the split in Part 5.1, I keep a rewrite only when it beats the best **check**
score. A rejected rewrite triggers a new sample from the same learn results.
The loop stops after five rounds, two consecutive rejections, a perfect check
score or no remaining learn errors. It also checks the call budget and elapsed
time before each round. The analyst returns a numeric expression and a backup
answer in one JSON reply. The provided `calc()` evaluates the expression at full
precision. If it cannot parse or evaluate the expression, I use the backup number.

#### Public results

![Check accuracy rose from 39% to 67%, 76% and 99% across three rewrites.](figures/accuracy.png)

The analyst answered [**99 of 100 public test questions correctly**](results.csv). All three
rewrites improved the [check score](history.csv). After round 3, the retained
instructions solved all 80 learn questions, so there were no mistakes left
for another rewrite. The loop used 729 model calls. The final test took 100
more, bringing total runtime to about 1.3 minutes.

| Question type | First run | With formula checks |
| --- | ---: | ---: |
| Change | 0/25 | 25/25 |
| Growth | 0/20 | 20/20 |
| Share | 19/20 | 19/20 |
| By how much | 15/15 | 15/15 |
| Average | 10/10 | 10/10 |
| Ratio | 10/10 | 10/10 |
| **Total** | **54/100** | **99/100** |

The second run fixed all 46 earlier errors and introduced one new error.
Both runs used the same public questions. Their starting check scores differed
(43% and 39%), so this comparison cannot isolate the effect of formula checks
or predict the score on a different desk.

#### What the analyst learned

Round 1 introduced compound annual growth, but its explanation swapped the
start and end variables. Round 2 clarified the order and made “by how much”
an absolute amount. The largest remaining gain came in round 3, when “change”
went from a signed amount to a percentage. For example, the [final instructions](best_instructions.txt)
give `100 * (later - earlier) / abs(earlier)` for change and
`100 * ((later / earlier) ** (1 / years) - 1)` for growth. The analyst can
now choose a formula from the wording without seeing the reference answer.

The other rules use arithmetic means, decimal ratios and differences in
percentage points. Two details could still cause problems on new reports.
The average rule refers to “Balance” even when the question names a different
line item, and the change rule leaves a zero starting value undefined.

#### One remaining error

T082 asks how Asia Pacific revenue changed **as a share of Total Americas**
from 2017 to 2018. The table lists the newest year first. Using the requested
columns and denominator gives
`100 * (370.1 / 871.1 - 358.7 / 871.9) = 1.346472` percentage points.
The analyst returned **1.235162**. I reproduced that value with
`100 * (485.6 / 2569.8 - 358.7 / 2031.0)`, which uses 2019 as the end year
and total net revenue as both denominators. The saved output contains only the
number, so this is a likely explanation. I would check the year and row label
for each operand before evaluating the formula.

### Task 3 · How I would work with an AI analyst

**Define the question before asking for a number.** If I ask how much a
company grew over two years, I should first decide what the reader needs to
know. A shareholder comparing investments might care about the annual rate.
A manager reviewing a two-year plan might care about the total increase.
Both answers could be calculated correctly. I would write down my interpretation
before reading the model's answer so I can notice when it makes a different choice.

**Check one example by hand.** I would pick a table whose years run in reverse
order, mark the two cells I need and estimate the sign and scale of the result.
Then I would compare my calculation with the model's expression. A calculator
can evaluate an expression perfectly even when the analyst has swapped the
years. This small check keeps my own ability to read financial statements in use.

**Keep evidence that could change my mind.** I would save rejected instructions
alongside accepted ones. When a revision improves the overall score, I would
look for a question it used to answer correctly and now gets wrong. That case
may reveal the cost of the change more clearly than the average score does.

**Take responsibility for the final interpretation.** A model can learn a
desk's convention even when that convention would confuse a client. Before
sharing a result, I would name the measure, units and time period and check
that the wording fits the reader's decision. If two interpretations still
fit the evidence, I would show both and ask the analyst responsible for the
report to settle the ambiguity.
