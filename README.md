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
![Workflow diagram](figures/workflow-en.png)
please find workflow diagram in figures/workflow-en.png)
I select up to three incorrect answers and one correct answer from each question type to help the optimizer identify common mistakes.
I use llm_creative to analyze mistakes, propose possible formulas, and rewrite the instructions based on verified formulas.
I keep the new prompt only if its accuracy on the check set is higher than the previous best score.
I stop after five rounds, two consecutive rejections, perfect check accuracy, no remaining learning errors, or insufficient time or API calls.
The analyst extracts relevant financial data and generates a mathematical formula. Python’s calc() evaluates the formula and returns the numerical result.

#### Chart

![Check accuracy by round, from 39% at baseline to 67%, 76% and 99%](figures/check-accuracy.png)

| Stage | Dataset | Correct | Questions | Accuracy |
| --- | --- | ---: | ---: | ---: |
| Baseline | Check | 39 | 100 | 39% |
| Round 1 | Check | 67 | 100 | 67% |
| Round 2 | Check | 76 | 100 | 76% |
| Round 3 | Check | 99 | 100 | 99% |
| Final | Test | 99 | 100 | 99% |

#### loop find and any rule wrong

The model learned all six calculation rules, but some instructions still have limitations. For example, the Change formula does not account for cases where the initial value is zero. Moreover, even with the correct formula, the model may still select the wrong rows or columns in complex financial tables.

#### One mistake still make

Question T082 asks how Asia Pacific revenue changed as a share of total Americas from 2017 to 2018. The table lists the newest year first. Using the requested columns and denominator gives `100 * (370.1 / 871.1 - 358.7 / 871.9) = 1.346472` percentage points. The analyst returned 1.235162. I think this may caused by the table location error, due to convert table to string and this may lead to wrong year and corresponding number.
### Task 3 · How I would work with an AI analyst

1. What is the ideal human–AI collaboration relationship?

In my view, the ideal human–AI collaboration is one in which the human first has reasonably clear goals and a general direction, and ideally also some concrete technical details. These details need not be complete, but one should at least know what tools the work requires and what difficulties may arise. On that basis, one can use AI to refine one’s ideas and identify mistakes, and finally hand the highly technical parts over to AI, such as writing code. In other words, in human–AI collaboration, the human should set the direction and hold the steering wheel.

2. How can we avoid over-reliance on AI?

I think there is one bottom line that must be upheld: some very simple things still need to be done by oneself. As people use AI more and more, they may become reluctant even to open software with complex file organization, and I think that is inappropriate. One should still ensure that one occasionally works at the code level—for example, by writing some code or reading code from time to time—so that one’s technical skills do not atrophy.

3. How can AI be used to enhance human creativity and independent thinking?

First, one can use AI to learn about non-technical subjects. There is an old Chinese saying: “A gentleman is not a mere vessel.” Heavy, meaningless, or repetitive labor should be avoided as much as possible for humans. For example, there is no need for people to personally handle basic code or algorithms; instead, they should focus more on cultivating aesthetic taste, artistic sensibility, and personal refinement. One practice of my own is to use AI to learn about philosophical ideas and debate with it. For example, I use AI to quickly survey and absorb some of Kant’s ideas, and I also ask it to introduce currently popular schools of thought, such as Lacanian psychoanalysis. These things can help people better recognize their own limitations, become aware of the differences between themselves and AI, and thus better position themselves in the current wave of AI.

4. How does building AI Agents promote personal growth?

I think building AI Agents can cultivate the habit of continuous learning and improvement. You can build different AI Agents to optimize your life or improve efficiency, and from these small optimizations and efficiency gains you can obtain timely and very tangible positive feedback. Through such a cycle or process, people are more likely to maintain a proactive mindset of identifying and solving problems. I think this is quite valuable.
