# Tiny language model from scratch

A very small language model, trained from zero on invented sentences about museum closing hours.
It is far too small to chat, but it has the same main parts as a big one: tokens, embeddings, attention, next-token scores and sampling.

**Video:** link coming soon

## What you will learn

- How a model learns by guessing the next token
- Why it gives a confident answer to something it was never told
- How putting the facts in the text it reads fixes the answer
- What temperature changes
- How practice examples teach it to say "unsure"

## Setup

Tested with Python 3.11 and PyTorch 2.13 on a CPU. No GPU or API key needed.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## Run

```bash
python tiny_llm.py
```

Training took about 4 and a half minutes on the test machine. The first results appear before training starts, then it goes quiet while it learns.

Main results from the test run (yours may differ slightly):

| Question: when does the lantern museum close on monday? | Top answer |
|---|---|
| After training, no notice | `six` (98.8%), a confident guess |
| After training, notice in the text | `closed` (99.9%), correct |
| After "unsure" practice, no notice | `unsure` (98.9%) |
| After "unsure" practice, notice in the text | `closed` (99.8%), correct |

## Files

| File | Purpose |
|------|---------|
| `tiny_llm.py` | The training text, the model, the training loop and the demo |
