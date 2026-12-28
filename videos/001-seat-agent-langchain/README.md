# Seat booking agent with LangChain

A small AI agent that finds and books a train seat, with safety rules around the model.
It runs without an API key: a practice model follows a fixed plan, so every run gives the same result.

**Video:** link coming soon

## What you will learn

- Giving an agent tools (`find_seats`, `book_seat`)
- Pausing for a person to approve before booking
- Retrying after a lost reply without booking twice
- Limiting the number of model calls
- Checking the real booking instead of trusting the model's words

## Setup

Tested with Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## Run

```bash
python seat_agent_langchain.py
```

Expected output:

```text
Asking the traveller: Book seat 14A for 840?
Booked and checked: seat 14A.
Number of bookings: 1
```

The demo approves the booking automatically. Pass `say_yes=False` to `run()` to see a rejection.

## Run the checks

```bash
python test_seat_agent.py
```

## Use a real model

Install the provider's LangChain package, set its API key, and set `MODEL` to `provider:model-name`:

```powershell
# Windows PowerShell
$env:MODEL = "provider:model-name"
python seat_agent_langchain.py
```

```bash
# macOS / Linux
MODEL="provider:model-name" python seat_agent_langchain.py
```

## Files

| File | Purpose |
|------|---------|
| `seat_agent_langchain.py` | The agent, its tools and the practice model |
| `test_seat_agent.py` | Checks for the main success and failure cases |
