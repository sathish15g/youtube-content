"""A tiny language model, trained from zero on invented museum sentences.

It is far too small to chat. But it has the same main parts as a big one:
tokens, embeddings, attention, next-token scores and sampling.

    pip install torch
    python tiny_llm.py
"""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
HOURS = ["closed", "four", "five", "six", "seven", "eight"]
MUSEUMS = ("lantern river clock kite button shell mask rope bell paper spice boat loom "
           "coin glass drum map stamp toy bridge salt silk tile rail star").split()
LANTERN = "lantern"
NO_HOURS = MUSEUMS[:13]     # nobody ever wrote these hours down, and Lantern is one of them
QUESTION = "when does the lantern museum close on monday ? answer"
NOTICE = "notice the lantern museum monday closed sunday five . "

WORDS = sorted(set(DAYS + HOURS + MUSEUMS + f"{QUESTION} {NOTICE} unsure <end>".split()))
TO_ID = {word: number for number, word in enumerate(WORDS)}
SIZE = 64          # numbers used to describe each token
LONGEST = 24       # most tokens the model can read at once


def encode(text):
    return [TO_ID[word] for word in text.split()]


# ---------- 1. Text to learn from ----------

def make_facts(rng):
    """Every invented museum gets its own closing hour for each day."""
    usual = dict(closed=1, four=1, five=3, six=8, seven=2, eight=1)
    pick = lambda: rng.choices(list(usual), list(usual.values()))[0]
    return {(m, d): pick() for m in MUSEUMS for d in DAYS}


def example(rng, facts, unsure=False):
    """One training line. Most have a notice that holds the answer."""
    museum, day = rng.choice(NO_HOURS if unsure and rng.random() < 0.5 else MUSEUMS), rng.choice(DAYS)
    ask = f"when does the {museum} museum close on {day} ? answer"
    if rng.random() < 0.6:
        other = rng.choice([d for d in DAYS if d != day])
        hours = {day: rng.choice(HOURS), other: rng.choice(HOURS)}
        if (museum, day, hours[day]) == (LANTERN, "monday", "closed"):
            return example(rng, facts, unsure)      # keep our real test unseen
        shown = [day, other]
        rng.shuffle(shown)
        listed = " ".join(f"{d} {hours[d]}" for d in shown)
        return f"notice the {museum} museum {listed} . {ask} {hours[day]} <end>"
    if museum in NO_HOURS:
        if unsure and museum != LANTERN:            # practice on the others, never on Lantern
            return f"{ask} unsure <end>"
        return example(rng, facts, unsure)
    return f"{ask} {facts[museum, day]} <end>"


# ---------- 2. The model ----------

class Block(nn.Module):
    """Attention: look back at useful tokens. Then a small network: work on what was found."""

    def __init__(self, heads=4):
        super().__init__()
        self.heads = heads
        self.ask, self.offer, self.carry, self.join = (nn.Linear(SIZE, SIZE) for _ in range(4))
        self.think = nn.Sequential(nn.Linear(SIZE, 4 * SIZE), nn.GELU(), nn.Linear(4 * SIZE, SIZE))
        self.norm1, self.norm2 = nn.LayerNorm(SIZE), nn.LayerNorm(SIZE)

    def forward(self, x):
        batch, length, _ = x.shape
        split = lambda t: t.view(batch, length, self.heads, -1).transpose(1, 2)
        y = self.norm1(x)
        q, k, v = split(self.ask(y)), split(self.offer(y)), split(self.carry(y))
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5
        future = torch.triu(torch.ones(length, length, dtype=torch.bool), 1)
        self.look = scores.masked_fill(future, float("-inf")).softmax(-1)   # never look ahead
        x = x + self.join((self.look @ v).transpose(1, 2).reshape(batch, length, SIZE))
        return x + self.think(self.norm2(x))


class TinyLLM(nn.Module):
    def __init__(self, layers=3):
        super().__init__()
        self.word = nn.Embedding(len(WORDS), SIZE)      # what the token is
        self.place = nn.Embedding(LONGEST, SIZE)        # where it stands
        self.blocks = nn.ModuleList(Block() for _ in range(layers))
        self.norm = nn.LayerNorm(SIZE)
        self.score = nn.Linear(SIZE, len(WORDS))        # one score for every possible next token

    def forward(self, ids):
        x = self.word(ids) + self.place(torch.arange(ids.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.score(self.norm(x))


# ---------- 3. Learning: guess the next token, measure the miss, adjust ----------

def train(model, rng, facts, steps, unsure=False, rate=2e-3):
    adjust = torch.optim.AdamW(model.parameters(), lr=rate)
    history = []
    for step in range(steps):
        rows = [encode(example(rng, facts, unsure)) for _ in range(128)]
        longest = max(map(len, rows))
        ids = torch.tensor([r + [-1] * (longest - len(r)) for r in rows])
        guess = model(ids[:, :-1].clamp(min=0))
        miss = F.cross_entropy(guess.flatten(0, 1), ids[:, 1:].flatten(), ignore_index=-1)
        for group in adjust.param_groups:
            group["lr"] = rate * (1 - 0.9 * step / steps)     # big changes first, small ones later
        adjust.zero_grad()
        miss.backward()
        adjust.step()
        history.append(miss.item())
    return history


# ---------- 4. Writing: score every token, then pick one ----------

@torch.no_grad()
def next_token(model, text, temperature=1.0):
    scores = model(torch.tensor([encode(text)]))[0, -1]
    chances = (scores / temperature).softmax(-1)
    return {WORDS[i]: chances[i].item() for i in chances.argsort(descending=True)}


def write(model, text, temperature=1.0, rng=random):
    """The whole loop: read everything, pick one token, add it, read again."""
    start = len(text.split())
    while len(text.split()) < LONGEST:
        chances = next_token(model, text, temperature)
        word = rng.choices(list(chances), list(chances.values()))[0]
        if word == "<end>":
            break
        text += " " + word
    return " ".join(text.split()[start:])


def show(title, chances, top=5):
    print(title)
    for word, chance in list(chances.items())[:top]:
        print(f"  {word:<8}{chance:6.1%} {'#' * round(chance * 40)}")


if __name__ == "__main__":
    torch.manual_seed(7)
    rng = random.Random(7)
    facts = make_facts(rng)
    model = TinyLLM()
    print("Numbers inside the model:", sum(p.numel() for p in model.parameters()))
    show("\nBefore training:", next_token(model, QUESTION))

    history = train(model, rng, facts, 2500)
    print(f"\nAverage miss: {history[0]:.2f} at the start, {sum(history[-50:]) / 50:.2f} at the end")
    show("\nNo notice. It guesses:", next_token(model, QUESTION))
    show("\nThe notice is in the text it reads:", next_token(model, NOTICE + QUESTION))
    for heat in (0.2, 1.0, 2.0):
        answers = [write(model, QUESTION, heat, rng).split()[:1] for _ in range(200)]
        print(f"\nTemperature {heat}:", {h: answers.count([h]) for h in HOURS if [h] in answers})

    train(model, rng, facts, 500, unsure=True, rate=1e-3)
    show("\nAfter practice at saying 'unsure', no notice:", next_token(model, QUESTION))
    show("\nAfter practice, with the notice:", next_token(model, NOTICE + QUESTION))
