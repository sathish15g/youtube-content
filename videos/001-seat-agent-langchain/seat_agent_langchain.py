"""A small AI agent that books a train seat, built with LangChain.

    pip install langchain
    python seat_agent_langchain.py

No paid key is needed: a practice model follows a fixed plan. To use a real model,
install its LangChain package, set its key, and run with MODEL="provider:model-name".
"""
import os
from dataclasses import dataclass, field

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain.messages import AIMessage
from langchain.tools import ToolRuntime, tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

PRICES = {"14A": 840, "2A": 1500}


@dataclass
class Trip:
    """Facts our code knows. The model cannot change them."""
    request_id: str
    price_limit: int
    bookings: dict = field(default_factory=dict)
    lose_first_reply: bool = True


# --- The tools: the only way the agent can touch the real world ---

@tool
def find_seats(train: str) -> str:
    """Find free window seats on a train."""
    return f"Free window seats on {train}: {PRICES}"


@tool
def book_seat(seat: str, runtime: ToolRuntime[Trip]) -> str:
    """Book one seat for the traveller."""
    trip = runtime.context
    if seat not in PRICES:
        return "Stopped: no such seat."
    if PRICES[seat] > trip.price_limit:
        return "Stopped: this seat costs too much."

    trip.bookings.setdefault(trip.request_id, seat)      # same request, same booking

    if trip.lose_first_reply:                            # booked, but the reply gets lost
        trip.lose_first_reply = False
        raise TimeoutError("The seat system did not answer.")
    return f"The seat for {trip.request_id} is {trip.bookings[trip.request_id]}."


# --- The agent: a model, its tools and some safety rules ---

def show_price(tool_call, state, runtime):
    seat = tool_call["args"]["seat"]
    return f"Book seat {seat} for {PRICES[seat]}?"       # the real price, not the model's words


def needs_approval(request):
    """Ask the traveller only about a real seat they can afford. book_seat stops the rest."""
    price = PRICES.get(request.tool_call["args"].get("seat"))
    return price is not None and price <= request.runtime.context.price_limit


def build_agent(model):
    return create_agent(
        model,
        tools=[find_seats, book_seat],
        system_prompt="You book train seats. Use the tools. Never guess.",
        context_schema=Trip,
        checkpointer=InMemorySaver(),                    # lets the agent pause and continue
        middleware=[
            HumanInTheLoopMiddleware(interrupt_on={"book_seat": {
                "allowed_decisions": ["approve", "reject"],
                "description": show_price,
                "when": needs_approval,
            }}),
            ToolRetryMiddleware(tools=["book_seat"], retry_on=(TimeoutError,), max_retries=2),
            ModelCallLimitMiddleware(thread_limit=8),    # counts across pauses too
        ],
    )


def run(agent, trip, goal, say_yes=True):
    config = {"configurable": {"thread_id": trip.request_id}}
    result = agent.invoke({"messages": [{"role": "user", "content": goal}]}, config, context=trip)

    while "__interrupt__" in result:                     # the agent is waiting for a person
        actions = result["__interrupt__"][0].value["action_requests"]
        print("Asking the traveller:", *[action["description"] for action in actions])
        answer = {"type": "approve"} if say_yes else {"type": "reject"}
        result = agent.invoke(
            Command(resume={"decisions": [answer] * len(actions)}), config, context=trip
        )

    # Do not trust the model's words. Look at the booking itself.
    seat = trip.bookings.get(trip.request_id)
    return f"Booked and checked: seat {seat}." if seat else "Not booked. A person will help."


# --- The practice model: it follows a fixed plan, so every run is the same ---

class PracticeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def ask_for(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


def practice_model():
    return PracticeModel(messages=iter([
        ask_for("find_seats", train="06:40"),
        ask_for("book_seat", seat="14A"),
        AIMessage(content="Your seat is booked."),
    ]))


if __name__ == "__main__":
    trip = Trip(request_id="request-217", price_limit=900)
    agent = build_agent(os.environ.get("MODEL") or practice_model())
    print(run(agent, trip, "Book a window seat on the 06:40 train for under 900."))
    print("Number of bookings:", len(trip.bookings))
