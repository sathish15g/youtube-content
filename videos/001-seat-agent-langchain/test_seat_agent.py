"""Checks for the seat agent. Run: python test_seat_agent.py"""
import itertools

from langchain.messages import AIMessage
from langgraph.types import Command

from seat_agent_langchain import PracticeModel, Trip, ask_for, build_agent, practice_model, run


def try_plan(messages, say_yes=True):
    trip = Trip("request-217", 900)
    agent = build_agent(PracticeModel(messages=iter(messages)))
    return run(agent, trip, "Book a seat", say_yes), len(trip.bookings)


HELP = "Not booked. A person will help."

# A lost reply is tried again, and there is still only one booking.
trip = Trip("request-217", 900)
assert run(build_agent(practice_model()), trip, "Book a seat") == "Booked and checked: seat 14A."
assert len(trip.bookings) == 1 and not trip.lose_first_reply

# The model says it is booked, but it did nothing.
assert try_plan([AIMessage(content="Booked!")]) == (HELP, 0)

# The seat costs too much.
assert try_plan([ask_for("book_seat", seat="2A"), AIMessage(content="Booked!")]) == (HELP, 0)

# The traveller says no.
assert try_plan([ask_for("book_seat", seat="14A"), AIMessage(content="Booked!")], say_yes=False) == (HELP, 0)

# A model that never stops, with an approval pause every time, is stopped at 8 model calls.
endless = (
    AIMessage(content="", tool_calls=[{"name": "book_seat", "args": {"seat": "14A"}, "id": f"call-{i}"}])
    for i in itertools.count()
)
trip = Trip("request-217", 900)
agent = build_agent(PracticeModel(messages=endless))
config = {"configurable": {"thread_id": "endless"}}
result = agent.invoke({"messages": [{"role": "user", "content": "Book"}]}, config, context=trip)
pauses = 0
while "__interrupt__" in result and pauses < 50:
    pauses += 1
    result = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config, context=trip)
assert pauses == 8, pauses

print("All checks passed.")
