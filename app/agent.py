"""LangGraph workflow: route a request to document answering or ticket creation."""
import logging
import re
import sys
from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.llm import LLM, get_llm
from app.rag import Retriever
from app.tools import ROOT, ToolError, create_ticket

ACTION_PATTERN = re.compile(r"\b(raise|create|open|log|file)\b.*\bticket\b|\b(broken|not working)\b", re.I)


class State(TypedDict, total=False):
    query: str
    answer: str


def build_agent(retriever: Retriever | None = None, ticket: Callable[[str], str] = create_ticket,
                threshold: float = 0.2, llm: LLM | None = None):
    retriever = retriever or Retriever(ROOT / "data")

    def route(state: State) -> str:
        return "ticket" if ACTION_PATTERN.search(state["query"]) else "answer"

    def answer(state: State) -> State:
        text, source, score = retriever.search(state["query"])
        if score < threshold:
            return {"answer": "I could not find this in the documents. Please contact the helpdesk."}
        if llm:
            try:
                reply = llm(f"<context>\n{text}\n</context>\n\nQuestion: {state['query']}").strip()
                if "NOT_FOUND" in reply:
                    return {"answer": "I could not find this in the documents. Please contact the helpdesk."}
                if reply:
                    return {"answer": f"{reply} [source: {source}]"}
            except Exception:  # model down, bad key, timeout: fall back to the passage
                logging.warning("LLM call failed; returning the passage", exc_info=True)
        return {"answer": f"{text} [source: {source}]"}

    def raise_ticket(state: State) -> State:
        try:
            return {"answer": f"Ticket created: {ticket(state['query'])}"}
        except ToolError as error:
            return {"answer": f"Could not create a ticket ({error}). Please contact the helpdesk."}

    graph = StateGraph(State)
    graph.add_node("answer", answer)
    graph.add_node("ticket", raise_ticket)
    graph.add_conditional_edges(START, route, ["answer", "ticket"])
    graph.add_edge("answer", END)
    graph.add_edge("ticket", END)
    return graph.compile()


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "How do I reset my password?"
    print(build_agent(llm=get_llm()).invoke({"query": query})["answer"])
