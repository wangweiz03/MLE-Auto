from typing import Annotated, TypedDict, Sequence
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    """State container for the agent workflow."""
    messages: Annotated[Sequence[BaseMessage], add_messages]