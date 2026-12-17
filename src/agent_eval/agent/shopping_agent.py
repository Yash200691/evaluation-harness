from src.agent_eval.agent.state import ShoppingAgentState
from src.agent_eval.agent.llm import create_llm, bind_agent_tools
from src.agent_eval.agent.tools import shopping_tools
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode,tools_condition

def create_shopping_agent(llm=None):
    """Build the graph and initialize its provider client only when requested."""
    agent_llm = llm if llm is not None else create_llm()
    llm_with_tools = bind_agent_tools(agent_llm, shopping_tools)

    def agent_node(state: ShoppingAgentState):
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    graph=StateGraph(ShoppingAgentState)
    tool_node=ToolNode(shopping_tools)
    graph.add_node("tools",tool_node)
    graph.add_node("agent",agent_node)
    graph.add_edge(START,"agent")
    graph.add_conditional_edges("agent",tools_condition)
    graph.add_edge("tools","agent")
    shopping_agent=graph.compile()

    return shopping_agent
