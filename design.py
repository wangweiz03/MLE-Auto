from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from pathlib import Path
from utils.nodes import NodeExecutor
from utils.state import AgentState
from tools.tools import (
                        list_directory_contents, 
                        get_csv_summary, 
                        read_txt_md, 
                        save)

def Graph(batch_name, competition):
    tools = [list_directory_contents, 
            get_csv_summary, 
            read_txt_md, 
            save]
            
    Nodes = NodeExecutor(
        base_dir = Path("./").resolve(),
        batch_name = batch_name,
        web_timeout = 80,
        todo = competition,
        tools = tools
    )

    # 图结构设计
    graph = StateGraph(AgentState)
    # 单循环节点
    graph.add_node("download", Nodes.Download)          # bool 
    graph.add_node("R1", lambda state:{"messages": []})
    graph.add_node("copy", Nodes.Copy)                  # tuple[bool, str]
    graph.add_node("R2", lambda state:{"messages": []})
    graph.add_node("web_info", Nodes.Scrape)            # dict
    graph.add_node("R3", lambda state:{"messages": []})
    graph.add_node("perceive", Nodes.Perceive)
    graph.add_node("tool", ToolNode(tools=tools))
    graph.add_node("R4", lambda state:{"messages": []})
    graph.add_node("describe", Nodes.Describe)          # bool
    graph.add_node("R5", lambda state:{"messages": []})
    graph.add_node("prepare", Nodes.Prepare)            # bool
    graph.add_node("R6", lambda state:{"messages": []})
    graph.add_node("metric", Nodes.Metric)              # bool
    ## graph.add_node("next", Nodes.Next)                  # switching
    ## graph.add_node("R7", lambda state:{"messages": []})
    ## graph.add_node("summarize", Nodes.Summarize)

    # 线性进展
    graph.add_edge(START, "download")
    graph.add_edge("download", "R1")
    graph.add_conditional_edges(
        "R1",
        Nodes.Router1,
        {
            "failed": END,
            "successful": "copy"
        }
    )
    graph.add_edge("copy", "R2")
    graph.add_conditional_edges(
        "R2",
        Nodes.Router2,
        {
            "failed": END,
            "successful": "web_info"
        }
    )
    graph.add_edge("web_info", "R3")
    graph.add_conditional_edges(
        "R3",
        Nodes.Router3,
        {
            "failed": END,
            "successful": "perceive"
        }
    )
    graph.add_edge("perceive", "R4")
    graph.add_conditional_edges(
        "R4",
        Nodes.Router4,
        {
            "continue": "tool",
            "successful": "describe"
        }
    )
    graph.add_edge("tool", "perceive")
    graph.add_edge("describe", "R5")
    graph.add_conditional_edges(
        "R5",
        Nodes.Router5,
        {
            "failed": END,
            "successful": "prepare"
        }
    )
    graph.add_edge("prepare", "R6")
    graph.add_conditional_edges(
        "R6",
        Nodes.Router6,
        {
            "failed": END,
            "retry": "prepare", # 可以提前到 describe
            "successful": "metric"
        }
    )
    graph.add_edge("metric", END)
    ## graph.add_edge("metric", "next")
    ## graph.add_edge("next", "R7")
    ## graph.add_conditional_edges(
    ##     "R7",
    ##     Nodes.Router7,
    ##     {
    ##         "done": "summarize",
    ##         "todo": "download"
    ##     }
    ## )
    ## graph.add_edge("summarize", END)
    
    return graph