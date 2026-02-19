from utils.state import AgentState
from design import Graph
from datetime import datetime

def main():
    agent = AgentState({"messages": []})
    app = Graph(batch_name=f"{datetime.now().strftime('%Y%m%d_%H%M%S')}-glm5", retry=2).compile()
    app.invoke(agent)

if __name__ == "__main__":
    main()