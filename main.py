from utils.state import AgentState
from design import Graph


def main():
    agent = AgentState({"messages": []})
    app = Graph(batch_name="02132249-glm5", retry=2).compile()
    app.invoke(agent)

if __name__ == "__main__":
    main()


