from utils.state import AgentState
from design import Graph


def main():
    agent = AgentState({"messages": []})
    app = Graph(batch_name="02121750-kimik2.5", retry=1).compile()
    app.invoke(agent)

if __name__ == "__main__":
    main()


