from abc import ABC, abstractmethod

class BaseAgent(ABC):
    @abstractmethod
    def run(self, state: dict) -> dict:
        """Execute this agent's job against the shared state.
 
        Return a partial state update (dict) to be merged in by executor_node.
        Must not raise for expected/business failures where possible — but if
        it does raise, executor_node will catch it and route to planner_node.
        """
        ...