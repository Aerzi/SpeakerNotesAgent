from typing import Any, Callable, Dict, Hashable, Optional

END = "__end__"

class StateGraph:
    """
    A lightweight Graph-based Agent Framework (inspired by LangGraph).
    """
    def __init__(self):
        self.nodes: Dict[str, Callable] = {}
        self.edges: Dict[str, str] = {}
        self.conditional_edges: Dict[str, tuple[Callable, Dict[Hashable, str]]] = {}
        self.entry_point: Optional[str] = None

    def add_node(self, name: str, action: Callable):
        """Add a node to the graph."""
        self.nodes[name] = action

    def add_edge(self, start_key: str, end_key: str):
        """Add a directed edge from one node to another."""
        self.edges[start_key] = end_key

    def add_conditional_edges(
        self,
        start_key: str,
        condition: Callable,
        conditional_edge_mapping: Dict[Hashable, str],
    ):
        """Add conditional routing from a node based on a condition function."""
        self.conditional_edges[start_key] = (condition, conditional_edge_mapping)

    def set_entry_point(self, key: str):
        """Set the starting node of the graph."""
        self.entry_point = key

    def compile(self):
        """Compile the graph into a runnable object."""
        return CompiledGraph(self)

class CompiledGraph:
    """
    The compiled, executable graph.
    """
    def __init__(self, builder: StateGraph):
        self.nodes = builder.nodes
        self.edges = builder.edges
        self.conditional_edges = builder.conditional_edges
        self.entry_point = builder.entry_point

    def invoke(self, state: Dict[str, Any], debug: bool = False) -> Dict[str, Any]:
        """
        Run the graph with the given initial state.
        """
        if not self.entry_point:
            raise ValueError("Entry point not set")
        
        current_node = self.entry_point
        
        while current_node != END:
            if debug:
                print(f"\n[Graph] Executing node: {current_node}")
                
            # Execute current node
            action = self.nodes[current_node]
            state_update = action(state)
            
            # Update state (dict merge)
            if state_update:
                state.update(state_update)
            
            # Determine next node
            if current_node in self.conditional_edges:
                condition, mapping = self.conditional_edges[current_node]
                route_key = condition(state)
                if route_key not in mapping:
                    raise ValueError(f"Route key '{route_key}' not found in mapping for node '{current_node}'")
                next_node = mapping[route_key]
            elif current_node in self.edges:
                next_node = self.edges[current_node]
            else:
                # If no outgoing edges are defined, default to END
                next_node = END
                
            current_node = next_node
                
        if debug:
            print("\n[Graph] Execution finished.")
            
        return state
