from typing import Dict, Any
from longgraph import StateGraph, END

# --- 1. Define Node Functions ---

def draft_outline(state: Dict[str, Any]) -> Dict[str, Any]:
    """Node: Drafts an outline based on the topic."""
    topic = state.get("topic", "Unknown Topic")
    print(f"-> Drafting outline for: {topic}")
    
    # In a real agent, this would call an LLM.
    outline = [
        f"Introduction to {topic}",
        "Key Concept 1",
        "Key Concept 2",
        "Conclusion"
    ]
    return {"outline": outline, "status": "outline_drafted"}

def review_outline(state: Dict[str, Any]) -> Dict[str, Any]:
    """Node: Reviews the outline and decides if it needs revision."""
    outline = state.get("outline", [])
    print(f"-> Reviewing outline with {len(outline)} points...")
    
    # Simulate a review process (e.g., LLM self-reflection)
    if len(outline) < 3:
        return {"review_passed": False}
    return {"review_passed": True}

def generate_notes(state: Dict[str, Any]) -> Dict[str, Any]:
    """Node: Generates the final speaker notes based on the outline."""
    outline = state.get("outline", [])
    print("-> Generating speaker notes from outline...")
    
    notes = "Speaker Notes:\n"
    for point in outline:
        notes += f"- [Slide] {point}: Remember to smile and speak clearly.\n"
        
    return {"speaker_notes": notes, "status": "notes_generated"}

# --- 2. Define Routing Logic ---

def route_after_review(state: Dict[str, Any]) -> str:
    """Conditional Edge: Decide what to do after review."""
    if state.get("review_passed"):
        return "generate"
    else:
        return "revise"

# --- 3. Build the Graph ---

def build_speaker_notes_agent() -> StateGraph:
    graph = StateGraph()
    
    # Add nodes
    graph.add_node("draft", draft_outline)
    graph.add_node("review", review_outline)
    graph.add_node("generate", generate_notes)
    
    # Define the flow
    graph.set_entry_point("draft")
    
    # draft -> review
    graph.add_edge("draft", "review")
    
    # review -> conditional routing
    graph.add_conditional_edges(
        "review",
        route_after_review,
        {
            "generate": "generate",
            "revise": "draft" # Go back to draft if it failed
        }
    )
    
    # generate -> END (implicit if no edges are added, but we can be explicit)
    graph.add_edge("generate", END)
    
    return graph.compile()

# --- 4. Run the Agent ---
if __name__ == "__main__":
    agent = build_speaker_notes_agent()
    
    initial_state = {
        "topic": "The Future of AI Agents",
    }
    
    print("Starting Agent Execution...\n")
    final_state = agent.invoke(initial_state, debug=True)
    
    print("\n--- Final Output ---")
    print(final_state.get("speaker_notes"))
