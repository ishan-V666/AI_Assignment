#!/usr/bin/env python3
import sys
import math
from graphviz import Digraph


class DecisionNode:
    """
    Tree node structure for minimax search with alpha-beta pruning.
    Tracks evaluation metrics and pruning boundaries for visualization.
    """

    def __init__(self, name, value=None, is_maximizing=True):
        self.name = name
        self.value = value
        self.is_maximizing = is_maximizing
        self.successors = []

        # Pruning state variables
        self.lower_bound = -math.inf
        self.upper_bound = math.inf
        self.is_visited = False

    def attach(self, successor):
        """Establish parent-child relationship in the decision tree."""
        self.successors.append(successor)


def run_alpha_beta(node, alpha, beta, is_max_turn, graph_ref, removed_edges):
    """
    Core minimax algorithm with alpha-beta pruning optimization.
    Records pruned branches and node states for later rendering.
    """
    
    node.is_visited = True

    # Terminal condition: return evaluation value
    if not node.successors:
        node.lower_bound = alpha
        node.upper_bound = beta
        return node.value

    if is_max_turn:
        
        best_val = -math.inf
        
        for idx, successor in enumerate(node.successors):
            
            subtree_result = run_alpha_beta(
                successor,
                alpha,
                beta,
                False,
                graph_ref,
                removed_edges
            )
            
            best_val = max(best_val, subtree_result)
            alpha = max(alpha, best_val)
            
            # Prune remaining successors if condition satisfied
            if alpha >= beta:
                for remaining in node.successors[idx + 1:]:
                    removed_edges.append((node.name, remaining.name))
                break
        
        node.value = best_val
        node.lower_bound = alpha
        node.upper_bound = beta
        
        return best_val
    
    else:
        
        best_val = math.inf
        
        for idx, successor in enumerate(node.successors):
            
            subtree_result = run_alpha_beta(
                successor,
                alpha,
                beta,
                True,
                graph_ref,
                removed_edges
            )
            
            best_val = min(best_val, subtree_result)
            beta = min(beta, best_val)
            
            # Prune remaining successors if condition satisfied
            if alpha >= beta:
                for remaining in node.successors[idx + 1:]:
                    removed_edges.append((node.name, remaining.name))
                break
        
        node.value = best_val
        node.lower_bound = alpha
        node.upper_bound = beta
        
        return best_val


def render_tree(node, dot_graph, pruned_edges):
    """
    Recursively build Graphviz representation with detailed node annotations.
    Highlights pruned branches with dashed styling.
    """
    
    node_type_str = "MAX" if node.is_maximizing else "MIN"
    
    value_display = str(node.value) if node.value is not None else "?"
    
    alpha_display = (
        "-∞"
        if node.lower_bound == -math.inf
        else str(node.lower_bound)
    )
    
    beta_display = (
        "∞"
        if node.upper_bound == math.inf
        else str(node.upper_bound)
    )
    
    label_text = (
        f"{node.name}\n"
        f"{node_type_str}\n"
        f"Value: {value_display}\n"
        f"α={alpha_display} | β={beta_display}"
    )
    
    # Render nodes with appropriate shapes
    if not node.successors:
        dot_graph.node(
            node.name,
            label=f"{node.name}\nTaste: {node.value}",
            shape="box"
        )
    else:
        shape_type = "triangle" if node.is_maximizing else "invtriangle"
        dot_graph.node(
            node.name,
            label=label_text,
            shape=shape_type
        )
    
    # Process children recursively
    for successor in node.successors:
        render_tree(successor, dot_graph, pruned_edges)
        
        edge_style = {}
        if (node.name, successor.name) in pruned_edges:
            edge_style = {
                "style": "dashed",
                "color": "gray",
                "label": "CUT"
            }
        
        dot_graph.edge(node.name, successor.name, **edge_style)


def construct_cooking_tree():
    """
    Builds a cooking decision tree with the EXACT SAME values as the original weather example.
    - MAX nodes: Chef choosing cooking method
    - MIN nodes: Ingredient quality (adversarial)
    - Leaves: Taste scores (1-10)
    """
    
    # Root - Chef's decision (MAX)
    root = DecisionNode("Cook", is_maximizing=True)
    
    # Level 1 - Ingredient quality (MIN)
    fresh = DecisionNode("Fresh", is_maximizing=False)
    frozen = DecisionNode("Frozen", is_maximizing=False)
    root.attach(fresh)
    root.attach(frozen)
    
    # Level 2 - Cooking methods (MAX)
    # Under "Fresh"
    grill = DecisionNode("Grill", is_maximizing=True)
    bake = DecisionNode("Bake", is_maximizing=True)
    fresh.attach(grill)
    fresh.attach(bake)
    
    # Under "Frozen"
    fry = DecisionNode("Fry", is_maximizing=True)
    steam = DecisionNode("Steam", is_maximizing=True)
    frozen.attach(fry)
    frozen.attach(steam)
    
    # Leaf nodes - Taste scores (EXACT same values as original weather example)
    grill.attach(DecisionNode("G1", value=3))
    grill.attach(DecisionNode("G2", value=5))
    
    bake.attach(DecisionNode("B1", value=6))
    bake.attach(DecisionNode("B2", value=9))
    
    fry.attach(DecisionNode("F1", value=1))
    fry.attach(DecisionNode("F2", value=2))
    
    steam.attach(DecisionNode("S1", value=0))
    steam.attach(DecisionNode("S2", value=-2))
    
    return root


def main():
    
    # Build the cooking tree
    root_node = construct_cooking_tree()
    
    # Initialize Graphviz for visualization
    cooking_viz = Digraph(comment="Alpha Beta Pruning - Cooking")
    cooking_viz.attr(rankdir="TB")
    
    pruned_connections = []
    
    print("=" * 50)
    print("ALPHA-BETA PRUNING - COOKING DECISION")
    print("=" * 50)
    
    # Execute minimax with pruning
    optimal_value = run_alpha_beta(
        root_node,
        -math.inf,
        math.inf,
        True,
        cooking_viz,
        pruned_connections
    )
    
    print(f"Optimal taste score: {optimal_value}")
    print(f"Pruned branches: {pruned_connections}")
    print(f"Total branches pruned: {len(pruned_connections)}")
    
    # Generate visualization
    render_tree(
        root_node,
        cooking_viz,
        pruned_connections
    )
    
    output_filename = "alpha_beta_cooking"
    
    # Render output
    cooking_viz.render(
        output_filename,
        format="png",
        cleanup=True
    )
    
    print(f"Visualization saved as {output_filename}.png")
    print("=" * 50)


if __name__ == "__main__":
    main()