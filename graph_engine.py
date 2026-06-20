import numpy as np
import networkx as nx
from skimage.morphology import skeletonize
import cv2

class GraphAnalyzer:
    def __init__(self):
        pass

    def extract_graph_from_mask(self, mask: np.ndarray):
        """
        Converts a binary mask of roads into a graph structure.
        Nodes are intersections/endpoints. Edges are road segments.
        """
        # Ensure mask is binary 0/1
        binary_mask = (mask > 127).astype(np.uint8)
        
        # Skeletonize the binary mask
        skeleton = skeletonize(binary_mask).astype(np.uint8)
        
        # Find junctions and endpoints
        # A simple approximation for a skeleton graph:
        # We can use a sliding window to find pixels with >2 neighbors (junctions) or 1 neighbor (endpoints)
        
        # Create a NetworkX graph
        G = nx.Graph()
        
        # To make it simple for the MVP, we will treat every pixel in the skeleton as a node,
        # then we will simplify it by contracting edges.
        
        h, w = skeleton.shape
        pixel_indices = np.argwhere(skeleton == 1)
        
        # Add all pixels as nodes
        for y, x in pixel_indices:
            G.add_node((y, x), pos=(x, y))
            
        # Add edges for adjacent pixels
        for y, x in pixel_indices:
            # Check 8-neighborhood
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx_ = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx_ < w:
                        if skeleton[ny, nx_] == 1:
                            G.add_edge((y, x), (ny, nx_), weight=1)
                            
        # Simplify graph by finding nodes with degree > 2 (junctions) or degree == 1 (endpoints)
        # For simplicity in MVP, we just return the pixel graph and compute stats on it.
        # Computing centrality on a huge pixel graph might be slow, so let's decimate nodes if graph is too large.
        if len(G.nodes) > 1000:
            # Very basic downsampling for real-time performance on unoptimized skeletons
            # (In production, use sknw or similar robust skeleton->graph library)
            pass 
            
        return G, skeleton

    def calculate_criticality(self, G: nx.Graph):
        """
        Calculate betweenness centrality to identify critical bottlenecks.
        Returns a dictionary of node: score.
        """
        # If the graph is disconnected, calculate centrality on the largest connected component
        if len(G) == 0:
            return {}
            
        components = list(nx.connected_components(G))
        largest_cc = max(components, key=len)
        subgraph = G.subgraph(largest_cc)
        
        # Calculate betweenness centrality (sampled if graph is large for performance)
        k = min(len(subgraph), 100) # sample 100 nodes for fast computation
        centrality = nx.betweenness_centrality(subgraph, k=k, weight='weight')
        
        # Sort nodes by criticality
        sorted_criticality = sorted(centrality.items(), key=lambda item: item[1], reverse=True)
        
        # Return top 20 most critical junctions
        return sorted_criticality[:20]

    def serialize_graph(self, G: nx.Graph, top_nodes: list):
        """
        Convert the graph to a JSON-serializable structure.
        """
        nodes_list = []
        critical_node_ids = set([n[0] for n in top_nodes])
        
        # Sample nodes to avoid massive JSON payloads (stride by 5)
        all_nodes = list(G.nodes(data=True))
        sampled_nodes = all_nodes[::5]
        
        # Ensure critical nodes are included
        included_nodes = set(n[0] for n in sampled_nodes)
        
        for n_id, data in G.nodes(data=True):
            if n_id in critical_node_ids or n_id in included_nodes:
                score = 0.0
                if n_id in critical_node_ids:
                    # Find score
                    for cn in top_nodes:
                        if cn[0] == n_id:
                            score = cn[1]
                            break
                            
                nodes_list.append({
                    "id": f"{n_id[0]}_{n_id[1]}",
                    "y": int(n_id[0]),
                    "x": int(n_id[1]),
                    "is_critical": n_id in critical_node_ids,
                    "score": float(score)
                })
                
        # Edges
        edges_list = []
        for u, v, data in list(G.edges(data=True))[::10]: # Sample edges
            if (u in critical_node_ids or u in included_nodes) and \
               (v in critical_node_ids or v in included_nodes):
                edges_list.append({
                    "source": f"{u[0]}_{u[1]}",
                    "target": f"{v[0]}_{v[1]}",
                    "weight": data.get('weight', 1)
                })
                
        return {
            "nodes": nodes_list,
            "edges": edges_list
        }
