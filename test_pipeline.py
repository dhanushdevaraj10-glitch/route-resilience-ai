import numpy as np
import cv2
from segmentation import RoadExtractorPipeline
from graph_engine import GraphAnalyzer
import json

def test_pipeline():
    print("Initializing test pipeline...")
    # Create a synthetic image representing a simple road network
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    
    # Draw some "roads" (white lines)
    cv2.line(img, (20, 100), (180, 100), (255, 255, 255), 10) # Horizontal
    cv2.line(img, (100, 20), (100, 180), (255, 255, 255), 10) # Vertical (intersection at 100,100)
    
    print("Testing Mock Road Extraction...")
    extractor = RoadExtractorPipeline(use_mock=True)
    mask = extractor.extract_roads(img)
    
    assert mask is not None
    assert mask.shape == (200, 200)
    print(f"Mask extracted. Non-zero pixels: {np.count_nonzero(mask)}")
    
    print("Testing Graph Extraction...")
    analyzer = GraphAnalyzer()
    G, skeleton = analyzer.extract_graph_from_mask(mask)
    
    assert len(G.nodes) > 0
    print(f"Graph nodes: {len(G.nodes)}")
    print(f"Graph edges: {len(G.edges)}")
    
    print("Testing Criticality Calculation...")
    top_nodes = analyzer.calculate_criticality(G)
    
    assert len(top_nodes) > 0
    print(f"Top critical node: {top_nodes[0][0]} with score {top_nodes[0][1]}")
    
    print("Testing Serialization...")
    json_data = analyzer.serialize_graph(G, top_nodes)
    assert "nodes" in json_data
    assert "edges" in json_data
    print(f"Serialized JSON snippet: {json.dumps(json_data, indent=2)[:200]}...")
    
    print("Pipeline Test Passed Successfully!")

if __name__ == "__main__":
    test_pipeline()
