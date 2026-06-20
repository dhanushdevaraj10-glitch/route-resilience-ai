import base64
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from segmentation import RoadExtractorPipeline
from graph_engine import GraphAnalyzer

app = FastAPI(title="Route Resilience API", version="1.0.0")

# Enable CORS for frontend Dashboards
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi.staticfiles import StaticFiles

# Mount frontend directory to serve the dashboard at the root URL
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

# Initialize engines
print("Initializing Inference Engine...")
# using use_mock=True for MVP unless a model weights file is provided
segmentation_pipeline = RoadExtractorPipeline(use_mock=True) 
graph_analyzer = GraphAnalyzer()

# Global state to store the latest processed results
# In a real distributed system, this would be Redis/Postgres
latest_results = {
    "status": "No data ingested yet",
    "mask_base64": None,
    "graph": None,
    "top_critical_nodes": None
}

@app.post("/ingest")
async def ingest_image(file: UploadFile = File(...)):
    """
    Ingest a new satellite/drone image or traffic feed frame.
    Processes it immediately to update resilience metrics.
    """
    global latest_results
    try:
        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return JSONResponse(status_code=400, content={"error": "Invalid image format"})

        # 1. Segment Roads
        print("Extracting roads...")
        mask = segmentation_pipeline.extract_roads(img)
        
        # 2. Extract Graph
        print("Building graph and computing criticality...")
        G, skeleton_mask = graph_analyzer.extract_graph_from_mask(mask)
        
        # 3. Calculate Criticality (Betweenness Centrality)
        top_nodes = graph_analyzer.calculate_criticality(G)
        
        # 4. Serialize to JSON-friendly format
        graph_data = graph_analyzer.serialize_graph(G, top_nodes)
        
        # Convert mask to base64 for visualization
        _, buffer = cv2.imencode('.png', mask)
        mask_b64 = base64.b64encode(buffer).decode('utf-8')
        
        # Update state
        latest_results = {
            "status": "success",
            "mask_base64": f"data:image/png;base64,{mask_b64}",
            "graph": graph_data,
            "top_critical_nodes": [
                {
                    "id": f"{n[0][0]}_{n[0][1]}", 
                    "score": n[1],
                    "y": int(n[0][0]),
                    "x": int(n[0][1])
                } for n in top_nodes
            ]
        }
        
        return JSONResponse(status_code=200, content={"message": "Image processed successfully", "nodes_analyzed": len(G.nodes)})
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/resilience")
async def get_resilience():
    """
    Returns the latest resilience data including the road mask, graph, and criticality scores.
    """
    global latest_results
    return latest_results

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
