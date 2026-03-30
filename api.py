import os
import io
import base64
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List

# Import from existing codebase
from image_retrieval import ImageRetrieval
from config import CHROMA_DB_PATH, MODEL_NAME, COLLECTION_NAME

# Initialize FastAPI app
app = FastAPI(
    title="Image Retrieval API",
    description="REST API for CLIP-based Text-to-Image Retrieval",
    version="1.0.0"
)

# Add CORS middleware to allow requests from the web UI (if hosted separately)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global reference for retrieval engine to avoid re-initializing on each request
retrieval_engine = None

@app.on_event("startup")
async def startup_event():
    """Load the CLIP model and connect to ChromaDB on startup"""
    global retrieval_engine
    if not os.path.exists(CHROMA_DB_PATH):
        print(f"Warning: ChromaDB path '{CHROMA_DB_PATH}' not found. Make sure you embedded images first.")
    
    print("Loading CLIP model and connecting to ChromaDB...")
    try:
        retrieval_engine = ImageRetrieval(
            model_name=MODEL_NAME,
            db_path=CHROMA_DB_PATH,
            collection_name=COLLECTION_NAME
        )
    except Exception as e:
        print(f"Error initializing ImageRetrieval: {e}")

# Define Pydantic models for request/response validation
class SearchRequest(BaseModel):
    query: str
    top_k: int = 6

class SearchResultItem(BaseModel):
    image: str
    score: float

class SearchResponse(BaseModel):
    results: List[SearchResultItem]

@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Search for images using a natural language query.
    Returns a list of base64-encoded images and their similarity scores.
    """
    if retrieval_engine is None:
        raise HTTPException(status_code=500, detail="Retrieval engine is not initialized.")
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    
    try:
        # Retrieve images and scores
        images, scores = retrieval_engine.retrieve(
            text=request.query,
            top_k=request.top_k,
            return_scores=True
        )
        
        results = []
        for img, score in zip(images, scores):
            # Convert PIL Image to base64 string
            buffered = io.BytesIO()
            img.save(buffered, format="PNG") 
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            
            results.append(SearchResultItem(
                image=img_str,
                score=float(score)
            ))
            
        return SearchResponse(results=results)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.get("/stats")
async def get_stats():
    """
    Get database statistics including the number of indexed images.
    """
    if retrieval_engine is None:
        raise HTTPException(status_code=500, detail="Retrieval engine is not initialized.")
    
    try:
        stats = retrieval_engine.get_stats()
        return {
            "total_images": stats.get("total_images", 0),
            "status": "ready"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")

@app.get("/")
async def serve_ui():
    """
    Serve the Web UI (index.html).
    """
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(html_path):
        return FileResponse(html_path)
    return {"message": "index.html not found! Please create it."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
