from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
import os
import tempfile
import json
from typing import Optional
from .schemas import AnalysisResponse, HealthResponse
from .inference import VideoAnalyzer

app = FastAPI(title="Poultry CCTV Analytics API", version="1.0.0")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="ok")

@app.post("/analyze_video", response_model=AnalysisResponse)
async def analyze_video(
    video: UploadFile = File(...),
    fps_sample: Optional[int] = Form(5),
    conf_thresh: Optional[float] = Form(0.5)
):
    """
    Analyze uploaded video for bird counting and weight estimation.
    
    Args:
        video: Video file to analyze
        fps_sample: Frames per second to process (default: 5)
        conf_thresh: Confidence threshold for detections (default: 0.5)
    
    Returns:
        Analysis results including counts, tracks, and weight estimates
    """
    
    # Validate file type
    if not video.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="Invalid video format")
    
    # Create temporary files
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_input:
        content = await video.read()
        temp_input.write(content)
        temp_input_path = temp_input.name
    
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "annotated_video.mp4")
    
    try:
        # Initialize analyzer
        analyzer = VideoAnalyzer(fps_sample=fps_sample)
        
        # Analyze video
        results = analyzer.analyze_video(temp_input_path, output_path)
        
        # Save sample response
        sample_response_path = os.path.join(output_dir, "sample_response.json")
        with open(sample_response_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        return AnalysisResponse(**results)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    
    finally:
        # Cleanup temporary file
        if os.path.exists(temp_input_path):
            os.unlink(temp_input_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)