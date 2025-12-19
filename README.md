# Poultry CCTV Analytics System

## Problem Overview

This system analyzes fixed-camera poultry CCTV footage to:
- Detect and count birds over time
- Track individual birds with stable IDs
- Estimate relative weight using bounding box area as a proxy
- Generate annotated output videos
- Provide results via a REST API

## Dataset Used

**Sample Video**: `data/sample_video.mp4` - Fixed CCTV footage of broiler chickens
- **Why acceptable**: Represents real-world poultry monitoring scenario with multiple birds in frame
- **Limitations**: Single camera angle, specific lighting conditions, limited duration

## Detection & Tracking Approach

### Detection
- **Model**: YOLOv8 with pretrained backbone (fallback to demo detections)
- **Processing**: 5 FPS sampling (configurable) to balance accuracy vs. performance
- **Confidence Threshold**: 0.05 (configurable via API)
- **Crop Region**: Pre-defined region of interest to focus on bird area

### Tracking
- **Algorithm**: DeepSORT with appearance features
- **Parameters**:
  - Max distance: 0.7
  - Max age: 15 frames
  - N_init: 3 confirmations
  - IoU threshold: 0.7
- **Features**: Handles occlusion and re-identification

## Weight Proxy Definition

**Method**: Normalized bounding box area with temporal smoothing

```python
weight_index = smoothed_bbox_area / frame_area
```

**Process**:
1. Calculate bounding box area in pixels²
2. Normalize by total frame area
3. Apply exponential moving average (α=0.3) for smoothing
4. Track per-bird and aggregate statistics

**Important**: This is a relative index, not actual weight. Conversion to grams requires:
- Camera calibration for distance/scale
- Labeled sample weights for regression model
- Depth information for 3D volume estimation

## Assumptions & Limitations

### Assumptions
- Fixed camera position and angle
- Consistent lighting conditions
- Birds are primary objects in frame
- Bounding box area correlates with bird size/weight

### Limitations
- **Weight estimation**: Relative index only, not actual grams
- **Occlusion**: Partial handling, may lose tracks in heavy occlusion
- **Scale**: No depth/distance compensation
- **Environment**: Optimized for specific CCTV setup
- **Performance**: Demo uses simplified detection for reliability

## How to Run

### Prerequisites
```bash
pip install -r requirements.txt
```

### Start API Server
```bash
cd app
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### API Endpoints

#### Health Check
```bash
curl http://localhost:8000/health
```

#### Analyze Video
```bash
curl -X POST "http://localhost:8000/analyze_video" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "video=@data/sample_video.mp4" \
  -F "fps_sample=5" \
  -F "conf_thresh=0.5"
```

## API Usage Example

### Request
```bash
curl -X POST http://localhost:8000/analyze_video \
  -F "video=@data/sample_video.mp4" \
  -F "fps_sample=5"
```

### Response Structure
```json
{
  "counts_over_time": [
    {"time_sec": 0.0, "count": 12},
    {"time_sec": 0.2, "count": 13}
  ],
  "tracks_sample": [
    {
      "track_id": 1,
      "bbox": [100, 150, 200, 250],
      "timestamp": 0.0,
      "confidence": 0.85
    }
  ],
  "weight_estimates": {
    "unit": "relative_index",
    "per_bird": {"1": 0.023, "2": 0.019},
    "aggregate": {"mean": 0.021, "std": 0.002, "count": 2}
  },
  "artifacts": {
    "annotated_video": "outputs/annotated_video.mp4"
  }
}
```

## Project Structure

```
project_root/
├── app/
│   ├── main.py              # FastAPI application
│   ├── inference.py         # Detection + tracking pipeline
│   ├── tracking.py          # DeepSORT tracker wrapper
│   ├── weight.py            # Weight proxy logic
│   ├── schemas.py           # API response models
│   └── deep_sort/           # DeepSORT implementation
├── models/
│   └── yolov8_chicken.pt    # Model placeholder
├── data/
│   └── sample_video.mp4     # Sample CCTV footage
├── outputs/
│   ├── annotated_video.mp4  # Generated output
│   └── sample_response.json # Sample API response
├── requirements.txt
└── README.md
```

## Output Files

- **Annotated Video**: `outputs/annotated_video.mp4` - Video with bounding boxes, track IDs, and count overlay
- **Sample Response**: `outputs/sample_response.json` - Complete API response for reference

## Technical Notes

- **Processing Speed**: 5 FPS default balances accuracy and performance
- **Memory Usage**: Optimized for standard hardware
- **Scalability**: Stateless API design supports multiple concurrent requests
- **Error Handling**: Graceful fallbacks for model loading issues

## Future Improvements

1. **Weight Estimation**: Integrate depth cameras or stereo vision
2. **Model Training**: Fine-tune on specific poultry dataset
3. **Real-time Processing**: Optimize for live video streams
4. **Multi-camera**: Support multiple camera angles
5. **Behavior Analysis**: Add activity and health monitoring