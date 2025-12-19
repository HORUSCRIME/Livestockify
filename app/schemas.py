from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class CountOverTime(BaseModel):
    time_sec: float
    count: int

class TrackSample(BaseModel):
    track_id: int
    bbox: List[float]  # [x1, y1, x2, y2]
    timestamp: float
    confidence: float

class WeightEstimate(BaseModel):
    unit: str
    per_bird: Dict[int, float]  # track_id -> weight_index
    aggregate: Dict[str, float]  # mean, std, etc.

class AnalysisResponse(BaseModel):
    counts_over_time: List[CountOverTime]
    tracks_sample: List[TrackSample]
    weight_estimates: WeightEstimate
    artifacts: Dict[str, str]

class HealthResponse(BaseModel):
    status: str