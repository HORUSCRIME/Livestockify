import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict

class WeightEstimator:
    """
    Weight proxy based on bounding box area normalized by frame area.
    Uses exponential moving average for smoothing.
    """
    
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha  # EMA smoothing factor
        self.track_areas = defaultdict(list)  # track_id -> list of areas
        self.smoothed_areas = {}  # track_id -> smoothed area
        
    def update(self, track_id: int, bbox: Tuple[float, float, float, float], 
               frame_width: int, frame_height: int):
        """Update weight estimate for a tracked bird."""
        x1, y1, x2, y2 = bbox
        bbox_area = (x2 - x1) * (y2 - y1)
        frame_area = frame_width * frame_height
        
        # Normalize by frame area
        normalized_area = bbox_area / frame_area
        
        # Apply exponential moving average
        if track_id in self.smoothed_areas:
            self.smoothed_areas[track_id] = (
                self.alpha * normalized_area + 
                (1 - self.alpha) * self.smoothed_areas[track_id]
            )
        else:
            self.smoothed_areas[track_id] = normalized_area
            
        self.track_areas[track_id].append(normalized_area)
    
    def get_weight_estimates(self) -> Dict:
        """Get current weight estimates for all tracked birds."""
        if not self.smoothed_areas:
            return {
                "unit": "relative_index",
                "per_bird": {},
                "aggregate": {"mean": 0.0, "std": 0.0, "count": 0}
            }
        
        per_bird = dict(self.smoothed_areas)
        values = list(per_bird.values())
        
        return {
            "unit": "relative_index",
            "per_bird": per_bird,
            "aggregate": {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "count": len(values)
            }
        }
    
    def reset(self):
        """Reset all tracking data."""
        self.track_areas.clear()
        self.smoothed_areas.clear()