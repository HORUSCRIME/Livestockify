from abc import ABC, abstractmethod
from typing import List, Tuple
import numpy as np

class Detection:
    def __init__(self, bbox, score, class_id, class_name, track_id=None):
        self.bbox = bbox
        self.score = score
        self.class_id = class_id
        self.class_name = class_name
        self.track_id = track_id

class BaseTracker(ABC):
    @abstractmethod
    def update(self, detect_info) -> List[Detection]:
        pass

class DeepSortTracker(BaseTracker):
    def __init__(self):
        from .deep_sort.deep_sort import Deep
        self.deep = Deep(max_distance=0.7, nms_max_overlap=1, n_init=3, 
                        max_age=15, max_iou_distance=0.7)
        self.tracker = self.deep.sort_tracker()

    def update(self, detect_info) -> List[Detection]:
        frame, boxes, scores, class_ids, class_names = detect_info
        
        if len(boxes) == 0:
            return []
        
        # Convert boxes for DeepSORT (xmin, ymin, width, height)
        deepsort_boxes = np.array(boxes, dtype=np.float32)
        deepsort_boxes[:, 2] = deepsort_boxes[:, 2] - deepsort_boxes[:, 0]
        deepsort_boxes[:, 3] = deepsort_boxes[:, 3] - deepsort_boxes[:, 1]
        
        features = self.deep.encoder(frame, deepsort_boxes)
        detect = self.deep.Detection(deepsort_boxes, scores, class_ids, features)
        self.tracker.predict()
        (class_ids, object_ids, boxes, _, _) = self.tracker.update(detect)
        
        detections = []
        for bbox, score, class_id, class_name, object_id in zip(
            boxes, scores, class_ids, class_names, object_ids
        ):
            detections.append(Detection(
                bbox=bbox, score=score, class_id=class_id, 
                class_name=class_name, track_id=object_id
            ))
        
        return detections