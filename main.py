import os
import cv2
import numpy as np
import pandas as pd
from scipy.spatial import distance
from collections import OrderedDict

class CentroidTracker:
    def __init__(self, max_disappeared=15):
        self.next_id = 0
        self.objects = OrderedDict()
        self.trajectories = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.counted = set()

    def register(self, centroid):
        self.objects[self.next_id] = centroid
        self.trajectories[self.next_id] = [centroid]
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.trajectories[object_id]
        del self.disappeared[object_id]

    def update(self, centroids):
        if len(centroids) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return self.objects

        if len(self.objects) == 0:
            for c in centroids:
                self.register(c)
            return self.objects

        obj_ids = list(self.objects.keys())
        obj_centroids = list(self.objects.values())

        D = distance.cdist(obj_centroids, centroids)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            obj_id = obj_ids[row]
            self.objects[obj_id] = centroids[col]
            self.trajectories[obj_id].append(centroids[col])
            self.disappeared[obj_id] = 0

            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(D.shape[0])) - used_rows
        unused_cols = set(range(D.shape[1])) - used_cols

        for row in unused_rows:
            obj_id = obj_ids[row]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self.deregister(obj_id)

        for col in unused_cols:
            self.register(centroids[col])

        return self.objects

class MotionSegmenter:
    def __init__(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=50, detectShadows=False
        )

    def get_foreground(self, frame):
        fg = self.bg_subtractor.apply(frame)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        return fg

class VehicleBlobExtractor:
    def __init__(self, min_area=500, max_area=15000):
        self.min_area = min_area
        self.max_area = max_area

    def extract(self, fg_mask):
        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        centroids = []
        boxes = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area < area < self.max_area:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = w / float(h)
                if 0.5 < aspect_ratio < 3.0:
                    cx, cy = x + w // 2, y + h // 2
                    centroids.append((cx, cy))
                    boxes.append((x, y, w, h))
        return centroids, boxes

class RouteClassifier:
    def __init__(self, exit_zones):
        self.exit_zones = exit_zones
        self.route_counts = {k: 0 for k in exit_zones}

    def classify(self, trajectory):
        if len(trajectory) < 5:
            return None

        end_x, end_y = trajectory[-1]

        for route, (x1, y1, x2, y2) in self.exit_zones.items():
            if x1 <= end_x <= x2 and y1 <= end_y <= y2:
                return route
        return None

    def update_counts(self, tracker):
        for obj_id, traj in tracker.trajectories.items():
            if obj_id not in tracker.counted and len(traj) > 5:
                route = self.classify(traj)
                if route:
                    self.route_counts[route] += 1
                    tracker.counted.add(obj_id)

def process_video(video_path, output_dir):
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return 0
    
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    
    segmenter = MotionSegmenter()
    extractor = VehicleBlobExtractor()
    tracker = CentroidTracker()

    exit_zones = {
        "north": (frame_width//4, 0, 3*frame_width//4, frame_height//4),
        "south": (frame_width//4, 3*frame_height//4, 3*frame_width//4, frame_height),
        "east":  (3*frame_width//4, frame_height//4, frame_width, 3*frame_height//4),
        "west":  (0, frame_height//4, frame_width//4, 3*frame_height//4)
    }

    route_classifier = RouteClassifier(exit_zones)
    saved_patches = {}
    os.makedirs(output_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        fg = segmenter.get_foreground(frame)
        centroids, boxes = extractor.extract(fg)
        objects = tracker.update(centroids)

        route_classifier.update_counts(tracker)
        
        for idx, (obj_id, centroid) in enumerate(objects.items()):
            if obj_id not in saved_patches and len(tracker.trajectories[obj_id]) > 3:
                if idx < len(boxes):
                    x, y, w, h = boxes[idx]
                    if x >= 0 and y >= 0 and x+w <= frame_width and y+h <= frame_height:
                        patch = frame[y:y+h, x:x+w].copy()
                        if patch.shape[0] > 30 and patch.shape[1] > 30:
                            patch_path = os.path.join(output_dir, f'vehicle_{obj_id}.jpg')
                            cv2.imwrite(patch_path, patch)
                            saved_patches[obj_id] = True

    cap.release()
    
    total_count = sum(route_classifier.route_counts.values())
    return total_count

def run_pipeline(dataset_path, output_path='/kaggle/working/vehicle_patches'):
    video_path = os.path.join(dataset_path, 'Dataset')
    gt_file = os.path.join(dataset_path, 'ground_truth_vehicle_counts.xlsx')
    
    df = pd.read_excel(gt_file)
    results = []
    
    for i in range(1, 14):
        video_base_name = f"vehant_hackathon_video_{i}"
        video_file = None
        
        for ext in ['.mp4', '.avi']:
            potential_path = os.path.join(video_path, video_base_name + ext)
            if os.path.exists(potential_path):
                video_file = video_base_name + ext
                video_full_path = potential_path
                break
        
        if video_file is None:
            print(f"Video file not found for index {i}")
            continue
        
        video_output_dir = os.path.join(output_path, video_base_name)
        
        print(f"Processing: {video_file}")
        
        predicted_count = process_video(video_full_path, video_output_dir)
        
        gt_row = df[df['video_name'] == video_file]
        ground_truth = int(gt_row['ground_truth_vehicles'].values[0]) if not gt_row.empty else 0
        
        error = abs(predicted_count - ground_truth)
        accuracy = max(0, 100 * (1 - error / ground_truth)) if ground_truth > 0 else 0
        
        results.append({
            'video_name': video_file,
            'predicted_count': predicted_count,
            'ground_truth': ground_truth,
            'absolute_error': error,
            'accuracy': accuracy
        })
        
        print(f"{video_file}: Predicted={predicted_count}, GT={ground_truth}, Error={error}, Accuracy={accuracy:.2f}%")
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(output_path, 'validation_results.csv'), index=False)
    
    mean_error = results_df['absolute_error'].mean()
    mean_accuracy = results_df['accuracy'].mean()
    
    print(f"\nMean Absolute Error: {mean_error:.2f}")
    print(f"Mean Accuracy: {mean_accuracy:.2f}%")
    
    return results_df

dataset_path = '/kaggle/input/vehant-vision-dataset'
results = run_pipeline(dataset_path)