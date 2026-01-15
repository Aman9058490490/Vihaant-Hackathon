# Vehicle Detection, Tracking, and Counting System

A computer vision pipeline for automated vehicle detection, tracking, and route classification from traffic surveillance videos using background subtraction and centroid-based tracking.

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Setup and Installation](#setup-and-installation)
- [Usage](#usage)
- [Processing Pipeline](#processing-pipeline)
- [Input Requirements](#input-requirements)
- [Output](#output)
- [Pipeline Components](#pipeline-components)
- [Performance Metrics](#performance-metrics)

## Overview

This system processes traffic surveillance videos to automatically count vehicles and classify their movement routes. It combines motion-based segmentation, multi-object tracking, and spatial route analysis to provide accurate vehicle counts validated against ground truth data.

## Features

- Real-time vehicle detection using adaptive background subtraction
- Robust multi-object tracking with trajectory analysis
- Route classification (North, South, East, West directions)
- Automatic vehicle image patch extraction
- Validation against ground truth with accuracy metrics
- Batch processing for multiple videos

## Setup and Installation

### Prerequisites
- Python 3.7 or higher
- OpenCV
- NumPy
- Pandas
- SciPy

### Installation Steps

1. Ensure Python 3.7+ is installed on your system

2. Install all required dependencies using the requirements.txt file:

   pip install -r requirements.txt

3. The requirements.txt includes:
   - opencv-python
   - numpy
   - pandas
   - scipy
   - openpyxl

## Usage

### Running the Pipeline

Execute the main script:

python3 main.py

The script automatically processes validation videos (videos 1 through 13) from the dataset and generates comprehensive results with accuracy metrics.

## Processing Pipeline

### 1. Motion Segmentation

**What it does:**
Uses MOG2 (Mixture of Gaussians) background subtractor to separate moving vehicles from static background elements.

**Why this approach:**
Background subtraction is computationally efficient and highly effective for stationary camera setups, making it ideal for traffic surveillance scenarios where the camera position is fixed.

**How it works:**
- Maintains a statistical model of the background using 300-frame history
- Applies variance threshold of 50 to detect foreground objects
- Uses morphological opening operation to remove noise and small artifacts
- Produces clean binary mask of moving objects

### 2. Blob Extraction

**What it does:**
Identifies and filters vehicle candidates from the foreground mask based on size and shape characteristics.

**Why this approach:**
Not all detected motion represents vehicles; filtering ensures only valid vehicle-sized objects with appropriate dimensions are tracked, reducing false positives.

**How it works:**
- Extracts contours from binary foreground mask
- Filters by area (500-15000 pixels) to match typical vehicle sizes at camera distance
- Validates aspect ratio (0.5-3.0) to eliminate non-vehicle shapes like pedestrians or shadows
- Computes centroid coordinates and bounding boxes for tracking

### 3. Centroid Tracking

**What it does:**
Associates detected vehicles across consecutive frames to maintain consistent identities throughout their journey.

**Why this approach:**
Essential for counting unique vehicles and building accurate movement trajectories without double-counting or losing track during brief occlusions.

**How it works:**
- Calculates Euclidean distance matrix between previous and current centroids
- Employs optimal assignment algorithm to match objects across frames
- Handles temporary object disappearance (up to 15 frames) for occlusions
- Maintains complete trajectory history for each tracked object
- Registers new objects and deregisters objects that have exited

### 4. Route Classification

**What it does:**
Determines the exit direction (North, South, East, or West) for each tracked vehicle based on its final position.

**Why this approach:**
Provides directional traffic flow analysis, enables route-specific counting, and prevents miscounting vehicles that may re-enter the frame.

**How it works:**
- Defines spatial exit zones at frame boundaries (25% margins on each side)
- Analyzes final trajectory positions (requires minimum 5 points for reliability)
- Counts vehicle only when it enters a defined exit zone
- Prevents duplicate counting using tracking ID registry
- Updates route-specific counters for traffic flow analysis

### 5. Vehicle Patch Extraction

**What it does:**
Saves cropped images of detected vehicles as individual JPEG files.

**Why this approach:**
Enables visual verification of detection quality, supports manual validation, and provides data for potential future classification or analysis tasks.

**How it works:**
- Extracts bounding box regions after 3+ frames of stable tracking
- Validates minimum patch size (30x30 pixels) for quality assurance
- Saves unique patches per vehicle ID to avoid duplicates
- Organizes patches by source video for easy reference

## Input Requirements

### Expected Directory Structure
```
dataset_path/
├── Dataset/
│   ├── vehant_hackathon_video_10.mp4
│   ├── vehant_hackathon_video_11.mp4
│   ├── vehant_hackathon_video_12.mp4
│   └── vehant_hackathon_video_13.mp4
└── ground_truth_vehicle_counts.xlsx
```

### Ground Truth File Format

Excel spreadsheet with the following columns:
- video_name: Video filename (e.g., vehant_hackathon_video_10.mp4)
- ground_truth_vehicles: Actual vehicle count (integer)

### Video Requirements
- Format: MP4
- Camera: Stationary/fixed position
- Content: Traffic surveillance footage
- Quality: Clear visibility of vehicles

## Output

### 1. Vehicle Patches (Images)

**Location:** 
/kaggle/working/vehicle_patches/<video_name>/

**Format:** 
Individual JPEG images named vehicle_{ID}.jpg where ID is the unique tracking identifier

**Content:** 
Cropped vehicle images extracted from video frames, one per tracked vehicle object

**Purpose:** 
Visual validation, quality assessment, and potential future analysis

### 2. Validation Results (CSV)

**Location:** 
/kaggle/working/vehicle_patches/validation_results.csv

**Columns:**
- video_name: Name of the processed video file
- predicted_count: System-predicted vehicle count
- ground_truth: Actual vehicle count from ground truth file
- absolute_error: Absolute difference |Predicted - Ground Truth|
- accuracy: Percentage accuracy calculated as 100 × (1 - error/ground_truth)

**Purpose:** 
Quantitative performance evaluation and comparison against ground truth

### 3. Console Output (Real-time)

Displays during execution:
- Current video being processed
- Predicted count vs ground truth comparison for each video
- Per-video accuracy metrics
- Overall mean absolute error across all videos
- Overall mean accuracy percentage

## Pipeline Components

### CentroidTracker Class

Manages object identity and trajectory tracking across frames using distance-based matching.

**Key Parameters:**
- max_disappeared: 15 frames (configurable threshold before deregistering lost objects)

**Methods:**
- register(): Creates new tracked object
- deregister(): Removes lost objects
- update(): Matches centroids across frames

### MotionSegmenter Class

Extracts moving objects using adaptive background subtraction technique.

**Key Parameters:**
- history: 300 frames (background model learning period)
- varThreshold: 50 (sensitivity to foreground detection)
- detectShadows: False (disabled for performance)

**Methods:**
- get_foreground(): Returns cleaned binary mask of moving objects

### VehicleBlobExtractor Class

Filters and validates vehicle candidates based on size and shape.

**Key Parameters:**
- min_area: 500 pixels (minimum vehicle size)
- max_area: 15000 pixels (maximum vehicle size)
- aspect_ratio range: 0.5 to 3.0

**Methods:**
- extract(): Returns centroids and bounding boxes of valid vehicles

### RouteClassifier Class

Assigns directional labels and maintains route-specific counts.

**Key Parameters:**
- exit_zones: Dictionary defining North/South/East/West boundaries

**Methods:**
- classify(): Determines route based on trajectory endpoint
- update_counts(): Updates counters for vehicles entering exit zones

## Performance Metrics

The system evaluates performance using multiple metrics:

### 1. Absolute Error
Direct difference between predicted and ground truth counts for each video.
Formula: |Predicted Count - Ground Truth Count|

### 2. Accuracy Percentage
Normalized accuracy score per video.
Formula: max(0, 100 × (1 - error/ground_truth))

### 3. Mean Absolute Error (MAE)
Average absolute error across all processed videos.
Indicates overall counting precision.

### 4. Mean Accuracy
Average accuracy percentage across all videos.
Provides overall system performance measure.

## Configuration and Tuning

### Adjustable Parameters for Optimization

**Tracking Sensitivity:**
Modify max_disappeared parameter (default: 15)
- Increase for handling longer occlusions
- Decrease for faster object deregistration

**Background Model:**
Adjust MOG2 parameters
- history: Longer for stable backgrounds (default: 300)
- varThreshold: Lower for more sensitive detection (default: 50)

**Vehicle Size Filters:**
Tune blob extraction parameters
- min_area: Adjust based on camera distance (default: 500)
- max_area: Adjust for maximum vehicle size (default: 15000)

**Shape Validation:**
Modify aspect ratio constraints
- Current range: 0.5 to 3.0
- Tighten for specific vehicle types
- Expand for diverse vehicle categories

**Trajectory Validation:**
Adjust minimum trajectory length
- Current: 5 points for route classification
- Increase for more reliable classification
- Decrease for faster counting

## Technical Notes

### System Assumptions
- Camera is stationary throughout video capture
- Vehicles are primary moving objects in scene
- Exit zones are located at frame boundaries
- Lighting conditions are relatively stable

### Limitations
- Performance may degrade with significant lighting changes
- Heavy occlusions can cause tracking loss
- Very slow-moving vehicles might blend into background
- Exit zone positioning assumes vehicles leave through edges

### Optimization Tips
- Adjust area thresholds based on camera height and angle
- Fine-tune variance threshold for different weather conditions
- Modify max_disappeared for traffic density scenarios
- Calibrate exit zones for specific intersection layouts

## System Requirements

### Hardware
- Processor: Multi-core CPU recommended
- RAM: Minimum 4GB, 8GB recommended
- Storage: Sufficient space for video files and output patches

### Software
- Operating System: Windows, Linux, or macOS
- Python: Version 3.7 or higher
- Video Codecs: H.264 support for MP4 files

## Troubleshooting

### Common Issues

**Issue: Low accuracy on specific videos**
Solution: Adjust background subtraction variance threshold or area filters

**Issue: Missing vehicle patches**
Solution: Check minimum trajectory length and patch size requirements

**Issue: Video not opening**
Solution: Verify video codec support and file path correctness

**Issue: High false positive rate**
Solution: Increase minimum area threshold or tighten aspect ratio constraints

## Future Enhancements

Potential improvements for the system:
- Deep learning-based vehicle detection
- Vehicle type classification (car, truck, motorcycle)
- Speed estimation from trajectory analysis
- Multi-camera support and tracking
- Real-time processing optimization
- Weather and lighting adaptation

## Credits

Developed for traffic surveillance and vehicle counting applications using computer vision techniques.
