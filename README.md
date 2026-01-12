# Trajectory-Based Video Event Prediction

This project implements a real-time video processing system that tracks an object
across frames, models its trajectory, and predicts future outcomes based on early
motion patterns.

## What the Project Does

- Reads a video stream frame by frame
- Detects a colored object using HSV-based segmentation
- Tracks the object’s center coordinates over time
- Stores spatial positions as a temporal sequence
- Fits a second-order polynomial to the observed trajectory
- Predicts whether the trajectory crosses a predefined boundary
- Stops inference after a fixed number of frames
- Allows the system to resume tracking using keyboard input

## Method Overview

1. Video frames are captured and cropped to a region of interest
2. Color-based masking is applied to isolate the object
3. Contours are extracted to locate the object center
4. Object positions are accumulated across frames
5. Polynomial regression models the motion trajectory
6. Future trajectory points are extrapolated
7. A prediction is made based on boundary intersection

## Controls

- Press `s` to reset and resume tracking
- Press `q` to exit the program

## Dependencies

- OpenCV
- CVZone
- NumPy

## Run

```bash
python trajectory_prediction.py
