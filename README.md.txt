# Traffic Assistant Project

## Project Overview
A visual understanding chat assistant that processes traffic scene videos, detects events (pedestrian crossings, vehicle movements, traffic lights), summarizes violations, and supports multi-turn conversations.

## Setup and Installation
1. Create an Anaconda environment: `conda create -n traffic_assistant python=3.9`
2. Activate it: `conda activate traffic_assistant`
3. Install dependencies: `pip install fastapi uvicorn opencv-python ultralytics numpy`
4. Place a video (e.g., sample_video.mp4) in `videos/` folder.

## Usage Instructions
- Run `python main.py` in `code/`.
- Open `code/index.html` in a browser.
- Commands: "Check traffic events", "How many persons you detect", "How many cars you detect", "Tell me more about an event", "Help".

## Demo
See `demo.mp4` for a demonstration.