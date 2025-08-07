import cv2
from ultralytics import YOLO
import numpy as np

# Initialize YOLO model
model = YOLO('yolov8n.pt')

# Extract frames
def extract_frames(video_path, sample_rate=1):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Couldn’t open the video!")
        return []
    frames = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % sample_rate == 0:
            frames.append(frame)
        frame_count += 1
    cap.release()
    return frames

# Detect events
def detect_events(frames, fps):
    model = YOLO("yolov8n.pt")  # Ensure this is defined or loaded elsewhere
    events = []
    detected_objects = set()  # Track unique objects by frame and box
    object_counts = {"person": 0, "car": 0, "truck": 0, "traffic light": 0}

    for i, frame in enumerate(frames):
        timestamp = i / fps
        results = model(frame)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                class_name = model.names[cls]
                conf = box.conf[0]
                if conf < 0.7:
                    continue
                if class_name in object_counts:
                    x, y, w, h = box.xywh[0]
                    box_id = (i, x, y, w, h)
                    if box_id not in detected_objects:
                        detected_objects.add(box_id)
                        object_counts[class_name] += 1
                # Event detection with deduplication
                event_key = (class_name, round(timestamp, 1))  # Round to 0.1s precision
                if class_name in ["car", "truck", "traffic light"] and event_key not in {(e["type"], round(e["timestamp"], 1)) for e in events}:
                    events.append({"timestamp": timestamp, "type": f"{class_name} movement" if class_name in ["car", "truck"] else "red light" if y + h / 2 > frame.shape[0] / 2 else "green light"})
                elif class_name == "person":
                    x, y, w, h = box.xywh[0]
                    center_x = x + w / 2
                    frame_center = frame.shape[1] / 2
                    distance = abs(center_x - frame_center)
                    if distance < frame.shape[1] // 10:
                        is_duplicate = any(abs(event["timestamp"] - timestamp) < 0.5 for event in events)
                        if not is_duplicate:
                            events.append({"timestamp": timestamp, "type": "pedestrian_crossing"})
    return {"events": events, "counts": object_counts}
# Generate summary
def generate_summary(events_data):
    events = events_data["events"]
    if not events:
        return "No significant events detected."
    summary = "Summary of events:\n"
    for event in events:
        timestamp = event["timestamp"]
        minutes = int(timestamp // 60)
        seconds = timestamp % 60
        summary += f"- At {minutes:02d}:{seconds:02.1f}, {event['type']}.\n"
    return summary