from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from traffic_analysis import detect_events, extract_frames, generate_summary
import cv2

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/analyze-video")
async def analyze_video(video_path: str = r"E:\TrafficAssistantProject\videos\sample_video.mp4"):
    print(f"Attempting to open: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"summary": "Error: Couldn’t open the video!", "counts": {"person": 0, "car": 0, "truck": 0, "traffic light": 0}}
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video FPS: {fps}")
    cap.release()

    frames = extract_frames(video_path)
    print(f"Number of frames extracted: {len(frames)}")

    events_data = detect_events(frames, fps)
    print(f"Events detected: {events_data['events']}")
    print(f"Object counts: {events_data['counts']}")

    summary = generate_summary(events_data)
    print(f"Summary generated: {summary}")

    return {
        "summary": summary,
        "counts": events_data["counts"]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)