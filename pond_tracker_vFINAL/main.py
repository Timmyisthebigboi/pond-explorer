from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
import cv2
import numpy as np
import asyncio
import base64
import json
import os
import tempfile
import time
from pathlib import Path
from collections import defaultdict

app = FastAPI(title="Pond Species Tracker")

templates = Jinja2Templates(directory="templates")

# Global model variable
model = None
MODEL_PATH = "best.pt"

def load_model():
    global model
    try:
        from ultralytics import YOLO
        if os.path.exists(MODEL_PATH):
            model = YOLO(MODEL_PATH)
            print(f"Model loaded from {MODEL_PATH}")
        else:
            print(f"Model not found at {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")

load_model()

# Species colors for bounding boxes
SPECIES_COLORS = {
    "Dragonfly Nymph": (0, 200, 100),
    "water snail": (0, 120, 255),
    "Big Eyes": (255, 200, 0),
    "Feelers": (200, 0, 255),
    "Legs (6 pairs)": (0, 255, 255),
    "Long Tail": (255, 100, 0),
    "Middle Body": (100, 255, 0),
    "Mouth": (255, 0, 100),
    "Side Spikes": (150, 150, 255),
    "Tail Spikes": (255, 150, 150),
    "Wing Pads": (150, 255, 150),
}

def process_frame(frame):
    """Run YOLO detection on a frame and return annotated frame + stats."""
    if model is None:
        return frame, {}
    
    results = model(frame, verbose=False)
    counts = defaultdict(int)
    
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = model.names[cls_id]
                counts[label] += 1
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                color = SPECIES_COLORS.get(label, (255, 255, 255))
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text = f"{label} {conf:.0%}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
                cv2.putText(frame, text, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    return frame, dict(counts)


def frame_to_base64(frame):
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buffer).decode('utf-8')


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    """Process uploaded video and return stats."""
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    return {"path": tmp_path, "filename": file.filename}


@app.websocket("/ws/video")
async def video_websocket(websocket: WebSocket):
    """Stream processed video frames over WebSocket."""
    await websocket.accept()
    video_path = None
    
    try:
        # Receive video path from client
        data = await websocket.receive_text()
        msg = json.loads(data)
        video_path = msg.get("path")
        
        if not video_path or not os.path.exists(video_path):
            await websocket.send_text(json.dumps({"error": "Video not found"}))
            return
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        all_counts = defaultdict(int)
        frame_num = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_num += 1
            # Process every 2nd frame for speed
            if frame_num % 2 != 0:
                continue
            
            frame = cv2.resize(frame, (640, 480))
            annotated, counts = process_frame(frame)
            
            for k, v in counts.items():
                all_counts[k] = max(all_counts[k], v)
            
            img_b64 = frame_to_base64(annotated)
            progress = int((frame_num / total_frames) * 100) if total_frames > 0 else 0
            
            await websocket.send_text(json.dumps({
                "frame": img_b64,
                "counts": counts,
                "progress": progress,
                "frame_num": frame_num
            }))
            
            await asyncio.sleep(1 / fps)
        
        cap.release()
        await websocket.send_text(json.dumps({
            "done": True,
            "total_counts": dict(all_counts)
        }))
        
        # Cleanup temp file
        if os.path.exists(video_path):
            os.unlink(video_path)
    
    except WebSocketDisconnect:
        if video_path and os.path.exists(video_path):
            os.unlink(video_path)
    except Exception as e:
        await websocket.send_text(json.dumps({"error": str(e)}))


@app.websocket("/ws/webcam")
async def webcam_websocket(websocket: WebSocket):
    """Process webcam frames sent from browser."""
    await websocket.accept()
    
    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)
            
            if msg.get("type") == "frame":
                # Decode base64 frame from browser
                img_data = base64.b64decode(msg["data"])
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is not None:
                    annotated, counts = process_frame(frame)
                    img_b64 = frame_to_base64(annotated)
                    
                    await websocket.send_text(json.dumps({
                        "frame": img_b64,
                        "counts": counts
                    }))
    
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"Webcam WebSocket error: {e}")


@app.post("/detect-photo")
async def detect_photo(file: UploadFile = File(...)):
    """Run YOLO detection on a single uploaded image."""
    content = await file.read()
    nparr = np.frombuffer(content, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return {"counts": {}, "image": None}

    # Resize if too large
    h, w = frame.shape[:2]
    if w > 1280:
        scale = 1280 / w
        frame = cv2.resize(frame, (1280, int(h * scale)))

    annotated, counts = process_frame(frame)
    img_b64 = frame_to_base64(annotated)

    return {"counts": counts, "image": img_b64}


@app.get("/guide", response_class=HTMLResponse)
async def guide(request: Request):
    return templates.TemplateResponse(request, "guide.html")


@app.get("/model-status")
async def model_status():
    return {
        "loaded": model is not None,
        "path": MODEL_PATH,
        "classes": list(model.names.values()) if model else []
    }
