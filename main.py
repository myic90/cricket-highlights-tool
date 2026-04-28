import os
import uuid
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Request, Form
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.templating import Jinja2Templates
from moviepy import VideoFileClip, concatenate_videoclips

app = FastAPI()
templates = Jinja2Templates(directory="templates")

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def process_video(input_path, output_path, roi):
    # =========================
    # SETTINGS
    # =========================
    ROI = roi

    PIXEL_DIFF_THRESHOLD = 25
    SMOOTH_SECONDS = 0.25

    MOTION_THRESHOLD = 2500
    MIN_SECONDS_BETWEEN_EVENTS = 2.5

    # Post-filter: remove likely duplicate/walk-back triggers
    MIN_EVENT_GAP = 5.0

    PRE_BUFFER = 1.8
    POST_BUFFER = 2.2
    MIN_CLIP_LENGTH = 3.5

    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    ret, first_frame = cap.read()
    if not ret:
        raise Exception("Could not read video")

    frame_h, frame_w = first_frame.shape[:2]

    rx1 = int(frame_w * ROI[0])
    ry1 = int(frame_h * ROI[1])
    rx2 = int(frame_w * ROI[2])
    ry2 = int(frame_h * ROI[3])

    first_roi = first_frame[ry1:ry2, rx1:rx2]
    prev_gray = cv2.cvtColor(first_roi, cv2.COLOR_BGR2GRAY)

    motion_history = []
    frame_count = 1

    print("Analyzing bowler run-up area...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        roi_frame = frame[ry1:ry2, rx1:rx2]
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)

        diff = cv2.absdiff(prev_gray, gray)
        _, thresh = cv2.threshold(diff, PIXEL_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
        thresh = cv2.medianBlur(thresh, 5)

        motion_score = cv2.countNonZero(thresh)
        time_sec = frame_count / fps
        motion_history.append((time_sec, motion_score))

        prev_gray = gray
        frame_count += 1

    cap.release()

    if not motion_history:
        raise Exception("No motion data collected")

    times = np.array([t for t, _ in motion_history])
    scores = np.array([s for _, s in motion_history], dtype=np.float32)

    window = max(3, int(fps * SMOOTH_SECONDS))
    kernel = np.ones(window) / window
    smooth_scores = np.convolve(scores, kernel, mode="same")

    print(
        f"Raw motion stats: min={scores.min():.1f}, "
        f"max={scores.max():.1f}, median={np.median(scores):.1f}"
    )
    print(
        f"Smoothed motion stats: min={smooth_scores.min():.1f}, "
        f"max={smooth_scores.max():.1f}, median={np.median(smooth_scores):.1f}"
    )
    print(f"Using MOTION_THRESHOLD={MOTION_THRESHOLD}")

    # =========================
    # DETECT EVENTS
    # =========================
    events = []
    last_event_time = -999.0
    armed = True

    for i in range(1, len(smooth_scores)):
        curr_time = times[i]
        prev_score = smooth_scores[i - 1]
        curr_score = smooth_scores[i]

        crossed_up = prev_score < MOTION_THRESHOLD and curr_score >= MOTION_THRESHOLD
        dropped_back = curr_score < (MOTION_THRESHOLD * 0.6)

        if armed and crossed_up and (curr_time - last_event_time >= MIN_SECONDS_BETWEEN_EVENTS):
            events.append(curr_time)
            last_event_time = curr_time
            armed = False

        if not armed and dropped_back:
            armed = True

    print(f"Detected before filtering: {len(events)}")

    # =========================
    # FILTER EVENTS BY TIME GAP
    # =========================
    filtered_events = []
    last_kept_time = -999.0

    for t in events:
        if t - last_kept_time >= MIN_EVENT_GAP:
            filtered_events.append(t)
            last_kept_time = t

    events = filtered_events

    print(f"Detected after filtering: {len(events)}")

    # =========================
    # BUILD CLIPS
    # =========================
    video = VideoFileClip(input_path)
    clips = []

    for t in events:
        start = max(t - PRE_BUFFER, 0)
        end = min(t + POST_BUFFER, video.duration)

        if end - start < MIN_CLIP_LENGTH:
            end = min(start + MIN_CLIP_LENGTH, video.duration)

        clips.append(video.subclipped(start, end))

    if not clips:
        raise Exception("No clips detected")

    final = concatenate_videoclips(clips)
    final.write_videofile(output_path)

    video.close()
    final.close()

    for clip in clips:
        clip.close()


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


@app.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    roi_x1: float = Form(...),
    roi_y1: float = Form(...),
    roi_x2: float = Form(...),
    roi_y2: float = Form(...)
):
    file_id = str(uuid.uuid4())

    input_path = os.path.join(UPLOAD_DIR, f"{file_id}.mp4")
    output_path = os.path.join(OUTPUT_DIR, f"{file_id}_out.mp4")

    roi = (roi_x1, roi_y1, roi_x2, roi_y2)

    with open(input_path, "wb") as buffer:
        buffer.write(await file.read())

    process_video(input_path, output_path, roi)

    return {"download_url": f"/download/{file_id}"}


@app.get("/download/{file_id}")
def download_video(file_id: str):
    output_path = os.path.join(OUTPUT_DIR, f"{file_id}_out.mp4")
    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename="highlights.mp4"
    )