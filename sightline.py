import time
import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLOv8 Nano model (auto-downloads on first run)
model = YOLO("yolov8n.pt")

# Open default laptop webcam
cap = cv2.VideoCapture(0)

# State trackers for timers and animations
fall_start_time = None
FALL_TIME_THRESHOLD = 3.0  # Seconds lying down before SOS triggers
light_last_active = 0
LIGHT_HOLD_TIME = 2.0  # Seconds streetlight stays at 100% after person leaves
frame_counter = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read from webcam.")
        break

    # Mirror the webcam feed so moving left/right feels natural during your live pitch
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    overlay = frame.copy()
    frame_counter += 1

    # 1. DEFINE DYNAMIC SPATIAL ZONES (Adapts to any webcam resolution)
    # Zone A (Left side): Public Pathway for Adaptive Streetlight & Fall Detection
    pathway_zone = np.array(
        [
            [int(w * 0.05), int(h * 0.15)],
            [int(w * 0.52), int(h * 0.15)],
            [int(w * 0.52), int(h * 0.92)],
            [int(w * 0.05), int(h * 0.92)],
        ],
        np.int32,
    )

    # Zone B (Right side): Restricted Perimeter Fence for Intruder Detection
    perimeter_zone = np.array(
        [
            [int(w * 0.58), int(h * 0.15)],
            [int(w * 0.95), int(h * 0.15)],
            [int(w * 0.95), int(h * 0.92)],
            [int(w * 0.58), int(h * 0.92)],
        ],
        np.int32,
    )

    person_in_pathway = False
    intruder_detected = False
    fall_detected = False
    any_fall_candidate = False

    # 2. RUN YOLOv8 PERSON DETECTION
    results = model(frame, conf=0.45, verbose=False)

    for r in results:
        for box in r.boxes:
            # Class 0 in COCO dataset is 'person'
            if int(box.cls[0]) == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                box_w = x2 - x1
                box_h = y2 - y1

                # Use center point of bounding box to test which zone the person is in
                center_pt = (int((x1 + x2) / 2), int((y1 + y2) / 2))

                in_pathway = (
                    cv2.pointPolygonTest(pathway_zone, center_pt, False) >= 0
                )
                in_perimeter = (
                    cv2.pointPolygonTest(perimeter_zone, center_pt, False) >= 0
                )

                # --- RULE 1: RESTRICTED PERIMETER (INTRUDER CHECK) ---
                if in_perimeter:
                    intruder_detected = True
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(
                        frame,
                        "INTRUDER: PERIMETER BREACH",
                        (x1, max(y1 - 10, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

                # --- RULE 2: PUBLIC PATHWAY (STREETLIGHT + FALL CHECK) ---
                elif in_pathway:
                    person_in_pathway = True
                    light_last_active = time.time()

                    # Aspect Ratio Fall Check: Bounding box becomes wider than tall
                    if box_w > box_h * 1.15:
                        any_fall_candidate = True
                        if fall_start_time is None:
                            fall_start_time = time.time()
                        elapsed_fall = time.time() - fall_start_time

                        if elapsed_fall >= FALL_TIME_THRESHOLD:
                            fall_detected = True
                            cv2.rectangle(
                                frame, (x1, y1), (x2, y2), (0, 0, 255), 3
                            )
                            cv2.putText(
                                frame,
                                "ALERT: SOS - IMMOBILE PERSON",
                                (x1, max(y1 - 10, 30)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (0, 0, 255),
                                2,
                            )
                        else:
                            cv2.rectangle(
                                frame, (x1, y1), (x2, y2), (0, 165, 255), 2
                            )
                            cv2.putText(
                                frame,
                                f"VERIFYING FALL... {elapsed_fall:.1f}s",
                                (x1, max(y1 - 10, 30)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 165, 255),
                                2,
                            )
                    else:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            "Resident (Safe Walk)",
                            (x1, max(y1 - 10, 30)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 1)

                # Draw tracking dot at person's center
                cv2.circle(frame, center_pt, 6, (255, 255, 0), -1)

    if not any_fall_candidate:
        fall_start_time = None

    # 3. RENDER SMART ADAPTIVE STREETLIGHT (Zone A)
    streetlight_active = (time.time() - light_last_active) < LIGHT_HOLD_TIME
    if streetlight_active:
        # Warm yellow glow when resident is walking on pathway (100% Brightness)
        cv2.fillPoly(overlay, [pathway_zone], (0, 230, 255))
        light_status_text = "ADAPTIVE LED: 100% ACTIVE"
        energy_text = "0% (Active Illumination)"
        pathway_border_color = (0, 230, 255)
    else:
        # Dimmed dark-blue tint when empty (30% Idle Standby)
        cv2.fillPoly(overlay, [pathway_zone], (40, 30, 10))
        light_status_text = "IDLE: 30% DIM (ENERGY SAVE)"
        energy_text = "70% Saved (Standby Mode)"
        pathway_border_color = (180, 180, 180)

    # 4. RENDER PERIMETER DETERRENT STROBE (Zone B)
    if intruder_detected:
        # Alternate red/white flash every few frames to simulate active strobe deterrent
        strobe_color = (
            (0, 0, 255) if (frame_counter % 6 < 3) else (255, 255, 255)
        )
        cv2.fillPoly(overlay, [perimeter_zone], strobe_color)
        perimeter_border_color = (0, 0, 255)
    else:
        cv2.fillPoly(overlay, [perimeter_zone], (0, 0, 90))
        perimeter_border_color = (0, 0, 180)

    # Blend zone overlays smoothly onto live video
    frame = cv2.addWeighted(overlay, 0.28, frame, 0.72, 0)

    # Draw Zone Boundaries and Labels
    cv2.polylines(frame, [pathway_zone], True, pathway_border_color, 2)
    cv2.putText(
        frame,
        "ZONE A: PUBLIC PATHWAY",
        (int(w * 0.06), int(h * 0.19)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        pathway_border_color,
        2,
    )
    cv2.putText(
        frame,
        light_status_text,
        (int(w * 0.06), int(h * 0.24)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        pathway_border_color,
        2,
    )

    cv2.polylines(frame, [perimeter_zone], True, perimeter_border_color, 2)
    cv2.putText(
        frame,
        "ZONE B: PERIMETER FENCE (RESTRICTED)",
        (int(w * 0.59), int(h * 0.19)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (100, 100, 255),
        2,
    )

    # 5. TOP DASHBOARD HUD BAR
    cv2.rectangle(frame, (0, 0), (w, int(h * 0.11)), (20, 25, 30), -1)
    cv2.putText(
        frame,
        "SIGHTLINE AI | Township CCTV & Streetlight Controller",
        (20, int(h * 0.045)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Streetlight Energy: {energy_text}",
        (20, int(h * 0.088)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        1,
    )

    # Show Live Dispatch Banner at Bottom if Emergency or Intruder Triggers
    if fall_detected or intruder_detected:
        cv2.rectangle(frame, (0, int(h * 0.92)), (w, h), (0, 0, 200), -1)
        alert_msg = (
            "DISPATCH ALERT: AUXILIARY POLICE SENT TO CAM 12 (IMMOBILE PERSON)"
            if fall_detected
            else "SECURITY ALERT: PERIMETER STROBE ACTIVATED & GUARDHOUSE NOTIFIED"
        )
        cv2.putText(
            frame,
            alert_msg,
            (20, int(h * 0.97)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    cv2.imshow("SightLine Developer Dashboard", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()