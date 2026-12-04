import subprocess
from pathlib import Path
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

results = model.predict(
    source="https://media.istockphoto.com/id/157717930/photo/three-f-16-fighter-jets-on-tarmac-ready-for-flight.jpg?s=612x612&w=0&k=20&c=_O0S-kCmacO1NRT8IN0m6KDFsB2B3M8UlNqIlDXrZkI=",  # Or your direct image URL
    imgsz=320,
    conf=0.20,
    save=True
)

# Print detections
for box in results[0].boxes:
    confidence = float(box.conf[0])
    print(f"Detected airplane with {confidence:.1%} confidence")

# Automatically open the saved result image in Mac Preview
saved_dir = Path(results[0].save_dir)
saved_files = list(saved_dir.glob("*.*"))
if saved_files:
    print("Opening:", saved_files[0])
    subprocess.run(["open", str(saved_files[0])])