from ultralytics import YOLO

print("Loading model...")
model = YOLO("yolo26n.pt")

print("Starting evaluation...")
metrics = model.val(data="dataset.yaml", imgsz=320, device="cpu")

print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)