from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(
    data="dataset.yaml",
    epochs=35,
    imgsz=320,
    batch=8,
    device="cpu"
)