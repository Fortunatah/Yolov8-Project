from ultralytics import YOLO

# Load a pretrained model (better than training from scratch)
model = YOLO('yolov8n.pt')

model.train(
    data='config.yaml',
    epochs=80,
    imgsz=1280,
    batch=16,
    mosaic=1.0,
    mixup=0.2,
    lr0=0.01,
    augment=True,
    patience=20  # Add this!
)