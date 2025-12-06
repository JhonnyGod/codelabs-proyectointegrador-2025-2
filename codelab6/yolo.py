from ultralytics import YOLO

model_yolo = YOLO("yolov8n.pt")
results = model_yolo("perros.png")
results.show()