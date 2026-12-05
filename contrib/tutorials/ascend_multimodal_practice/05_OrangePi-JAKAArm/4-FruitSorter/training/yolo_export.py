from ultralytics import YOLO

# Load trained weights
model = YOLO("runs/detect/fruit_yolo11n_corrected/weights/best.pt")

# Export ONNX; opset=12 is a widely supported stable version
model.export(format="onnx", opset=12, imgsz=[640,640])