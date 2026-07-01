from ultralytics import YOLO

# Load pretrained YOLO model
model = YOLO("yolo11n.pt")

# Run object detection on a sample image
results = model(r"C:\testFFMPEG", save=True)

print("Object detection completed!")