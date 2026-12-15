import sys
sys.path.insert(0, "/home/jiayuan/ultralytics-main/ultralytics")

from ultralytics import YOLO


number = 3 #input how many tasks in your work
model = YOLO('C:/Users/anant/Documents/Abaja multi head model/optimized_multi_head_model-main/runs/multi/bdd_laptop/weights/best.pt')  # Validate the model
model.predict(source='C:/Users/anant/Documents/Abaja multi head model/optimized_multi_head_model-main/test_images/test.jpg', imgsz=(384,672), device=[3],name='v4_daytime', save=True, conf=0.25, iou=0.45, show_labels=False)
