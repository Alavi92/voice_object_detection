with open("transcript.txt", "r") as f:
    target_object = f.read().strip()
print("Looking for object:", target_object)

from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")  # small and fast model
image_path = "pic1.jpg"
image = cv2.imread(image_path)

# Resize to fit the screen (e.g., width 1280, keeping aspect ratio)
height, width = image.shape[:2]
new_width = 1280
new_height = int((new_width / width) * height)
image = cv2.resize(image, (new_width, new_height))


results = model(image)  # detect objects

# Display annotated image
annotated_img = results[0].plot()
cv2.imshow("Detection", annotated_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
