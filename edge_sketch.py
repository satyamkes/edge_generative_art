import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import random

# ---------- Paths ----------
INPUT_IMAGE_PATH = "input/input.jpg"
OUTPUT_DIR = "output"
OUTPUT_IMAGE_PATH = os.path.join(OUTPUT_DIR, "edge_sketch.png")

# ---------- Create output directory if not exists ----------
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ---------- Load Image ----------
image = cv2.imread(INPUT_IMAGE_PATH)

if image is None:
    raise FileNotFoundError("Input image not found. Place image inside input/input.jpg")

# ---------- Convert to Grayscale ----------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# ---------- Noise Reduction ----------
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# ---------- Generative Edge Detection ----------
t1 = random.randint(30, 80)
t2 = random.randint(120, 200)

edges = cv2.Canny(blur, t1, t2)

# ---------- Invert for Sketch Effect ----------
sketch = cv2.bitwise_not(edges)

# ---------- Save Output ----------
cv2.imwrite(OUTPUT_IMAGE_PATH, sketch)

# ---------- Display Output ----------
plt.figure(figsize=(8, 8))
plt.imshow(sketch, cmap="gray")
plt.axis("off")
plt.title("Edge-Based Generative Sketch")
plt.show()

print("Artwork generated successfully!")
print(f"Saved at: {OUTPUT_IMAGE_PATH}")
