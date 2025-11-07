import cv2
import numpy as np
from matplotlib import pyplot as plt
import os

# ----------------------------
# 1. Load the color image
# ----------------------------
image_path = 'mountain.jpg'
img = cv2.imread(image_path, cv2.IMREAD_COLOR)

if img is None:
    raise FileNotFoundError(f"Image file '{image_path}' not found. Make sure it exists in the folder.")

# ----------------------------
# 2. Histogram Equalization (Color)
# ----------------------------
ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
hist_eq_color = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
cv2.imwrite('histogram_equalization.jpg', hist_eq_color)

# ----------------------------
# 3. CLAHE (Color)
# ----------------------------
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
ycrcb_clahe = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
ycrcb_clahe[:, :, 0] = clahe.apply(ycrcb_clahe[:, :, 0])
clahe_color = cv2.cvtColor(ycrcb_clahe, cv2.COLOR_YCrCb2BGR)
cv2.imwrite('clahe.jpg', clahe_color)

# ----------------------------
# 4. Sharpening
# ----------------------------
sharpen_kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
sharpened_img = cv2.filter2D(img, -1, sharpen_kernel)
cv2.imwrite('sharpening.jpg', sharpened_img)

# ----------------------------
# 5. Bilateral Filtering
# ----------------------------
bilateral_img = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
cv2.imwrite('bilateral_filtering.jpg', bilateral_img)

# ----------------------------
# 6. Display results
# ----------------------------
images = [img, hist_eq_color, clahe_color, sharpened_img, bilateral_img]
titles = ['Original Image', 'Histogram Equalization', 'CLAHE', 'Sharpening', 'Bilateral Filtering']

plt.figure(figsize=(15, 8))
for i in range(5):
    plt.subplot(2, 3, i+1)
    plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()

# ----------------------------
# 7. Explanation Table (for assignment)
# ----------------------------
print("""
Objective & Technique Description:

1. Histogram Equalization:
   - Enhances global contrast of the image.
   - Makes dark areas brighter and bright areas darker to improve overall visibility.

2. CLAHE:
   - Adaptive method for contrast enhancement.
   - Prevents over-amplification of noise in uniform regions.

3. Sharpening:
   - Enhances edges and fine details.
   - Makes objects in the image appear clearer.

4. Bilateral Filtering:
   - Reduces noise while keeping edges sharp.
   - Useful for smoothing regions without losing important features.
""")
