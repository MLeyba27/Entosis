## Entosis - Edge Detection

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image_path = 'C:/Users/mvl16/OneDrive - The University of Akron/Desktop/Entosis/BxPC3_46.jpg'
image = cv2.imread(image_path)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Enhance contrast using adaptive histogram equalization (CLAHE)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced = clahe.apply(gray)

# Apply a Gaussian blur to reduce noise
blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

# Use Otsu's thresholding for initial segmentation
_, binary_image = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# Perform morphological opening to remove small noise
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
opened = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel, iterations=2)

# Perform morphological closing to close small gaps in the cell regions
closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)


# Display the results
plt.figure(figsize=(15, 10))
plt.subplot(2, 2, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(2, 2, 2)
plt.title("Enhanced Contrast")
plt.imshow(enhanced, cmap='gray')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.title("Binary Image (Otsu's Thresholding)")
plt.imshow(binary_image, cmap='gray')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.title("Morphologically Processed")
plt.imshow(closed, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
