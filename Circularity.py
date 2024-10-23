# Entosis - Circularity

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import measure, morphology
from scipy.ndimage import binary_fill_holes

# Load the image
image_path = 'C:/Users/mvl16/OneDrive - The University of Akron/Desktop/Entosis/BxPC3_33.jpg'
image = cv2.imread(image_path)

# Check if the image has an alpha channel and convert to BGR
if image.shape[2] == 4:  # If the image has four channels (e.g., BGRA)
    image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

# Step 1: Display the Original Image
plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis('off')
plt.show()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 2: Display the Grayscale Image
plt.figure(figsize=(10, 5))
plt.imshow(gray, cmap='gray')
plt.title("Grayscale Image")
plt.axis('off')
plt.show()

# Enhance contrast using adaptive histogram equalization (CLAHE)
clahe = cv2.createCLAHE(clipLimit=100.0, tileGridSize=(8, 8))
enhanced = clahe.apply(gray)

# Step 3: Display the Enhanced Contrast Image
plt.figure(figsize=(10, 5))
plt.imshow(enhanced, cmap='gray')
plt.title("Enhanced Contrast")
plt.axis('off')
plt.show()

# Invert the image to make the bright circular areas prominent
inverted = cv2.bitwise_not(enhanced)

# Step 4: Display the Inverted Image
plt.figure(figsize=(10, 5))
plt.imshow(inverted, cmap='gray')
plt.title("Inverted Image")
plt.axis('off')
plt.show()

# Apply Gaussian blur to reduce noise
blurred = cv2.GaussianBlur(inverted, (5, 5), 0)

# Use adaptive thresholding for initial segmentation
binary_image = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 81, 5)

# Step 5: Display the Binary Image
plt.figure(figsize=(10, 5))
plt.imshow(binary_image, cmap='gray')
plt.title("Binary Image")
plt.axis('off')
plt.show()

# Define thresholds for circularity and minimum area
circularity_threshold = 0.65  # Adjust this threshold as needed
min_area_threshold = 100      # Set minimum area to filter small objects

# Create an empty mask for the most circular cells
circular_cells_mask = np.zeros_like(binary_image)

# Find contours
contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Loop through contours to find the most circular cells
for contour in contours:
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if perimeter > 0:
        circularity = 4 * np.pi * (area / (perimeter ** 2))

        # Check if the contour meets the circularity and area thresholds
        if circularity >= circularity_threshold and area >= min_area_threshold:
            # Fill the contour on the mask
            cv2.drawContours(circular_cells_mask, [contour], -1, 255, thickness=cv2.FILLED)

# Step 6: Display the isolated circular areas
plt.figure(figsize=(10, 5))
plt.imshow(circular_cells_mask, cmap='gray')
plt.title("Filtered Circular Areas")
plt.axis('off')
plt.show()

# Optional: Display the original image with circular areas highlighted
highlighted_image = image.copy()
highlighted_image[circular_cells_mask == 255] = [255, 0, 0]  # Highlight in red

plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(highlighted_image, cv2.COLOR_BGR2RGB))
plt.title("Original Image with Filtered Circular Areas Highlighted")
plt.axis('off')
plt.show()

