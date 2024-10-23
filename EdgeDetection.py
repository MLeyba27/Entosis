# Entosis Irregular Shapes

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import measure, morphology
from scipy.ndimage import binary_fill_holes

# Load the image
image_path = 'C:/Users/mvl16/OneDrive - The University of Akron/Desktop/Entosis/BxPC3_33.jpg'
image = cv2.imread(image_path)

# Step 1: Original Image
plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis('off')
plt.show()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Enhance contrast using adaptive histogram equalization (CLAHE)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced = clahe.apply(gray)

# Apply a Gaussian blur to reduce noise
blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

# Use Otsu's thresholding for initial segmentation
binary_image = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 201, 5)

# Perform morphological operations
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
opened = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel, iterations=2)
closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

# Label the connected components
labeled_image = measure.label(closed)
regions = measure.regionprops(labeled_image)
areas = [region.area for region in regions]
mean_area = np.mean(areas)

# Remove objects smaller than the mean area
filtered_image = morphology.remove_small_objects(labeled_image, min_size=int(mean_area))
final_image = binary_fill_holes(filtered_image)

# Create a binary mask
final_binary_image = (final_image > 0).astype(np.uint8) * 255

# Find contours
contours, _ = cv2.findContours(final_binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Create an empty list to store crescent contours
irregular_contours = []

# Loop through contours and filter for crescent shapes
for contour in contours:
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if perimeter > 0:
        circularity = 4 * np.pi * (area / (perimeter ** 2))
        
        if circularity < 0.7:
            hull = cv2.convexHull(contour, returnPoints=False)
            defects = cv2.convexityDefects(contour, hull)

            if defects is not None:
                irregular_shape = False
                defect_count = 0
                
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    if d > 20 * 256:
                        defect_count += 1
                
                if 1 <= defect_count <= 3:
                    irregular_shape = True

            if irregular_shape:
                irregular_contours.append(contour)

# Create a copy of the original image to highlight the irregular contours
highlighted_image = image.copy()

# Draw the irregular contours on the copied image
for contour in irregular_contours:
    cv2.drawContours(highlighted_image, [contour], -1, (0, 0, 255), thickness=2)  # Red color for highlighting

# Display the original image with the highlighted contours
plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(highlighted_image, cv2.COLOR_BGR2RGB))
plt.title("Original Image with Irregular Contours Highlighted")
plt.axis('off')
plt.show()
