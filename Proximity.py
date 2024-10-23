import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance

# Load the image
image_path = 'C:/Users/mvl16/OneDrive - The University of Akron/Desktop/Entosis/BxPC3_33.jpg'
image = cv2.imread(image_path)

# Check if the image has an alpha channel and convert to BGR
if image.shape[2] == 4:  # If the image has four channels (e.g., BGRA)
    image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Enhance contrast using adaptive histogram equalization (CLAHE)
clahe = cv2.createCLAHE(clipLimit=100.0, tileGridSize=(8, 8))
enhanced = clahe.apply(gray)

# Invert the image to make the cells prominent
inverted = cv2.bitwise_not(enhanced)

# Apply Gaussian blur to reduce noise
blurred = cv2.GaussianBlur(inverted, (5, 5), 0)

# Use Otsu's thresholding for initial segmentation
binary_image = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 251, 5)

# Find contours
contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Minimum area threshold for filtering out smaller cells
min_area_threshold = 750  # Adjust this value based on the image size and expected cell sizes

# Get the dimensions of the image
height, width = binary_image.shape

# Filter out contours that are smaller than the minimum area threshold and that touch the edges
filtered_contours = []
for cnt in contours:
    if cv2.contourArea(cnt) >= min_area_threshold:
        # Check if any point of the contour is on the edge of the image
        if not any(point[0][0] <= 0 or point[0][0] >= width - 1 or point[0][1] <= 0 or point[0][1] >= height - 1 for point in cnt):
            filtered_contours.append(cnt)

# Calculate the centroids of all filtered contours
centroids = []
for contour in filtered_contours:
    M = cv2.moments(contour)
    if M['m00'] != 0:  # To avoid division by zero
        cX = int(M['m10'] / M['m00'])
        cY = int(M['m01'] / M['m00'])
        centroids.append((cX, cY))

# Define a proximity threshold (in pixels)
proximity_threshold = 80  # Adjust this based on the image scale

# Find cells that have neighboring cells within the proximity threshold
close_cells_mask = np.zeros_like(binary_image)
for i, (x1, y1) in enumerate(centroids):
    for j, (x2, y2) in enumerate(centroids):
        if i != j:  # Skip comparing the same cell
            dist = distance.euclidean((x1, y1), (x2, y2))
            if dist < proximity_threshold:
                # Draw the corresponding contour on the mask
                cv2.drawContours(close_cells_mask, [filtered_contours[i]], -1, 255, thickness=cv2.FILLED)
                break  # No need to check further if a nearby cell is found

# Step 1: Display the original image
plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis('off')
plt.show()

# Step 2: Display the segmented cells (binary image)
plt.figure(figsize=(10, 5))
plt.imshow(binary_image, cmap='gray')
plt.title("Segmented Cells (Binary Image)")
plt.axis('off')
plt.show()

# Step 3: Display the filtered cells (size-based filtering)
filtered_mask = np.zeros_like(binary_image)
cv2.drawContours(filtered_mask, filtered_contours, -1, 255, thickness=cv2.FILLED)

plt.figure(figsize=(10, 5))
plt.imshow(filtered_mask, cmap='gray')
plt.title("Filtered Cells (Size-based)")
plt.axis('off')
plt.show()

# Step 4: Display the cells with nearby neighbors
plt.figure(figsize=(10, 5))
plt.imshow(close_cells_mask, cmap='gray')
plt.title("Cells with Nearby Neighbors")
plt.axis('off')
plt.show()

# Optional: Highlight cells with nearby neighbors on the original image
highlighted_image = image.copy()
highlighted_image[close_cells_mask == 255] = [0, 255, 0]  # Highlight in green

plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(highlighted_image, cv2.COLOR_BGR2RGB))
plt.title("Original Image with Cells Having Nearby Neighbors Highlighted")
plt.axis('off')
plt.show()


