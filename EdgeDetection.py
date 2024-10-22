# Entosis - Edge/Shape Detection 

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import measure, morphology
from scipy.ndimage import binary_fill_holes

# Load the image
image_path = 'C:/Users/mvl16/OneDrive - The University of Akron/Desktop/Entosis/BxPC3_50.jpg'
image = cv2.imread(image_path)

# Step 1: Original Image
plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis('off')
plt.show()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 2: Grayscale Image
plt.figure(figsize=(10, 5))
plt.imshow(gray, cmap='gray')
plt.title("Grayscale Image")
plt.axis('off')
plt.show()

# Enhance contrast using adaptive histogram equalization (CLAHE)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced = clahe.apply(gray)

# Step 3: Enhanced Contrast
plt.figure(figsize=(10, 5))
plt.imshow(enhanced, cmap='gray')
plt.title("Enhanced Contrast")
plt.axis('off')
plt.show()

# Apply a Gaussian blur to reduce noise
blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

# Step 4: Blurred Image
plt.figure(figsize=(10, 5))
plt.imshow(blurred, cmap='gray')
plt.title("Gaussian Blurred Image")
plt.axis('off')
plt.show()

# Use Otsu's thresholding for initial segmentation
binary_image = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 99, 9) #########AUTOMATE

# Step 5: Binary Image (Adaptive Mean Thresholding)
plt.figure(figsize=(10, 5))
plt.imshow(binary_image, cmap='gray')
plt.title("Binary Image")
plt.axis('off')
plt.show()

# Perform morphological opening to remove small noise
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
opened = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel, iterations=2)

# Step 6: Morphological Opening
plt.figure(figsize=(10, 5))
plt.imshow(opened, cmap='gray')
plt.title("Morphological Opening")
plt.axis('off')
plt.show()

# Perform morphological closing to close small gaps in the cell regions
closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

# Step 7: Morphological Closing
plt.figure(figsize=(10, 5))
plt.imshow(closed, cmap='gray')
plt.title("Morphological Closing")
plt.axis('off')
plt.show()

# Step 8: Remove small objects and fill holes
# Label the connected components
labeled_image = measure.label(closed)

# Measure the area of each component
regions = measure.regionprops(labeled_image)
areas = [region.area for region in regions]

# Calculate the mean area
mean_area = np.mean(areas)

# Remove objects smaller than the mean area
filtered_image = morphology.remove_small_objects(labeled_image, min_size=int(mean_area))

# Fill any holes in the segmented cells
final_image = binary_fill_holes(filtered_image)

# Step 9: Remove cells touching the edges
# Create a mask for the edges
edge_mask = np.zeros(final_image.shape, dtype=bool)
edge_mask[0, :] = True  # Top edge
edge_mask[-1, :] = True  # Bottom edge
edge_mask[:, 0] = True  # Left edge
edge_mask[:, -1] = True  # Right edge

# Identify regions touching the edges
edge_touching_labels = np.unique(labeled_image[edge_mask])
edge_touching_labels = edge_touching_labels[edge_touching_labels > 0]  # Exclude background

# Remove edge-touching regions
for label in edge_touching_labels:
    final_image[labeled_image == label] = 0

# Convert final image to binary (0 and 1)
final_binary_image = (final_image > 0).astype(np.uint8) * 255

# Step 11: Display final processed image
plt.figure(figsize=(10, 5))
plt.imshow(final_binary_image, cmap='gray')
plt.title("Final Processed Image (Filtered, Holes Filled, Edge Cells Removed & Thin Connections Eliminated)")
plt.axis('off')
plt.show()

# Find contours
contours, _ = cv2.findContours(final_binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Create an empty list to store crescent contours
irregular_contours = []

# Loop through contours and filter for crescent shapes
for contour in contours:
    # Calculate contour area and perimeter
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    # Avoid division by zero and calculate circularity
    if perimeter > 0:
        circularity = 4 * np.pi * (area / (perimeter ** 2))
        
        # Filter less circular shapes based on circularity threshold
        if circularity < 0.7:
            # Get the convex hull and convexity defects
            hull = cv2.convexHull(contour, returnPoints=False)
            defects = cv2.convexityDefects(contour, hull)

            # Analyze convexity defects to identify crescent-like features
            if defects is not None:
                irregular_shape = False
                defect_count = 0
                
                # Loop through defects to count significant inward deviations
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    start = tuple(contour[s][0])
                    end = tuple(contour[e][0])
                    far = tuple(contour[f][0])

                    # Check if defect depth is significant enough (e.g., > 10 pixels)
                    if d > 20 * 256:  # Defects are in fixed-point format with 8 fractional bits
                        defect_count += 1
                
                # Crescent shapes usually have a few significant convexity defects
                if 1 <= defect_count <= 3:
                    irregular_shape = True

            # If the contour is crescent-like, add it to the list
            if irregular_shape:
                irregular_contours.append(contour)
                
# Plot each crescent shape as a 2-D plot of its edge and the filled shape
plt.figure(figsize=(15, 10))
plt.title("2-D Plot of Irregular Shape Edges and Filled Shapes")
plt.xlabel("X-coordinate")
plt.ylabel("Y-coordinate")

# Create a new axis for filled shapes
for i, contour in enumerate(irregular_contours):
    # Extract the x and y coordinates of the contour points
    contour = contour.squeeze()
    if len(contour.shape) == 2:
        x_points = contour[:, 0]
        y_points = contour[:, 1]

        # Plot the contour as a line in the 2-D plot
        plt.plot(x_points, y_points, label=f"Shape {i + 1}", linewidth=2)

        # Fill the area of the contour
        plt.fill(x_points, y_points, alpha=0.3)  # Fill with transparency

# Add legend and show the plot
plt.legend()
plt.gca().invert_yaxis()  # Invert y-axis to match image coordinates
plt.tight_layout()
plt.show()


# Plot each crescent shape separately with its derivatives
for i, contour in enumerate(irregular_contours):
    # Extract the x and y coordinates of the contour points
    contour = contour.squeeze()
    if len(contour.shape) == 2:
        x_points = contour[:, 0]
        y_points = contour[:, 1]

        # Compute first derivative (approximating the slope)
        dx = np.gradient(x_points)
        dy = np.gradient(y_points)
        slope = np.sqrt(dx**2 + dy**2)

        # Compute second derivative (approximating curvature)
        d2x = np.gradient(dx)
        d2y = np.gradient(dy)
        curvature = np.sqrt(d2x**2 + d2y**2)

        # Plot the original shape
        plt.figure(figsize=(10, 5))
        plt.plot(x_points, y_points, label="Shape")
        plt.title(f"Shape {i + 1}")
        plt.xlabel("X-coordinate")
        plt.ylabel("Y-coordinate")
        plt.axis('equal')
        plt.gca().invert_yaxis()  # Invert y-axis to match image coordinates
        plt.legend()
        plt.show()

        # Plot the first derivative (slope)
        plt.figure(figsize=(10, 5))
        plt.plot(slope, label="First Derivative (Slope)")
        plt.title(f"Slope (Shape {i + 1})")
        plt.xlabel("Point Index")
        plt.ylabel("Slope Magnitude")
        plt.legend()
        plt.show()

        # Plot the second derivative (curvature)
        plt.figure(figsize=(10, 5))
        plt.plot(curvature, label="Second Derivative (Curvature)")
        plt.title(f"Curvature (Shape {i + 1})")
        plt.xlabel("Point Index")
        plt.ylabel("Curvature Magnitude")
        plt.legend()
        plt.show()

# Create a new blank image to draw the irregular contours
irregular_image = np.zeros_like(image)

# Draw each irregular contour on the new image
for contour in irregular_contours:
    cv2.drawContours(irregular_image, [contour], -1, (255, 255, 255), thickness=cv2.FILLED)

# Step 11: Display final processed image with irregular shapes
plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(irregular_image, cv2.COLOR_BGR2RGB))
plt.title("Irregular Shapes Isolated")
plt.axis('off')
plt.show()
