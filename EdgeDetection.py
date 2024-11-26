# Entosis Irregular Shapes

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import measure, morphology
from scipy.ndimage import binary_fill_holes
import os

# Folder path containing the images
folder_path = 'C:/Users/mvl16/OneDrive - The University of Akron/Desktop/Entosis/'

# Loop through each image in the folder
for filename in os.listdir(folder_path):
    if filename.endswith('.png'):  # Process only .jpg files
        image_path = os.path.join(folder_path, filename)

        # Load the image
        image = cv2.imread(image_path)

        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Enhance contrast using adaptive histogram equalization (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2, 2))
        enhanced = clahe.apply(gray)

        # Noise reduction
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
        blurred = cv2.medianBlur(blurred, 5)

        # Use adaptive thresholding for segmentation
        binary_image = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 101, 5)

        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel, iterations=2)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Label connected components
        labeled_image = measure.label(closed)
        regions = measure.regionprops(labeled_image)
        areas = [region.area for region in regions]
        mean_area = np.mean(areas)

        # Remove small objects
        filtered_image = morphology.remove_small_objects(labeled_image, min_size=int(mean_area))
        final_image = binary_fill_holes(filtered_image)

        # Convert to binary mask
        final_binary_image = (final_image > 0).astype(np.uint8) * 255

        # Find contours
        contours, _ = cv2.findContours(final_binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Highlight crescent-shaped contours
        highlighted_image = image.copy()
        crescent_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 0.75 * mean_area:  # Ensure the contour has a reasonable size
                perimeter = cv2.arcLength(contour, True)
                circularity = 4 * np.pi * (area / (perimeter ** 2)) if perimeter > 0 else 0

                # Check circularity
                if 0.2 < circularity < 0.65:  # Low circularity range
                    ellipse = cv2.fitEllipse(contour)  # Fit an ellipse to the contour
                    major_axis = max(ellipse[1])  # Major axis length
                    minor_axis = min(ellipse[1])  # Minor axis length
                    aspect_ratio = major_axis / minor_axis if minor_axis > 0 else 0

                    # Check aspect ratio (elongation)
                    if aspect_ratio > 1.5:  # Crescent shapes are elongated
                        hull = cv2.convexHull(contour, returnPoints=False)
                        defects = cv2.convexityDefects(contour, hull)

                        # Check convexity defects
                        if defects is not None:
                            inward_curves = sum(
                                1 for i in range(defects.shape[0])
                                if defects[i, 0][3] > 15 * 256  # Defect depth threshold
                            )
                            if 1 <= inward_curves <= 3:  # Crescent shapes have limited concavity
                                crescent_contours.append(contour)

        # Draw the crescent-shaped contours on the highlighted image
        for contour in crescent_contours:
            cv2.drawContours(highlighted_image, [contour], -1, (0, 0, 255), thickness=2)

        # Display all results in a single figure
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        ax[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax[0].set_title("Original Image")
        ax[0].axis('off')

        ax[1].imshow(final_binary_image, cmap='gray')
        ax[1].set_title("Binary Image")
        ax[1].axis('off')

        ax[2].imshow(cv2.cvtColor(highlighted_image, cv2.COLOR_BGR2RGB))
        ax[2].set_title("Highlighted Contours")
        ax[2].axis('off')

        plt.tight_layout()
        plt.show()

