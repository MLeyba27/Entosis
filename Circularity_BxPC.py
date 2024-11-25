# Entosis - Circularity - Vacoule Segmentation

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
    if filename.endswith('.jpg'):  # Process only .jpg files
        image_path = os.path.join(folder_path, filename)

        # Load the image
        image = cv2.imread(image_path)

        # Check if the image has an alpha channel and convert to BGR if necessary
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

        # Enhance contrast using adaptive histogram equalization (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(5, 5))
        enhanced = clahe.apply(gray)

        # Invert the image to make the bright circular areas (vacuoles) more prominent
        inverted = cv2.bitwise_not(enhanced)

        # Noise reduction
        blurred = cv2.GaussianBlur(inverted, (5, 5), 0)

        # Use adaptive thresholding for initial segmentation
        binary_image = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 201, 7)

        # Morphological Operations to clean up the binary image
        kernel = np.ones((1, 1), np.uint8)  # Define a kernel for morphological operations
        closed_mask = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel, iterations=2)  # Closing to fill small holes

        # Optional: Fill holes within the vacuole regions (using binary fill holes)
        filled_mask = binary_fill_holes(closed_mask).astype(np.uint8) * 255

        # Step 2: Display the Binary Image after Morphological Operations
        plt.figure(figsize=(10, 5))
        plt.imshow(filled_mask, cmap='gray')
        plt.title("Binary Image after Morphological Operations")
        plt.axis('off')
        plt.show()

        # Now find contours on the cleaned binary image
        contours, _ = cv2.findContours(filled_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Define minimum area threshold
        min_area_threshold = 500  # Set minimum area to filter small objects

        # List to store circularity values
        circularities = []

        # Loop through contours to compute circularity
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)

            if perimeter > 0:
                circularity = 4 * np.pi * (area / (perimeter ** 2))
                circularities.append(circularity)  # Store circularity value

        # Calculate mean and standard deviation of circularity values
        if circularities:  # Only compute if there are contours
            mean_circularity = np.mean(circularities)
            std_circularity = np.std(circularities)

            # Set circularity threshold as mean + 1 standard deviation
            circularity_threshold = mean_circularity + std_circularity/2
        else:
            circularity_threshold = 0  # In case no contours are found

        # Create a new mask for vacuoles based on circularity and area
        vacuole_mask = np.zeros_like(filled_mask)

        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)

            if perimeter > 0:
                circularity = 4 * np.pi * (area / (perimeter ** 2))

                # Check if the contour meets the circularity and area thresholds
                if circularity >= circularity_threshold and area >= min_area_threshold:
                    # Fill the contour on the vacuole mask
                    cv2.drawContours(vacuole_mask, [contour], -1, 255, thickness=cv2.FILLED)

        # Optional: Display the final vacuole mask
        plt.figure(figsize=(10, 5))
        plt.imshow(vacuole_mask, cmap='gray')
        plt.title("Final Vacuole Mask after Circularity Filtering")
        plt.axis('off')
        plt.show()

        # Optional: Display the original image with vacuoles highlighted
        highlighted_image = image.copy()
        highlighted_image[vacuole_mask == 255] = [0, 0, 255]  # Highlight vacuoles in red

        plt.figure(figsize=(10, 5))
        plt.imshow(cv2.cvtColor(highlighted_image, cv2.COLOR_BGR2RGB))
        plt.title("Original Image with Vacuoles Highlighted")
        plt.axis('off')
        plt.show()
