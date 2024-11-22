## Entosis - Darker Cells Segmentation

 # Libraries
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

# Folder path containing the images
folder_path = 'C:/Users/mvl16/OneDrive - The University of Akron/Desktop/Entosis/'

# Loop through each image in the folder
for filename in os.listdir(folder_path):
    # Check if the file is a .jpg (add other formats if needed)
    if filename.endswith('.jpg'):
        # Construct the full image path
        image_path = os.path.join(folder_path, filename)
        
        # Load the image
        image = cv2.imread(image_path)

        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply Otsu's thresholding to calculate the threshold value
        otsu_threshold_value, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        #Calculate the standard deviation of the gray scale image
        std_intesity = np.std(gray)

        # Calculate the adjusted threshold by subtracting a fraction of the mean intensity
        adjusted_threshold_value = max(otsu_threshold_value - 2.5*std_intesity, 0)

        # Apply the new threshold
        _, thresholded = cv2.threshold(gray, adjusted_threshold_value, 255, cv2.THRESH_BINARY_INV)

        # Find contours in the thresholded image
        contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Calculate the mean area of the contours
        areas = [cv2.contourArea(cnt) for cnt in contours]
        mean_area = np.mean(areas)

        # Use a scaling factor to filter out smaller objects
        scaling_factor = 2  # Adjust this factor as needed
        area_threshold = scaling_factor * mean_area

        # Create a mask to keep only contours with an area larger than the scaled area threshold
        filtered_mask = np.zeros_like(thresholded)
        for cnt in contours:
            if cv2.contourArea(cnt) >= area_threshold:
                cv2.drawContours(filtered_mask, [cnt], -1, 255, thickness=cv2.FILLED)

        # Mask the original image to keep only the larger regions
        masked_image = cv2.bitwise_and(image, image, mask=filtered_mask)

        # Create a copy of the original image to highlight the contours
        highlighted_image = image.copy()

        # Draw the filtered contours on the copied image
        for cnt in contours:
            if cv2.contourArea(cnt) >= area_threshold:
                cv2.drawContours(highlighted_image, [cnt], -1, (0, 0, 255), thickness=2)  # Red color for highlighting

        # Display the original image
        plt.figure(figsize=(15, 5))
        plt.title(f"Original Image - {filename}")
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()

        # Display the masked image
        plt.figure(figsize=(15, 5))
        plt.title(f"Masked Image (Filtered Larger Regions) - {filename}")
        plt.imshow(cv2.cvtColor(masked_image, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()

