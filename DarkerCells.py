## Entosis - Darker Cells Segmentation

# Libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob


# Load the image
#image_path = r"C:\Users\emr115\Documents\0Schooldocs\Research\Entosis\imgs\BxPC3_35b.jpg"
#image = cv2.imread(image_path)

# Read in all jpgs as a list
allfiles = glob.glob(r'C:\Users\emr115\Documents\0Schooldocs\Research\Entosis\imgs\*.jpg')


for file in allfiles:
    
    # Loads image
    image = cv2.imread(file.replace("\\", '/'))
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Otsu's thresholding to calculate the threshold value
    otsu_threshold_value, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Calculate the mean intensity of the grayscale image
    mean_intensity = np.mean(gray)
    
    # Calculate the adjusted threshold by subtracting a fraction of the mean intensity
    adjusted_threshold_value = max(otsu_threshold_value - 0.25 * mean_intensity, 0)
    
    # Apply the new threshold
    _, thresholded = cv2.threshold(gray, adjusted_threshold_value, 255, cv2.THRESH_BINARY_INV)
    
    # Find contours in the thresholded image
    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Calculate the mean area of the contours
    areas = [cv2.contourArea(cnt) for cnt in contours]
    mean_area = np.mean(areas)
    
    # Use a scaling factor to filter out smaller objects 
    scaling_factor = 1.5  # Adjust this factor as needed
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
    plt.title(file)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()
    
    # Display the image with highlighted darker nucleus
    plt.figure(figsize=(15, 5))
    plt.title("Highlighted Darker Nucleus")
    plt.imshow(cv2.cvtColor(highlighted_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()
    
    # Display the masked image
    plt.figure(figsize=(15, 5))
    plt.title("Masked Image (Filtered Larger Regions)")
    plt.imshow(cv2.cvtColor(masked_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()

