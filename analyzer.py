# analyzer.py
import cv2
import numpy as np

def preprocess_image(image_path):
    # Read the image
    img = cv2.imread(image_path)
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply a blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply adaptive thresholding to get a clean black and white image
    # This works better than simple thresholding for varying light conditions
    binary_img = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    return binary_img, img # Return original for later
# Add this function to analyzer.py

def detect_dots(binary_img):
    dot_coordinates = []
    
    # Find contours in the image
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        # Calculate area and filter out very small or very large contours
        area = cv2.contourArea(cnt)
        if 5 < area < 500: # Adjust these values based on your image resolution
            # Get the center of the contour (this is our dot's location)
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                dot_coordinates.append((cX, cY))
                
    return dot_coordinates
# Add this function to analyzer.py

def trace_lines(binary_img, dots):
    # Create a copy to draw on
    line_img = binary_img.copy()
    
    # "Erase" the dots by drawing black circles over them
    for (x, y) in dots:
        cv2.circle(line_img, (x, y), 15, (0, 0, 0), -1) # Adjust radius '15' as needed
        
    # Now, find the contours of what's left - these are the lines!
    line_contours, _ = cv2.findContours(line_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    return line_contours
# Add this function to analyzer.py

def recreate_kolam(dots, lines, width, height):
    # Create a new blank white canvas
    canvas = np.ones((height, width, 3), dtype="uint8") * 255
    
    # Draw the detected dots on the canvas
    for (x, y) in dots:
        cv2.circle(canvas, (x, y), 7, (0, 0, 0), -1) # Black dots
        
    # Draw the detected lines on the canvas
    cv2.drawContours(canvas, lines, -1, (0, 0, 200), 3) # Blue lines
    
    return canvas
import cv2
import numpy as np

def preprocess_image(image):
    """
    Convert image to grayscale and threshold it to get binary image.
    Returns: binary image, original image
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Threshold the image
    _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV)

    return binary, image
