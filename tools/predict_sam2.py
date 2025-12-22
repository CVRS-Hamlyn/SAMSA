import cv2
import numpy as np
import PIL.Image
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
import os
import sys
sys.path.insert(1, os.path.join(sys.path[0], '..'))
from models import Sam2

# Global variables to store click coordinates
points = []
labels = []

def mouse_callback(event, x, y, flags, param):
    """Handle mouse events for selecting points"""
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        labels.append(1)
        print(f"Added point at coordinates: ({x}, {y})")

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Interactive SAM segmentation')
    parser.add_argument('--image_path', type=str, help='Path to input image', default="/home/tay/Documents/datasets/npj_database/collated/020-01/psuedo_rgb.png")
    args = parser.parse_args()

    # Read the image
    image_path = Path(args.image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found at {image_path}")

    # Read image with OpenCV and convert to RGB
    cv_image = cv2.imread(str(image_path))
    if cv_image is None:
        raise ValueError(f"Failed to load image at {image_path}")
    
    rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)

    # Create window and set mouse callback
    window_name = "Select points (left click) | Press 'q' to process"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    # Display image and wait for interaction
    while True:
        display_image = cv_image.copy()
        
        # Draw points
        for point in points:
            cv2.circle(display_image, (int(point[0]), int(point[1])), 3, (0, 255, 0), -1)

        cv2.imshow(window_name, display_image)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break

    cv2.destroyAllWindows()

    if not points:
        print("No points selected. Exiting...")
        return

    # Convert points and labels to numpy arrays
    points_array = np.array(points)
    labels_array = np.array(labels)

    # Convert to PIL Image
    pil_image = PIL.Image.fromarray(rgb_image)

    # Initialize model and generate mask
    model = Sam2()
    norm_logits = model(pil_image, points_array, labels_array)

    # Visualize the result using matplotlib
    plt.figure(figsize=(15, 5))
    
    # Original image
    plt.subplot(1, 2, 1)
    plt.imshow(rgb_image)
    plt.scatter(points_array[:, 0], points_array[:, 1], c='red', marker='x')
    plt.title('Input Image with Selected Points')
    
    # Segmentation mask
    plt.subplot(1, 2, 2)
    plt.imshow(norm_logits, cmap='viridis')
    plt.colorbar()
    plt.title('Segmentation Mask (Normalized Logits)')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()