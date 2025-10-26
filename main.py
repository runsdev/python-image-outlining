import cv2
import numpy as np
from pathlib import Path


def image_to_outline_sketch(input_path, output_path, blur_kernel_size=5, canny_threshold1=50, canny_threshold2=150):
    """
    Convert an image to outline sketch style using edge detection.
    
    Parameters:
    -----------
    input_path : str
        Path to the input image
    output_path : str
        Path to save the output sketch image
    blur_kernel_size : int, optional
        Kernel size for Gaussian blur (must be odd). Default is 5.
    canny_threshold1 : int, optional
        First threshold for Canny edge detection. Default is 50.
    canny_threshold2 : int, optional
        Second threshold for Canny edge detection. Default is 150.
    
    Returns:
    --------
    numpy.ndarray
        The sketch-style image
    """
    # Read the image
    image = cv2.imread(str(input_path))
    
    if image is None:
        raise ValueError(f"Could not read image from {input_path}")
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (blur_kernel_size, blur_kernel_size), 0)
    
    # Apply Canny edge detection
    edges = cv2.Canny(blurred, canny_threshold1, canny_threshold2)
    
    # Invert the edges to get white background with black outlines
    sketch = cv2.bitwise_not(edges)
    
    # Save the result
    cv2.imwrite(str(output_path), sketch)
    
    print(f"Sketch saved to: {output_path}")
    
    return sketch


def image_to_pencil_sketch(input_path, output_path, sigma_s=60, sigma_r=0.07):
    """
    Convert an image to pencil sketch style using domain transform filter.
    
    Parameters:
    -----------
    input_path : str
        Path to the input image
    output_path : str
        Path to save the output sketch image
    sigma_s : int, optional
        Range between 0 to 200. Default is 60.
    sigma_r : float, optional
        Range between 0 to 1. Default is 0.07.
    
    Returns:
    --------
    numpy.ndarray
        The pencil sketch-style image
    """
    # Read the image
    image = cv2.imread(str(input_path))
    
    if image is None:
        raise ValueError(f"Could not read image from {input_path}")
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply pencil sketch effect
    sketch_gray, sketch_color = cv2.pencilSketch(image, sigma_s=sigma_s, sigma_r=sigma_r, shade_factor=0.05)
    
    # Save the result
    cv2.imwrite(str(output_path), sketch_gray)
    
    print(f"Pencil sketch saved to: {output_path}")
    
    return sketch_gray


def advanced_outline_sketch(input_path, output_path, detail_level='medium'):
    """
    Advanced outline sketch with multiple edge detection techniques combined.
    
    Parameters:
    -----------
    input_path : str
        Path to the input image
    output_path : str
        Path to save the output sketch image
    detail_level : str, optional
        Detail level: 'low', 'medium', or 'high'. Default is 'medium'.
    
    Returns:
    --------
    numpy.ndarray
        The advanced sketch-style image
    """
    # Read the image
    image = cv2.imread(str(input_path))
    
    if image is None:
        raise ValueError(f"Could not read image from {input_path}")
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Set parameters based on detail level
    if detail_level == 'low':
        blur_size = 7
        threshold1, threshold2 = 100, 200
    elif detail_level == 'high':
        blur_size = 3
        threshold1, threshold2 = 30, 100
    else:  # medium
        blur_size = 5
        threshold1, threshold2 = 50, 150
    
    # Apply bilateral filter to preserve edges while smoothing
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Apply adaptive thresholding for better detail preservation
    adaptive_thresh = cv2.adaptiveThreshold(
        filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    
    # Apply Canny edge detection
    edges = cv2.Canny(blurred, threshold1, threshold2)
    
    # Combine edges with adaptive threshold for better sketch effect
    combined = cv2.bitwise_and(adaptive_thresh, cv2.bitwise_not(edges))
    
    # Save the result
    cv2.imwrite(str(output_path), combined)
    
    print(f"Advanced sketch saved to: {output_path}")
    
    return combined


def main():
    """
    Main function to demonstrate the sketch conversion.
    """
    # Example usage
    input_image = "input.jpg"  # Replace with your image path
    
    # Check if input file exists
    if not Path(input_image).exists():
        print(f"Error: Input file '{input_image}' not found.")
        print("Please place an image named 'input.jpg' in the current directory,")
        print("or modify the 'input_image' variable in the script.")
        return
    
    # Create output directory if it doesn't exist
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    print("Converting image to outline sketch styles...")
    print("-" * 50)
    
    # Method 1: Simple edge detection outline
    print("\n1. Creating edge detection outline...")
    image_to_outline_sketch(
        input_image, 
        output_dir / "sketch_edges.jpg",
        blur_kernel_size=5,
        canny_threshold1=50,
        canny_threshold2=150
    )
    
    # Method 2: Pencil sketch
    print("\n2. Creating pencil sketch...")
    image_to_pencil_sketch(
        input_image,
        output_dir / "sketch_pencil.jpg",
        sigma_s=60,
        sigma_r=0.07
    )
    
    # Method 3: Advanced outline (low detail)
    print("\n3. Creating advanced sketch (low detail)...")
    advanced_outline_sketch(
        input_image,
        output_dir / "sketch_advanced_low.jpg",
        detail_level='low'
    )
    
    # Method 4: Advanced outline (medium detail)
    print("\n4. Creating advanced sketch (medium detail)...")
    advanced_outline_sketch(
        input_image,
        output_dir / "sketch_advanced_medium.jpg",
        detail_level='medium'
    )
    
    # Method 5: Advanced outline (high detail)
    print("\n5. Creating advanced sketch (high detail)...")
    advanced_outline_sketch(
        input_image,
        output_dir / "sketch_advanced_high.jpg",
        detail_level='high'
    )
    
    print("\n" + "-" * 50)
    print("All sketches created successfully!")
    print(f"Check the '{output_dir}' folder for results.")


if __name__ == "__main__":
    main()
