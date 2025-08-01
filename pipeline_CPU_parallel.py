import os
import time
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

# Input/Output folders
DATA_DIR = Path("data")
RESULTS_DIR = Path("results\CPU_parallel")
RESULTS_DIR.mkdir(exist_ok=True)

def load_image(path: Path) -> np.ndarray:
    """Load image as a NumPy array (OpenCV reads in BGR format)."""
    return cv2.imread(str(path))

def save_image(img: np.ndarray, path: Path):
    """Save NumPy array image to file."""
    cv2.imwrite(str(path), img)

def grayscale(img: np.ndarray) -> np.ndarray:
    """Convert to grayscale."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def blur(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Apply Gaussian blur."""
    return cv2.GaussianBlur(img, (ksize, ksize), 0)

def edge_detect(img: np.ndarray) -> np.ndarray:
    """Sobel edge detection on CPU."""
    gray = img.astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx**2 + gy**2)
    magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)
    return magnitude


def process_image(path_str: str):
    """Process a single image (run in a separate process)."""
    path = Path(path_str)
    img = load_image(path)
    if img is None:
        return f"Warning: Failed to load {path}"
    
    gray = grayscale(img)
    blurred = blur(gray)
    edges = edge_detect(blurred)

    save_path = RESULTS_DIR / f"{path.stem}_edges.png"
    save_image(edges, save_path)

    return f"Processed {path.name}"

def main():
    start = time.perf_counter()
    image_files = [p for p in DATA_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    if not image_files:
        print(f"No images found in {DATA_DIR}. Please add some sample images.")
        return

    # Use all available CPU cores
    with ProcessPoolExecutor() as executor:
        list(tqdm(
            executor.map(process_image, map(str, image_files)),
            total=len(image_files),
            desc="Processing images (CPU multi-core)"
        ))

    end = time.perf_counter()
    print(f"Processed {len(image_files)} images in {end - start:.2f} seconds.")

if __name__ == "__main__":
    main()
