import time
from pathlib import Path
import cv2
import numpy as np
import cupy as cp
import cupyx.scipy.ndimage as ndi
from tqdm import tqdm

DATA_DIR = Path("data")
RESULTS_DIR = Path("results\GPU")
RESULTS_DIR.mkdir(exist_ok=True)

# ---------- GPU Image Ops ----------
def grayscale(img: cp.ndarray) -> cp.ndarray:
    """Convert RGB image to grayscale (GPU)."""
    r = img[:, :, 2]
    g = img[:, :, 1]
    b = img[:, :, 0]
    return 0.299 * r + 0.587 * g + 0.114 * b

def gaussian_blur(img: cp.ndarray, sigma: float = 1.0) -> cp.ndarray:
    """Gaussian blur on GPU."""
    return ndi.gaussian_filter(img, sigma=sigma)

def sobel_edges(img: cp.ndarray) -> cp.ndarray:
    """Sobel edge detection on GPU."""
    Kx = cp.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=cp.float32)
    Ky = cp.array([[1, 2, 1],
                   [0, 0, 0],
                   [-1, -2, -1]], dtype=cp.float32)

    Gx = ndi.convolve(img, Kx, mode='reflect')
    Gy = ndi.convolve(img, Ky, mode='reflect')

    return cp.sqrt(Gx ** 2 + Gy ** 2)

# ---------- Pipeline ----------
def process_batch_gpu(imgs_gpu: list[cp.ndarray]) -> list[cp.ndarray]:
    results = []
    for img in tqdm(imgs_gpu, desc="Processing images (GPU batch)"):
        gray = grayscale(img)
        blurred = gaussian_blur(gray, sigma=1.0)
        edges = sobel_edges(blurred)
        results.append(edges)
    return results
# ---------- Main ----------
def main():
    # Load all images to CPU first
    start = time.perf_counter()
    image_files = [p for p in DATA_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    if not image_files:
        print(f"No images found in {DATA_DIR}.")
        return

    imgs_cpu = []
    for p in image_files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        imgs_cpu.append(img.astype(np.float32) / 255.0)

    # Transfer all to GPU in one go
    imgs_gpu = [cp.asarray(img) for img in imgs_cpu]

    cp.cuda.Device().synchronize()

    
    # Process all on GPU without returning to CPU
    results_gpu = process_batch_gpu(imgs_gpu)

    cp.cuda.Device().synchronize()
    end = time.perf_counter()
    # Transfer results back to CPU for saving
    for path, edges_gpu in zip(image_files, results_gpu):
        edges_gpu = (edges_gpu / edges_gpu.max()) * 255
        edges_cpu = cp.asnumpy(edges_gpu.astype(cp.uint8))
        save_path = RESULTS_DIR / f"{path.stem}_edges_gpu.png"
        cv2.imwrite(str(save_path), edges_cpu)

    print(f"Processed {len(image_files)} images in {end - start:.2f} seconds on GPU.")

if __name__ == "__main__":
    main()
