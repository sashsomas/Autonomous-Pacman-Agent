import os
import numpy as np
from PIL import Image
from tqdm import tqdm

# --------------------------
# CONFIGURATION
# --------------------------
GRID_SIZE = 32
NUM_SAMPLES = 12000   # ~96 MB dataset
OUTPUT_DIR = "game_of_life_dataset"

# Create folders
os.makedirs(f"{OUTPUT_DIR}/state_t", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/state_tp1", exist_ok=True)


# --------------------------
# GAME OF LIFE UPDATE RULE
# --------------------------
def conway_step(grid):
    """Compute the next Game of Life state."""
    padded = np.pad(grid, 1, mode='constant')
    next_grid = np.zeros_like(grid)
    
    for i in range(1, GRID_SIZE+1):
        for j in range(1, GRID_SIZE+1):
            # Count neighbors
            neighbors = padded[i-1:i+2, j-1:j+2].sum() - padded[i, j]
            
            # Apply rules
            if padded[i, j] == 1:
                next_grid[i-1, j-1] = 1 if neighbors in (2, 3) else 0
            else:
                next_grid[i-1, j-1] = 1 if neighbors == 3 else 0
                
    return next_grid


# --------------------------
# HELPER: GRID → RGBA IMAGE
# --------------------------
def grid_to_rgba(grid):
    """Convert 0/1 grid to 32×32 RGBA image (each pixel = 4 bytes)."""
    img = np.zeros((GRID_SIZE, GRID_SIZE, 4), dtype=np.uint8)
    img[..., 0] = grid * 255  # Red channel
    img[..., 3] = 255         # Full alpha
    return img


# --------------------------
# MAIN DATASET GENERATION
# --------------------------
state_t_list = []
state_tp1_list = []

print("Generating dataset...")

for i in tqdm(range(NUM_SAMPLES)):

    # Random initial grid (20% alive)
    grid_t = (np.random.rand(GRID_SIZE, GRID_SIZE) > 0.8).astype(np.uint8)
    grid_tp1 = conway_step(grid_t)

    # Save numpy versions
    state_t_list.append(grid_t)
    state_tp1_list.append(grid_tp1)

    # Convert to image format
    img_t = Image.fromarray(grid_to_rgba(grid_t), mode="RGBA")
    img_tp1 = Image.fromarray(grid_to_rgba(grid_tp1), mode="RGBA")

    # Save PNG images
    img_t.save(f"{OUTPUT_DIR}/state_t/{i}.png")
    img_tp1.save(f"{OUTPUT_DIR}/state_tp1/{i}.png")


# --------------------------
# SAVE AS NPZ FORMAT
# --------------------------
print("Saving NPZ dataset...")
np.savez_compressed(
    f"{OUTPUT_DIR}/dataset.npz",
    state_t=np.array(state_t_list, dtype=np.uint8),
    state_tp1=np.array(state_tp1_list, dtype=np.uint8)
)

print("Done!")

def folder_size(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total

size_bytes = folder_size("game_of_life_dataset")
size_mb = size_bytes / (1024 * 1024)

print(f"Total Dataset Size: {size_mb:.2f} MB") 