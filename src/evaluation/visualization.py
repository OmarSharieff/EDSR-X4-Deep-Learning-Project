"""Save aligned full-image and zoomed-patch comparisons."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


def save_image(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = (image[0].detach().cpu().clamp(0, 1) * 255).round().byte()
    Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(path)


def save_comparison(images, path, patch_size=128, xy=None):
    """images maps labels to tensors of the same HR dimensions."""
    first = next(iter(images.values()))
    h, w = first.shape[-2:]
    size = min(patch_size, h, w)
    x, y = xy if xy is not None else ((w-size)//2, (h-size)//2)
    if not (0 <= x <= w-size and 0 <= y <= h-size):
        raise ValueError('Patch coordinates outside the image.')
    fig, axes = plt.subplots(2, len(images), figsize=(4*len(images), 7), squeeze=False)
    for i, (name, tensor) in enumerate(images.items()):
        if tensor.shape != first.shape:
            raise ValueError('Comparison images must have matching shapes.')
        image = tensor[0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
        axes[0, i].imshow(image)
        axes[0, i].add_patch(plt.Rectangle((x, y), size, size, fill=False, edgecolor='red', linewidth=1.5))
        axes[0, i].set_title(name)
        axes[1, i].imshow(image[y:y+size, x:x+size], interpolation='nearest')
        axes[1, i].set_title(f'Patch ({x}, {y})')
    for ax in axes.flat:
        ax.axis('off')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
