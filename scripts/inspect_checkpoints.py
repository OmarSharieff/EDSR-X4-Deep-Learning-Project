
"""Inspect saved EDSR checkpoints without printing tensor values."""

from pathlib import Path
import torch

checkpoint_files = [
    "checkpoints/best_model.pth",
    "checkpoints/latest_checkpoint.pth"
]

for filename in checkpoint_files:

    path = Path(filename)

    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("=" * 60)

    if not path.exists():
        print("ERROR: File not found!")
        continue

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    print("File size:", round(path.stat().st_size / (1024**2), 2), "MB")
    print("Checkpoint type:", type(checkpoint).__name__)

    if isinstance(checkpoint, dict):

        print("\nStored information:")

        for key, value in checkpoint.items():

            if isinstance(value, dict):
                print(
                    f"{key}: Dictionary "
                    f"({len(value)} entries)"
                )

                print("  Sample keys:", list(value.keys())[:5])

            elif isinstance(value, list):
                print(f"{key}: List ({len(value)} entries)")

                if value:
                    print("  Last entry:", value[-1])

            elif torch.is_tensor(value):
                print(
                    f"{key}: Tensor "
                    f"shape={tuple(value.shape)}"
                )

            else:
                print(f"{key}: {value}")

    else:
        print("Unexpected checkpoint format.")
