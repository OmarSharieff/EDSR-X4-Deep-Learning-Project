
"""Verify consistency between the two saved EDSR checkpoints."""

import torch

best_path = "checkpoints/best_model.pth"
latest_path = "checkpoints/latest_checkpoint.pth"

best = torch.load(
    best_path,
    map_location="cpu",
    weights_only=True
)

latest = torch.load(
    latest_path,
    map_location="cpu",
    weights_only=True
)

# 1. Verify completed training.
assert latest["epoch"] == 100

# 2. Find the epoch with the highest validation PSNR.
history = latest["history"]

best_record = max(
    history,
    key=lambda item: item["val_psnr"]
)

print("Best epoch:", best_record["epoch"])
print("Best validation PSNR:", best_record["val_psnr"])

# 3. Verify the recorded best PSNR.
assert abs(
    best_record["val_psnr"] - latest["best_psnr"]
) < 1e-6

# 4. Compare the two saved best-model state dictionaries.
embedded_best = latest["best_model_state_dict"]

assert best.keys() == embedded_best.keys()

mismatches = []

for key in best:

    if not torch.equal(best[key], embedded_best[key]):
        mismatches.append(key)

assert not mismatches, (
    f"Model weights differ: {mismatches}"
)

print("\nCheckpoint consistency: PASSED")
print("Standalone and embedded best weights are identical.")
print("Training history: 100 epochs")
print("Best epoch: ", best_record["epoch"])
print("\nAll checkpoint consistency checks passed!")
