
from ultralytics import YOLO
import torch

CHECKPOINT = "runs/multi/bdd_laptop/weights/best.pt"

print("Loading trained model...")
yolo = YOLO(CHECKPOINT)
net = yolo.model

print("\nModel class:", type(net).__name__)

layers = net.model

print("\n" + "=" * 90)
print(f"{'INDEX':<8}{'MODULE':<25}{'FROM (f)':<20}{'PARAMETERS':>15}")
print("=" * 90)

total_params = 0

for i, layer in enumerate(layers):
    params = sum(p.numel() for p in layer.parameters())
    total_params += params

    print(
        f"{i:<8}"
        f"{layer.__class__.__name__:<25}"
        f"{str(getattr(layer, 'f', '-')):<20}"
        f"{params:>15,}"
    )

print("=" * 90)
print("Total parameters:", f"{total_params:,}")
print("Total layers:", len(layers))
print("\nCheckpoint inspection completed.")
