"""
Compute the CIFAR-10 features used in Section 6.2.

All 60,000 CIFAR-10 images (train + test) are passed through an
ImageNet-pretrained ResNet-18; the 512-dimensional output of the average
pooling layer is kept.  The 50 coordinates with the largest standard
deviation are then selected.

Writes (into --out, default data/cifar):
    CIFAR_embeddings.csv      all 512 features
    CIFAR_embeddings_50.csv   the 50 selected features  (used by run_cifar.py)
    CIFAR_labels.csv          class labels 0-9

Requires torch and torchvision (not needed for anything else in this
repository).  CIFAR-10 is downloaded to --data-root on first use.

Ported from ``RHKS_label_shift/stage_3/make_data.ipynb``.

Usage (from the repository root):
    python -m experiments.cifar.make_embeddings
"""

import argparse
import os

import numpy as np
import pandas as pd


def resnet18_embeddings(data_root, batch_size=128, device="cpu"):
    import torch
    import torchvision.models as models
    from torch.utils.data import ConcatDataset, DataLoader
    from torchvision import transforms
    from torchvision.datasets import CIFAR10

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))])
    data = ConcatDataset([
        CIFAR10(root=data_root, train=True, download=True, transform=transform),
        CIFAR10(root=data_root, train=False, download=True, transform=transform)])
    loader = DataLoader(data, batch_size=batch_size, shuffle=False)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).eval().to(device)
    captured = []
    hook = model.avgpool.register_forward_hook(
        lambda m, i, o: captured.append(o.squeeze().detach().cpu()))

    feats, labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            model(imgs.to(device))
            feats.append(torch.cat(captured, dim=0))
            captured.clear()
            labels.append(lbls)
    hook.remove()
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


def top_sd_columns(X, k=50):
    """Keep the k columns with the largest standard deviation (in original order)."""
    sd = np.std(X, axis=0)
    return X[:, sd > np.sort(sd)[::-1][k]]


def main():
    p = argparse.ArgumentParser(description="Compute CIFAR-10 ResNet-18 features.")
    p.add_argument("--out", default=os.path.join("data", "cifar"))
    p.add_argument("--data-root", default=os.path.join("data", "cifar", "raw"))
    p.add_argument("--k", type=int, default=50)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    X, y = resnet18_embeddings(a.data_root)
    pd.DataFrame(X).to_csv(os.path.join(a.out, "CIFAR_embeddings.csv"))
    pd.DataFrame(y.reshape(-1, 1)).to_csv(os.path.join(a.out, "CIFAR_labels.csv"))
    pd.DataFrame(top_sd_columns(X, a.k)).to_csv(
        os.path.join(a.out, f"CIFAR_embeddings_{a.k}.csv"))
    print("wrote features to", a.out)


if __name__ == "__main__":
    main()
