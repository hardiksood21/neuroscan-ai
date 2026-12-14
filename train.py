"""Usage: python train.py            (uses ./dataset)
          python train.py --data PATH"""
import argparse, copy, json, random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from common import CLASSES, build_model, crop_brain, to_tensor

def random_gamma(img):
    gamma = random.uniform(0.7, 1.4)
    return img.point([round(255 * (i / 255) ** gamma) for i in range(256)] * len(img.getbands()))


def random_low_resolution(img):
    if random.random() < 0.3:
        side = random.randint(150, 260)
        return img.resize((side, side)).resize(img.size)
    return img


augment = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=20, translate=(0.08, 0.08), scale=(0.85, 1.15), shear=5),
    transforms.ColorJitter(brightness=0.25, contrast=0.25),
    transforms.Lambda(random_gamma),
    transforms.Lambda(random_low_resolution),
    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
])


def grouped_split(items, hashes, fraction=0.15):
    """Keep look-alike images together, so validation is not full of near-copies of training."""
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(items)):
        for j in np.where((hashes[i + 1:] != hashes[i]).sum(1) <= 6)[0] + i + 1:
            parent[find(int(j))] = find(i)
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault(find(i), []).append(item)

    train, val = [], []
    for label in range(len(CLASSES)):
        own = [g for g in groups.values() if g[0][1] == label]
        random.shuffle(own)
        target, taken = int(fraction * sum(map(len, own))), 0
        for g in own:
            if taken + len(g) <= target:
                val += g
                taken += len(g)
            else:
                train += g
    return train, val


def list_files(root, split):
    items = []
    for label, name in enumerate(CLASSES):
        found = sorted(p for p in (root / split / name).glob("*")
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not found:
            raise SystemExit(f"No images in {root / split / name}")
        items += [(p, label) for p in found]
    return items


def dhash(path):
    a = np.asarray(crop_brain(Image.open(path)).convert("L").resize((17, 16)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


class Scans(Dataset):
    def __init__(self, items, train=False):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = crop_brain(Image.open(path))
        if self.train:
            img = augment(img)
        return to_tensor(img), label


@torch.no_grad()
def get_logits(model, loader, device):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        out.append(model(x.to(device)).cpu())
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset")
    root = Path(parser.parse_args().data)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on", device)

    train_all, test = list_files(root, "Training"), list_files(root, "Testing")
    print("Checking for look-alike images...")
    test_hashes = np.stack([dhash(p) for p, _ in test])
    train_hashes = [dhash(p) for p, _ in train_all]
    keep_idx = [i for i, h in enumerate(train_hashes) if (test_hashes != h).sum(1).min() > 10]
    clean = [train_all[i] for i in keep_idx]
    print(f"Removed {len(train_all) - len(clean)} training images that resemble test images")
    train_items, val_items = grouped_split(clean, np.stack([train_hashes[i] for i in keep_idx]))
    print(len(train_items), "train |", len(val_items), "validation |", len(test), "test")

    train_dl = DataLoader(Scans(train_items, train=True), batch_size=24, shuffle=True, num_workers=2)
    val_dl = DataLoader(Scans(val_items), batch_size=64, num_workers=2)
    test_dl = DataLoader(Scans(test), batch_size=64, num_workers=2)

    model = build_model(pretrained=True).to(device)
    loss_fn = nn.CrossEntropyLoss()
    # mistakes on glioma and meningioma cost more during training
    train_loss = nn.CrossEntropyLoss(weight=torch.tensor([1.5, 1.25, 1.0, 1.0], device=device),
                                     label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best_loss, best_state = float("inf"), None

    for stage, epochs, lr in [("last layer", 2, 1e-3), ("fine-tune", 15, 1e-4)]:
        full = stage == "fine-tune"
        for p in model.parameters():
            p.requires_grad = full
        for p in model.classifier.parameters():
            p.requires_grad = True
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=lr, weight_decay=1e-2)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for epoch in range(epochs):
            model.train(full)                  # batch-norm stays frozen in stage 1
            for x, y in train_dl:
                opt.zero_grad()
                with torch.autocast(device_type=device, enabled=device == "cuda"):
                    loss = train_loss(model(x.to(device)), y.to(device))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            schedule.step()
            logits, ys = get_logits(model, val_dl, device)
            val_loss = loss_fn(logits, ys).item()
            val_acc = (logits.argmax(1) == ys).float().mean().item()
            print(f"{stage} {epoch + 1}/{epochs}: val loss {val_loss:.4f}, val accuracy {val_acc:.4f}")
            if val_loss < best_loss:
                best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)

    # Make the confidence numbers more realistic (temperature scaling on validation data)
    logits, ys = get_logits(model, val_dl, device)
    temps = np.linspace(0.5, 5.0, 91)
    temperature = float(min(temps, key=lambda t: loss_fn(logits / t, ys).item()))

    # Below this confidence the app says "not sure"
    conf, pred = torch.softmax(logits / temperature, 1).max(1)
    threshold = 0.95
    for t in np.arange(0.70, 0.96, 0.01):
        keep = conf >= t
        if keep.any() and (pred[keep] == ys[keep]).float().mean() >= 0.99:
            threshold = float(t)
            break

    logits, ys = get_logits(model, test_dl, device)
    conf, pred = torch.softmax(logits / temperature, 1).max(1)
    keep = conf >= threshold
    print(classification_report(ys, pred, target_names=CLASSES, digits=3))
    print(confusion_matrix(ys, pred))
    metrics = {
        "test_accuracy": (pred == ys).float().mean().item(),
        "answered_fraction": keep.float().mean().item(),
        "accuracy_when_answered": (pred[keep] == ys[keep]).float().mean().item() if keep.any() else None,
    }
    for label, name in enumerate(CLASSES):
        metrics[f"recall_{name}"] = (pred[ys == label] == label).float().mean().item()
    no_tumour = CLASSES.index("notumor")
    metrics["tumours_called_no_tumour"] = (pred[ys != no_tumour] == no_tumour).float().mean().item()
    print(metrics)
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    torch.save({"state_dict": {k: (v.half() if v.is_floating_point() else v).cpu()
                               for k, v in model.state_dict().items()},   # half size for GitHub
                "temperature": temperature, "threshold": threshold}, "model.pt")
    print("Saved model.pt and metrics.json")


if __name__ == "__main__":
    main()
