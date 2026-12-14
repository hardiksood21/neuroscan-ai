"""Shared by train.py and app.py, so both prepare images the same way."""
import io
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageOps
from torchvision import models, transforms

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
SIZE = 300
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def load_medical_image(file_obj) -> Image.Image:
    """Loads JPG, PNG, or DICOM (.dcm) files into a PIL Image."""
    name = getattr(file_obj, "name", "").lower()
    if name.endswith(".dcm"):
        try:
            import pydicom
            ds = pydicom.dcmread(file_obj)
            arr = ds.pixel_array.astype(np.float32)
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255.0
            return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
        except ImportError as exc:
            raise RuntimeError("Install 'pydicom' to read .dcm files.") from exc
    return Image.open(file_obj)


def apply_windowing(img: Image.Image, contrast: float = 1.0, brightness: float = 1.0) -> Image.Image:
    """Simulates radiological window width/level adjustments for visual inspection."""
    out = ImageEnhance.Contrast(img).enhance(contrast)
    out = ImageEnhance.Brightness(out).enhance(brightness)
    return out


def crop_brain(img: Image.Image, threshold: int = 15) -> Image.Image:
    """Trim the black border, then pad to a square so the head is not stretched."""
    img = img.convert("L")
    mask = np.asarray(img) > threshold
    if mask.any():
        rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
        img = img.crop((int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1))
    side = max(img.size)
    square = Image.new("L", (side, side), 0)
    square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return square.resize((SIZE, SIZE)).convert("RGB")


to_tensor = transforms.Compose([transforms.ToTensor(), NORMALIZE])


def build_model(pretrained: bool = False) -> nn.Module:
    weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_v2_s(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    return model


def looks_like_mri(img: Image.Image) -> bool:
    """Rough filter only: rejects colour photos and images without a dark background."""
    rgb = np.asarray(img.convert("RGB").resize((128, 128)), dtype=np.float32)
    colour = (rgb.max(2) - rgb.min(2)).mean()
    s = 12
    corners = np.concatenate([rgb[:s, :s], rgb[:s, -s:], rgb[-s:, :s], rgb[-s:, -s:]])
    return bool(colour < 12 and np.median(corners) < 50)


def predict_with_tta(model: nn.Module, image: Image.Image, temperature: float, use_tta: bool = True) -> torch.Tensor:
    """Runs calibrated inference, optionally averaging original + horizontal flip (TTA)."""
    model.eval()
    x_orig = to_tensor(image).unsqueeze(0)
    with torch.no_grad():
        probs_orig = torch.softmax(model(x_orig) / temperature, dim=1)[0]
        if not use_tta:
            return probs_orig
        x_flip = to_tensor(ImageOps.mirror(image)).unsqueeze(0)
        probs_flip = torch.softmax(model(x_flip) / temperature, dim=1)[0]
        return 0.5 * (probs_orig + probs_flip)


def gradcam_plus_plus(model: nn.Module, x: torch.Tensor, class_index: int) -> np.ndarray:
    """Grad-CAM++ heatmap (0 to 1) using second-order gradients for tighter tumour focus."""
    model.eval()
    with torch.no_grad():
        f = model.features(x)
    f = f.requires_grad_(True)
    logits = model.classifier(torch.flatten(model.avgpool(f), 1))
    score = logits[0, class_index]

    (grad,) = torch.autograd.grad(score, f, retain_graph=True)
    grad_2 = grad.pow(2)
    grad_3 = grad.pow(3)

    spatial_sum = f.sum(dim=(2, 3), keepdim=True)
    denom = 2.0 * grad_2 + spatial_sum * grad_3 + 1e-8
    alpha = grad_2 / denom
    weights = (alpha * torch.relu(grad)).sum(dim=(2, 3), keepdim=True)

    cam = torch.relu((weights * f).sum(dim=1, keepdim=True))
    cam = nn.functional.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()