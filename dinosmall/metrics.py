"""Evaluation metrics: Jaccard, box IoU / CorLoc, weighted k-NN, linear probe."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def jaccard(pred, gt, ignore=None):
    """IoU of two boolean masks; pixels where `ignore` is True are left out."""
    pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    if ignore is not None:
        valid = ~np.asarray(ignore, dtype=bool)
        pred, gt = pred[valid], gt[valid]
    union = np.logical_or(pred, gt).sum()
    return 1.0 if union == 0 else float(np.logical_and(pred, gt).sum() / union)


def box_iou(box, boxes):
    """IoU between one box [4] and boxes [M, 4], all as x1, y1, x2, y2."""
    box, boxes = np.asarray(box, dtype=np.float64), np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    w = (np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])).clip(min=0)
    h = (np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])).clip(min=0)
    inter = w * h
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-16)


def corloc_hit(pred_box, gt_boxes, threshold=0.5):
    """CorLoc counts an image as correct if the predicted box has IoU >= 0.5 with any GT box."""
    return bool((box_iou(pred_box, gt_boxes) >= threshold).any())


@torch.no_grad()
def knn_classify(train_feats, train_labels, test_feats, num_classes, k=20, temperature=0.07, chunk=512):
    """Weighted k-NN on cosine similarity, as in DINO's eval_knn.py. Returns predicted labels."""
    train_feats, test_feats = F.normalize(train_feats, dim=1), F.normalize(test_feats, dim=1)
    k = min(k, len(train_feats))
    preds = []
    for start in range(0, len(test_feats), chunk):
        sim = test_feats[start:start + chunk] @ train_feats.T
        top_sim, top_idx = sim.topk(k, dim=1)
        votes = torch.zeros(len(sim), num_classes, device=sim.device)
        votes.scatter_add_(1, train_labels[top_idx], (top_sim / temperature).exp())
        preds.append(votes.argmax(dim=1))
    return torch.cat(preds)


def linear_probe(train_feats, train_labels, val_feats, val_labels, num_classes,
                 epochs=100, lr=1e-3, batch_size=256, seed=0):
    """Train a linear classifier on frozen features; return validation top-1 accuracy.

    shortcut: features are extracted once without augmentation (DINO re-augments every epoch);
    upgrade only if linear accuracy becomes a headline number.
    """
    torch.manual_seed(seed)
    device = train_feats.device
    model = nn.Sequential(nn.BatchNorm1d(train_feats.shape[1], affine=False),
                          nn.Linear(train_feats.shape[1], num_classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    n = len(train_feats)
    batch_size = min(batch_size, n)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(n, device=device)
        for start in range(0, n - batch_size + 1, batch_size):  # full batches only (BatchNorm)
            idx = order[start:start + batch_size]
            loss = F.cross_entropy(model(train_feats[idx]), train_labels[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        return (model(val_feats).argmax(1) == val_labels).float().mean().item()


@torch.no_grad()
def extract_features(backbone, loader, device):
    """[CLS] features and labels for a whole dataset."""
    backbone.eval()
    feats, labels = [], []
    for images, targets in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = backbone(images.to(device, non_blocking=True))
        feats.append(out.float())
        labels.append(torch.as_tensor(targets, device=device))
    return torch.cat(feats), torch.cat(labels)
