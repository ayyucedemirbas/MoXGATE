import os
import json
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from dataset import build_splits, to_tensors, MODALITY_FILES, CLASS_NAMES
from model import MoXGATE, FocalLoss

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def compute_class_alpha(labels, num_classes):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    inv = 1.0 / counts
    alpha = inv / inv.sum() * num_classes
    return torch.tensor(alpha, dtype=torch.float32)


def evaluate(model, criterion, tensors, modality_names):
    model.eval()
    with torch.no_grad():
        inputs = {name: tensors[name] for name in modality_names}
        logits, info = model(inputs)
        loss = criterion(logits, tensors["label"])
        preds = logits.argmax(dim=1).cpu().numpy()
        labels = tensors["label"].cpu().numpy()
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    return loss.item(), acc, f1, preds, labels, info


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    splits, _ = build_splits(val_ratio=0.15, seed=42)
    modality_names = list(MODALITY_FILES.keys())

    train_t = to_tensors(splits["train"], device)
    val_t = to_tensors(splits["val"], device)
    test_t = to_tensors(splits["test"], device)

    input_dims = {name: train_t[name].shape[1] for name in modality_names}
    num_classes = len(CLASS_NAMES)
    hidden_dim = 128
    num_heads = 8

    model = MoXGATE(input_dims, hidden_dim=hidden_dim, num_heads=num_heads, num_classes=num_classes, dropout=0.3).to(device)
    alpha = compute_class_alpha(splits["train"]["label"], num_classes)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=10)

    best_f1 = -1.0
    best_state = None
    patience = 40
    wait = 0
    history = []
    max_epochs = 300

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        inputs = {name: train_t[name] for name in modality_names}
        logits, _ = model(inputs)
        loss = criterion(logits, train_t["label"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        train_acc = (logits.argmax(dim=1) == train_t["label"]).float().mean().item()
        val_loss, val_acc, val_f1, _, _, _ = evaluate(model, criterion, val_t, modality_names)
        scheduler.step(val_f1)

        history.append(
            {
                "epoch": epoch,
                "train_loss": loss.item(),
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_f1": val_f1,
            }
        )
        print(
            f"epoch {epoch:03d} train_loss {loss.item():.4f} train_acc {train_acc:.4f} "
            f"val_loss {val_loss:.4f} val_acc {val_acc:.4f} val_f1 {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"early stopping at epoch {epoch}, best val_f1 {best_f1:.4f}")
                break

    model.load_state_dict(best_state)

    test_loss, test_acc, test_f1, preds, labels, info = evaluate(model, criterion, test_t, modality_names)
    report = classification_report(labels, preds, target_names=CLASS_NAMES, digits=4)
    cm = confusion_matrix(labels, preds)
    modality_importance = {
        name: float(info["modality_importance"][i]) for i, name in enumerate(modality_names)
    }

    print("test_loss", test_loss)
    print("test_acc", test_acc)
    print("test_f1_macro", test_f1)
    print("modality_importance", modality_importance)
    print(report)
    print(cm)

    torch.save(
        {
            "model_state": model.state_dict(),
            "input_dims": input_dims,
            "hidden_dim": hidden_dim,
            "num_heads": num_heads,
            "num_classes": num_classes,
            "class_names": CLASS_NAMES,
            "modality_names": modality_names,
        },
        os.path.join(OUTPUT_DIR, "moxgate_brca.pt"),
    )

    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(
            {
                "test_accuracy": test_acc,
                "test_f1_macro": test_f1,
                "test_loss": test_loss,
                "modality_importance": modality_importance,
                "confusion_matrix": cm.tolist(),
                "history": history,
            },
            f,
            indent=2,
        )

    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(report)


if __name__ == "__main__":
    main()
