import os
import json
import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from dataset import build_splits, to_tensors, MODALITY_FILES
from model import MoXGATE

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "moxgate_brca.pt")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    splits, _ = build_splits(val_ratio=0.15, seed=42)
    test_t = to_tensors(splits["test"], device)
    modality_names = checkpoint["modality_names"]
    class_names = checkpoint["class_names"]

    model = MoXGATE(
        checkpoint["input_dims"],
        hidden_dim=checkpoint["hidden_dim"],
        num_heads=checkpoint["num_heads"],
        num_classes=checkpoint["num_classes"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    with torch.no_grad():
        inputs = {name: test_t[name] for name in modality_names}
        logits, info = model(inputs)
        preds = logits.argmax(dim=1).cpu().numpy()
        labels = test_t["label"].cpu().numpy()

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    report = classification_report(labels, preds, target_names=class_names, digits=4)
    cm = confusion_matrix(labels, preds)
    modality_importance = {
        name: float(info["modality_importance"][i]) for i, name in enumerate(modality_names)
    }

    print("test_accuracy", acc)
    print("test_f1_macro", f1)
    print("modality_importance", modality_importance)
    print(report)
    print(cm)

    with open(os.path.join(OUTPUT_DIR, "test_evaluation.json"), "w") as f:
        json.dump(
            {
                "test_accuracy": acc,
                "test_f1_macro": f1,
                "modality_importance": modality_importance,
                "confusion_matrix": cm.tolist(),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
