"""Usage: python train.py --model layoutlmv3   (ya distilbert). Colab GPU par chalao."""
import argparse, json
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, f1_score
from common import LABELS, L2I, load, encode

def parse(example):
    """CORD ke ground truth se words, boxes, labels nikaalo."""
    words, boxes, labels = [], [], []
    for line in json.loads(example["ground_truth"])["valid_line"]:
        for w in line["words"]:
            q = w["quad"]
            xs = [q[f"x{i}"] for i in range(1, 5)]
            ys = [q[f"y{i}"] for i in range(1, 5)]
            words.append(w["text"])
            boxes.append([min(xs), min(ys), max(xs), max(ys)])
            labels.append(L2I.get(line["category"], 0))
    return example["image"].convert("RGB"), words, boxes, labels

def build(split, kind, proc):
    data = []
    for ex in split:
        enc = encode(kind, proc, *parse(ex))
        data.append({k: v[0] for k, v in enc.items()})
    return data

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    true, pred = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        y = batch.pop("labels")
        p = model(**batch).logits.argmax(-1)[:, :y.shape[1]]
        mask = y != -100
        true += y[mask].tolist()
        pred += p[mask].tolist()
    ids = list(range(1, len(LABELS)))  # "O" ko score mein mat gino
    f1 = f1_score(true, pred, labels=ids, average="micro", zero_division=0)
    report = classification_report(true, pred, labels=ids,
                                   target_names=LABELS[1:], zero_division=0)
    return f1, report

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["layoutlmv3", "distilbert"], default="layoutlmv3")
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = load_dataset("naver-clova-ix/cord-v2")
    proc, model = load(args.model)
    model.to(device)
    train = DataLoader(build(ds["train"], args.model, proc), batch_size=4, shuffle=True)
    val = DataLoader(build(ds["validation"], args.model, proc), batch_size=4)
    test = DataLoader(build(ds["test"], args.model, proc), batch_size=4)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)

    best = -1.0
    out = f"models/{args.model}"
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for batch in train:
            loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            total += loss.item()
        f1, _ = evaluate(model, val, device)
        print(f"epoch {epoch+1}: loss={total/len(train):.4f} val_f1={f1:.4f}")
        if f1 > best:
            best = f1
            model.save_pretrained(out)
            proc.save_pretrained(out)

    _, model = load(args.model, out)
    f1, report = evaluate(model.to(device), test, device)
    print(f"\nTEST word-level F1: {f1:.4f}\n{report}")
