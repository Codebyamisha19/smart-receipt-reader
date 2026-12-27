"""Shared code: labels aur model input banana (train aur inference dono use karte hain)."""
import torch
from transformers import AutoProcessor, AutoTokenizer, AutoModelForTokenClassification

LABELS = ["O", "menu.nm", "menu.cnt", "menu.price",
          "sub_total.subtotal_price", "sub_total.tax_price", "total.total_price"]
L2I = {name: i for i, name in enumerate(LABELS)}
BASE = {"layoutlmv3": "microsoft/layoutlmv3-base",   # text + layout + image
        "distilbert": "distilbert-base-uncased"}     # sirf text (baseline)

def load(kind, path=None):
    src = path or BASE[kind]
    if kind == "layoutlmv3":
        proc = AutoProcessor.from_pretrained(src, apply_ocr=False)
    else:
        proc = AutoTokenizer.from_pretrained(src)
    model = AutoModelForTokenClassification.from_pretrained(
        src, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=L2I)
    return proc, model

def norm_box(box, w, h):
    """Pixel box ko 0-1000 scale mein badlo (LayoutLM ko yahi chahiye)."""
    x0, y0, x1, y1 = box
    scaled = [1000 * x0 / w, 1000 * y0 / h, 1000 * x1 / w, 1000 * y1 / h]
    return [int(min(1000, max(0, v))) for v in scaled]

def encode(kind, proc, image, words, boxes, labels=None):
    opts = dict(truncation=True, padding="max_length", max_length=512, return_tensors="pt")
    if kind == "layoutlmv3":
        nb = [norm_box(b, *image.size) for b in boxes]
        return proc(image, words, boxes=nb, word_labels=labels, **opts)
    enc = proc(words, is_split_into_words=True, **opts)
    if labels is not None:
        prev, target = None, []
        for wid in enc.word_ids(0):
            # har word ke sirf pehle token par label, baaki -100 (ignore)
            target.append(-100 if wid is None or wid == prev else labels[wid])
            prev = wid
        enc["labels"] = torch.tensor([target])
    return enc
