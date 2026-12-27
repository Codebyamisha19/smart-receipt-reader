"""Image -> OpenCV -> OCR -> LayoutLMv3 -> structured data."""
import re
import cv2, easyocr, torch
import numpy as np
from PIL import Image
from common import LABELS, load, encode

class ReceiptReader:
    def __init__(self, path="models/layoutlmv3"):
        self.ocr = easyocr.Reader(["en"])
        self.proc, self.model = load("layoutlmv3", path)
        self.model.eval()

    def read_words(self, image):
        gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        gray = cv2.createCLAHE(clipLimit=2.0).apply(gray)  # contrast sudharo
        words, boxes = [], []
        for quad, text, _ in self.ocr.readtext(gray):
            xs, ys = [p[0] for p in quad], [p[1] for p in quad]
            x, width = min(xs), max(xs) - min(xs)
            # OCR phrase deta hai, model words par train hua hai: phrase todo
            pos = 0
            for part in text.split():
                start = text.index(part, pos)
                pos = start + len(part)
                words.append(part)
                boxes.append([x + width * start / len(text), min(ys),
                              x + width * pos / len(text), max(ys)])
        return words, boxes

    @torch.no_grad()
    def __call__(self, image):
        image = image.convert("RGB")
        words, boxes = self.read_words(image)
        if not words:
            return {"items": [], "summary": {}, "date": None, "warning": "No text found"}
        enc = encode("layoutlmv3", self.proc, image, words, boxes)
        preds = self.model(**enc).logits.argmax(-1)[0].tolist()
        labels = {}
        for i, wid in enumerate(enc.word_ids(0)):
            if wid is not None and wid not in labels:
                labels[wid] = LABELS[preds[i]]
        return structure(words, boxes, labels)

def to_number(text):
    """Receipt amount -> float. '1,250.50' -> 1250.5, '25.000' -> 25000."""
    s = re.sub(r"[^\d.,]", "", text or "").strip(".,")
    if not s:
        return None
    m = re.fullmatch(r"(.*?)[.,](\d{1,2})", s)
    whole, dec = (m.group(1), m.group(2)) if m else (s, "0")
    return float((re.sub(r"[.,]", "", whole) or "0") + "." + dec)

def structure(words, boxes, labels):
    # same height wale words ko ek row maano
    rows = []
    for i in sorted(range(len(words)), key=lambda i: boxes[i][1] + boxes[i][3]):
        cy = (boxes[i][1] + boxes[i][3]) / 2
        h = boxes[i][3] - boxes[i][1]
        if rows and abs(cy - rows[-1][0]) < h * 0.6:
            rows[-1][1].append(i)
        else:
            rows.append([cy, [i]])
    items, summary = [], {}
    for _, idx in rows:
        fields = {}
        for i in sorted(idx, key=lambda i: boxes[i][0]):
            lab = labels.get(i, "O")
            if lab != "O":
                fields.setdefault(lab, []).append(words[i])
        fields = {k: " ".join(v) for k, v in fields.items()}
        price = to_number(fields.get("menu.price"))
        if price is not None:  # bina price wali lines (header) item nahi hain
            qty = fields.get("menu.cnt", "")
            line = " ".join(words[i] for i in sorted(idx, key=lambda i: boxes[i][0]))
            amounts = re.findall(r"\d[\d,]* ?[.,] ?\d{2}(?!\d)", line)
            if not qty and len(amounts) >= 2:  # qty = amount / rate
                rate, amount = to_number(amounts[-2]), to_number(amounts[-1])
                if rate and amount >= rate and abs(amount / rate - round(amount / rate)) < 0.001:
                    qty = str(round(amount / rate))
            items.append({"name": fields.get("menu.nm", ""),
                          "qty": qty,
                          "price": f"{price:.2f}"})
        for key, val in fields.items():
            if not key.startswith("menu."):
                # sirf amount rakho; bina amount wali line (slogan) ignore
                amounts = re.findall(r"\d[\d,]* ?[.,] ?\d{2}(?!\d)", val)
                if amounts:
                    summary[key.split(".")[1]] = f"{to_number(amounts[-1]):.2f}"

    date = re.search(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", " ".join(words))
    ref = re.search(r"Ref\W*(?:No)?\W*(\d{9,})", " ".join(words), re.I)
    if ref:
        summary["upi_ref_no"] = ref.group(1)
    # English bill ke liye rules: subtotal aur discount line se padho
    for _, idx in rows:
        line = " ".join(words[i] for i in sorted(idx, key=lambda i: boxes[i][0]))
        amounts = re.findall(r"\d[\d,]* ?[.,] ?\d{2}(?!\d)", line)
        for key, pattern in (("subtotal_price", r"sub\W*total"), ("discount", r"discount")):
            if amounts and re.search(pattern, line, re.I):
                summary[key] = f"{to_number(amounts[-1]):.2f}"
    # total ko hi tax samajh liya ho to hata do
    if summary.get("tax_price") and summary.get("tax_price") == summary.get("total_price"):
        del summary["tax_price"]
    # validation: items ka jod subtotal/total se match hota hai?
    prices = [to_number(i["price"]) for i in items]
    target = to_number(summary.get("subtotal_price") or summary.get("total_price"))
    warning = None
    if not items or target is None or None in prices:
        warning = "Could not verify the total. Please check manually."
    elif abs(sum(prices) - target) > 0.01 * max(target, 1):
        warning = f"Items add up to {sum(prices):g}, but the receipt shows {target:g}."
    return {"items": items, "summary": summary,
            "date": date.group() if date else None, "warning": warning}
