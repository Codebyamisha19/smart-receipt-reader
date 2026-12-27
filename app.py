import base64, html, io, json
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from extract import ReceiptReader

st.set_page_config(page_title="Smart Receipt Reader", page_icon="🧾", layout="wide")

st.markdown("""<style>
.block-container {max-width: 1040px; padding-top: 3rem;}
h1 {letter-spacing: -0.02em; margin-bottom: 0;}
.photo img {width: 100%; max-height: 640px; object-fit: contain;}
.slip {background: #fff; color: #17212b; border: 1px solid #d8dee4;
       border-top: 5px solid #0f6b5c; border-radius: 4px; padding: 20px 24px;}
.slip table {width: 100%; border-collapse: collapse; margin: 0;
             font-variant-numeric: tabular-nums;}
.slip th, .slip td {border: 0; padding: 7px 0; text-align: right;}
.slip th:first-child, .slip td:first-child {text-align: left;}
.slip thead th {border-bottom: 1px dashed #9aa6b2; font-size: 0.85rem; color: #5b6773;}
.slip tfoot tr:first-child td {border-top: 1px dashed #9aa6b2;}
.slip .total td {font-size: 1.35rem; font-weight: 700; border-top: 2px solid #17212b;}
.slip .meta {color: #5b6773; font-size: 0.9rem; margin: 0 0 8px;}
</style>""", unsafe_allow_html=True)

st.title("Smart Receipt Reader")
st.write("Upload a bill and get its items, amounts and total.")

@st.cache_resource(show_spinner=False)
def get_reader():
    return ReceiptReader()

def esc(value):
    return html.escape(str(value or ""))

def money(value):
    return f"₹{esc(value)}" if value else ""

def slip(result):
    s = result["summary"]
    items = "".join(
        f"<tr><td>{esc(i['name'])}</td><td>{esc(i['qty'])}</td><td>{money(i['price'])}</td></tr>"
        for i in result["items"])
    totals = "".join(
        f"<tr class='{cls}'><td colspan='2'>{label}</td><td>{money(s[key])}</td></tr>"
        for label, key, cls in [("Subtotal", "subtotal_price", ""), ("Discount", "discount", ""),
                                ("Tax", "tax_price", ""), ("Total", "total_price", "total")]
        if s.get(key))
    meta = [f"Date: {esc(result['date'])}"] if result["date"] else []
    if s.get("upi_ref_no"):
        meta.append(f"UPI Ref No: {esc(s['upi_ref_no'])}")
    return (f"<div class='slip'><p class='meta'>{'<br>'.join(meta)}</p>"
            "<table><thead><tr><th>Item</th><th>Qty</th><th>Amount</th></tr></thead>"
            f"<tbody>{items}</tbody><tfoot>{totals}</tfoot></table></div>")

file = st.file_uploader("Receipt photo (JPG or PNG)", type=["jpg", "jpeg", "png"])
if file:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    left, right = st.columns([2, 3], gap="large")
    preview = image.copy()
    preview.thumbnail((700, 1200))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG")
    data = base64.b64encode(buf.getvalue()).decode()
    left.markdown(f"<div class='photo'><img src='data:image/jpeg;base64,{data}'></div>",
                  unsafe_allow_html=True)
    with right:
        with st.spinner("Reading the receipt..."):
            result = get_reader()(image)
        if result["warning"]:
            st.warning(result["warning"])
        else:
            st.success("Item total matches the receipt")
        st.markdown(slip(result), unsafe_allow_html=True)
        st.write("")
        table = pd.DataFrame(result["items"], columns=["name", "qty", "price"])
        one, two = st.columns(2)
        one.download_button("Download CSV", table.to_csv(index=False), "items.csv")
        two.download_button("Download JSON", json.dumps(result, indent=2), "receipt.json")
