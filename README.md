# Smart Receipt Reader (NLP + Computer Vision)

Receipt photo se items, qty, price, tax aur total nikaalta hai.

**Pipeline:** OpenCV (contrast) -> EasyOCR -> LayoutLMv3 (token classification) -> total validation -> Streamlit

## Run
1. Google Colab (GPU) par folder upload karo
2. `pip install -r requirements.txt`
3. `python train.py --model distilbert`  (text-only baseline)
4. `python train.py --model layoutlmv3`  (main model)
5. `models/layoutlmv3` download karke local folder mein rakho
6. `streamlit run app.py`

## Results (training ke baad apne numbers bharo)
| Model | Test word-level F1 |
|---|---|
| DistilBERT (text only) | |
| LayoutLMv3 (text + layout + image) | |

## Limitations
- Dataset CORD-v2 Indonesian receipts ka hai, Indian bills par accuracy kam ho sakti hai
- Vendor name extract nahi hota (dataset mein label nahi hai); date regex se aati hai
- LayoutLMv3 weights ka license non-commercial hai

## Resume bullets (numbers bharne ke baad hi use karo)
- Built a receipt information extraction system using OpenCV, EasyOCR and fine-tuned LayoutLMv3 on CORD-v2, achieving __ word-level F1
- Benchmarked against a text-only DistilBERT baseline (__ F1) and deployed a Streamlit app with total validation and JSON/CSV export
