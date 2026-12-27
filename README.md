# Smart Receipt Reader (NLP + Computer Vision)

Smart Receipt Reader is a project that extracts important information from receipt images, including item names, quantities, amounts, subtotal, discounts, and the final total.

![App output](screenshot.png)

## Project Pipeline

OpenCV (Image Contrast Enhancement) → EasyOCR → LayoutLMv3 (Token Classification) → Rule-Based Post-Processing and Total Validation → Streamlit

## How to Run

1. Upload the project folder to Google Colab and enable GPU support.
2. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Train the text-only baseline model:

   ```bash
   python train.py --model distilbert
   ```

4. Train the LayoutLMv3 model:

   ```bash
   python train.py --model layoutlmv3
   ```

5. Download the trained `models/layoutlmv3` folder and place it inside your local project directory.
6. Start the Streamlit application:

   ```bash
   streamlit run app.py
   ```

## Model Performance Results

| Model | Test Word-Level F1 (Ground-Truth OCR) |
|---|---:|
| DistilBERT (Text Only) | 0.973 |
| LayoutLMv3 (Text + Layout + Image) | 0.968 |

Both models achieved similar performance on the 100 CORD-v2 test receipts.

## Limitations

- The CORD-v2 dataset contains Indonesian receipts, so the model may have lower accuracy when processing Indian receipts.
- The reported F1 scores do not include OCR errors. End-to-end accuracy has not yet been measured.
- OCR may misread certain units, such as reading `5kg` as `Skg`.
- Rules for extracting quantity, subtotal, discount, and UPI reference were tested on only one Indian receipt.
- Shop names are not currently extracted.
- The LayoutLMv3 model weights are licensed for non-commercial use only.

