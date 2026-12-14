# Signature Detection with YOLOX-s

Detect handwritten **signatures in document images** using a YOLOX-s object detector, trained with early stopping and exported to ONNX for lightweight inference (no PyTorch needed at inference time).

> **Input:** a document / page image (`.jpg`, `.png`, ...)
> **Output:** a bounding box `[x1, y1, x2, y2]` and a confidence score for every signature found.

```json
{"image": "page.jpg", "signatures": [{"box": [120.0, 540.0, 380.0, 610.0], "score": 0.97}]}
```

The model only answers *"where is a signature?"*. It does **not** identify whose signature it is, or whether it is genuine or forged.

---

## Results

Evaluated on a held-out **test set of 2,333 images** (a box counts as correct when IoU ≥ 0.5), using the thresholds `conf = 0.9`, `NMS = 0.3`:

| Split | Images | mAP@0.50 | mAP@0.50:0.95 | mAP@0.75 | Precision | Recall | F1 |
|-------|-------:|---------:|--------------:|---------:|----------:|-------:|---:|
| Val   | 2,418  | 0.852 | 0.667 | 0.692 | 0.984 | 0.385 | 0.554 |
| **Test** | **2,333** | **0.850** | **0.668** | **0.698** | **0.985** | **0.384** | **0.553** |

### Precision vs. recall trade-off

The default threshold (`conf = 0.9`) is **precision-focused**: when the model reports a signature it is almost always right (98.5% precision), but it misses many signatures (38% recall). Lowering the confidence threshold finds more signatures at the cost of some false alarms. On the validation set (1,500 images):

| Confidence | Precision | Recall | F1 |
|-----------:|----------:|-------:|---:|
| 0.50 | 0.746 | 0.853 | 0.796 |
| **0.65** | **0.811** | **0.815** | **0.813** (best F1) |
| 0.80 | 0.903 | 0.705 | 0.792 |
| 0.90 (default) | 0.987 | 0.391 | 0.560 |

Pick the threshold that suits your use case, e.g. `--conf 0.65` for a balanced detector or `--conf 0.9` when false alarms are costly.

---

## Features

- **YOLOX-s** detector (Apache 2.0, no Ultralytics code), fine-tuned from pretrained weights, 640×640 input
- **Early stopping** on validation mAP@0.50 with best-checkpoint saving (`es_wrapper.py`). In the final run training stopped at epoch 21 and the best model came from epoch 13
- **Negative pages:** extra signature-free pages are added to training to reduce false positives
- **Threshold tuning** (confidence and NMS) on the validation set, with precision / recall / F1 reports
- **ONNX export** and a standalone inference script (`onnx_infer.py`), runs on CPU or GPU
- **Experiment tracking** with Comet (`log_to_comet.py`) and a per-epoch `history.json`
- **Model hosted on Hugging Face**, so the repository stays small

---

## Project structure

```
.
├── train.py             # end-to-end pipeline: data -> negatives -> train -> tune -> evaluate -> export
├── es_wrapper.py        # adds early stopping, best-weights saving and history.json to YOLOX training
├── onnx_infer.py        # signature detection with ONNX Runtime
├── download_model.py    # downloads the trained model from Hugging Face
├── log_to_comet.py      # uploads training curves and metrics to Comet
├── training.ipynb       # notebook version of the training pipeline (with outputs)
└── requirements.txt
```

---

## Quick start (inference)

```bash
# 1. Install
git clone https://github.com/YOUR_USERNAME/signature-detection-yolox.git
cd signature-detection-yolox
pip install -r requirements.txt

# 2. Download the trained model from Hugging Face
#    (set HF_TOKEN first only if the model repo is private)
python download_model.py            # saves models/signature.onnx

# 3. Run detection on one image or a folder of images
python onnx_infer.py --model models/signature.onnx --image page.jpg
python onnx_infer.py --model models/signature.onnx --image pages_folder --out results
python onnx_infer.py --model models/signature.onnx --image page.jpg --conf 0.65 --nms 0.3
```

For inference alone you only need: `pip install onnxruntime opencv-python numpy`.

### Use it from Python

```python
import cv2
from onnx_infer import load_session, detect

session = load_session("models/signature.onnx")
img = cv2.imread("page.jpg")
detections = detect(session, img, conf=0.65, nms_thr=0.3)   # rows of [x1, y1, x2, y2, score]
```

---

## Training

Training needs a CUDA GPU.

```bash
# quick pipeline check (2 epochs, small subset)
python train.py --quick-test

# full run
python train.py --epochs 30 --batch-size 16
```

Useful options:

| Option | Default | Meaning |
|--------|---------|---------|
| `--epochs` | 30 | maximum epochs (early stopping may finish sooner) |
| `--batch-size` | 16 | lower it (e.g. 8) on CUDA out-of-memory |
| `--input-size` | 640 | try 800 for small signatures on large pages |
| `--monitor` | `ap50` | metric used for early stopping (`ap50` or `ap50_95`) |
| `--patience` | 8 | evaluations without improvement before stopping |
| `--min-epochs` | 15 | never stop before this epoch |
| `--neg-ratio` | 0.10 | fraction of extra signature-free pages added |
| `--comet` | off | log metrics to Comet (needs `COMET_API_KEY`) |
| `--push-to-hub USER/REPO` | none | upload the final model to Hugging Face (needs `HF_TOKEN` with write access) |

Secrets are read from environment variables, never from code:

```bash
export HF_TOKEN=...         # Hugging Face
export COMET_API_KEY=...    # Comet (optional)
```

The final run on a single GPU took about **5 hours** (21 epochs before early stopping).

To log a finished run to Comet:

```bash
python log_to_comet.py --run-dir runs/signature/final_model --project signature-detection
```

---

## How it works

1. **Data:** COCO-format dataset with one class (`signature`), downloaded from Hugging Face (`AimaArshad/signature-detection-yolox`)
2. **Negatives:** a share of signature-free pages is added so the model learns what *not* to flag
3. **Train:** YOLOX-s fine-tunes from pretrained weights; after every epoch mAP is measured on the validation set
4. **Early stopping:** training halts when mAP@0.50 has not improved for 8 evaluations (after at least 15 epochs); the best weights are kept
5. **Tune thresholds:** confidence and NMS thresholds are chosen on the validation set
6. **Evaluate and export:** metrics are reported on val and test, and the model is exported to `signature.onnx`

---

## Limitations

- Default threshold favours precision, so recall is low (see the trade-off table above). Lower `--conf` for higher recall.
- mAP@0.50:0.95 (0.668) is lower than mAP@0.50 (0.850): signatures are usually found, but boxes can be a little loose.
- Detects signature *location* only, not identity or authenticity.

---

## My contribution

> *Replace this section with your own work, written honestly. Examples:*
> - *Built / improved the training pipeline and early-stopping logic*
> - *Tuned the confidence and NMS thresholds and ran the evaluation*
> - *Exported the model to ONNX and wrote the inference script*
> - *Set up experiment tracking with Comet*

---

## Credits

- Team project: *add teammates' names / profile links here*
- Detector: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) by Megvii (Apache 2.0)
- Dataset: [`AimaArshad/signature-detection-yolox`](https://huggingface.co/datasets/AimaArshad/signature-detection-yolox) on Hugging Face (please check the dataset license before reuse)
- Trained model: [`emaanfatimaiqbal/signature-detection-yolox-s`](https://huggingface.co/emaanfatimaiqbal/signature-detection-yolox-s) on Hugging Face

## License

Code is released under the MIT License (add a `LICENSE` file). YOLOX and its pretrained weights are Apache 2.0. The dataset has its own license.
