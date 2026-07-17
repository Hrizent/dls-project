# Colab training guide

1. Open `colab/visdrone_yolo_training.ipynb` in Google Colab.
2. Install Ultralytics in the notebook.
3. Upload or mount a YOLO-format VisDrone dataset.
4. Point the notebook dataset path to your dataset yaml.
5. Train `yolo11n.pt` for the `fast` model and `yolo11s.pt` for the `accurate` model.
6. Download both `best.pt` artifacts.
7. Copy them into:
   - `artifacts/weights/visdrone-fast.pt`
   - `artifacts/weights/visdrone-accurate.pt`
