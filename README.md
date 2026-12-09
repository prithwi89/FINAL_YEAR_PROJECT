# Solar panel defect detection - Phase 1 code (matches the progress report)

Run order (set `SOLAR_DATA_DIR` to your dataset folder first):

1. `python day1_data_preparation.py`   - counts, class table (Sec. 6.2), sample images
2. `python BaselineCNN.py`             - baseline 6-class softmax CNN (completed)
3. `python make_multilabel_csv.py`     - multi-hot labels; add multi-defect images to `labels/extra_labels.csv`
                                         (prints the "images re-labelled" number for the report)
4. `python multilabel_cnn.py`          - sigmoid + BCE; per-class P/R/F1 and Hamming loss
5. `python mobilenet_model.py` / `python efficientnet_model.py`  (add `--single` for softmax)
6. `python compare_models.py`          - accuracy / size / speed table
7. `streamlit run app.py`              - web UI: detection + Grad-CAM + maintenance chatbot

Models are saved as `.keras` (the old `.h5` format is deprecated).
