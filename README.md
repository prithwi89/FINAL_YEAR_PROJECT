# AI-Based Visual Inspection System for Solar Panels

A deep-learning system that inspects solar panel images and detects defects and soiling. It comes with a Streamlit web app, visual explanations (Grad-CAM), a maintenance chatbot, and a feedback loop that retrains the model from user corrections.

Final-year B.Tech project, Academy of Technology, Kolkata.

## Screenshot

![Streamlit app](images/app_screenshot.png)

## Features

- **Multi-label classification** of panel condition into 6 classes:
  Bird-drop, Clean, Dusty, Electrical-damage, Physical-Damage, Snow-Covered
- **Multiple model types** compared: a custom CNN, EfficientNet, and MobileNetV2 (baseline and fine-tuned)
- **Grad-CAM heatmaps** showing which part of the panel influenced the prediction
- **Streamlit web app** that accepts one or several images at once
- **Maintenance chatbot** that suggests actions based on the detected condition
- **User feedback and automatic retraining**: users can correct a wrong prediction, and the model is retrained from that feedback
- **Threshold tuning** for better multi-label decisions

## Results

Fine-tuned MobileNetV2, test set, decision threshold 0.25:

| Metric | Value |
|---|---|
| Macro-F1 | 0.879 |
| Hamming loss | 0.046 |
| Exact-match accuracy | 81.1% (77 / 95 images) |
| Model size | 25.4 MB |
| Inference time | 82.61 ms / image |

Validation macro-F1 for the same model: 0.902.

Training curves and metrics for all models are in `results_224_v1/`.

## Project structure

```
.
├── train.py                  # Train the models
├── tune_threshold.py         # Find the best decision threshold
├── save_ft_results.py        # Save fine-tuned model results
├── updated_save_ft_results.py
├── retrain_from_feedback.py  # Retrain using user-corrected feedback
├── test_panel.py             # Test the model on panel images
├── results_224_v1/           # Metrics (.json) and training curves (.png)
└── ...                       # Streamlit app, sample images, etc.
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/prithwi89/FINAL_YEAR_PROJECT.git
cd FINAL_YEAR_PROJECT
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

Replace `app.py` with the name of your main Streamlit file.

### 4. Train or retrain (optional)

```bash
python train.py
python tune_threshold.py
python retrain_from_feedback.py
```

## Tech stack

Python, TensorFlow/Keras, MobileNetV2, EfficientNet, Grad-CAM, Streamlit

## Dataset

Describe your dataset here: source, number of images, and how it was split into train, validation, and test sets.

## Author

**Prithwi**
GitHub: [@prithwi89](https://github.com/prithwi89)
