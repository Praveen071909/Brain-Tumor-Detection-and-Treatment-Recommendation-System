<div align="center">

# 🧠 Brain Tumor Detection & Treatment Recommendation System

### AI-Powered MRI Segmentation with U-Net + Gemini-Generated Clinical Insights

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Google%20Gemini-AI%20Integration-8B5CF6?style=flat-square&logo=google&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-6D28D9?style=flat-square)

</div>

---

## 📌 Overview

This project is an end-to-end AI system that detects and segments brain tumors from MRI scans using a **U-Net deep learning architecture**, then leverages **Google Gemini AI** to automatically generate context-aware, personalized treatment recommendations based on the segmentation output and model confidence scores.

The system is deployed as an interactive **Streamlit web application**, enabling real-time MRI visualization and supporting faster, more informed clinical decision-making.

> ⚠️ **Disclaimer**: This project is intended for educational and research purposes only. It is not a certified medical diagnostic tool and should not be used for real clinical decision-making without validation by licensed medical professionals.

---

## 🎯 Problem Statement

Manual interpretation of MRI scans for tumor detection is time-consuming and requires significant clinical expertise. This project explores how deep learning-based segmentation combined with generative AI can:

- Automate tumor localization from raw MRI images
- Reduce manual diagnostic interpretation workload
- Provide preliminary, AI-generated treatment guidance to support (not replace) clinical judgment

---

## 🏗️ System Architecture

```
MRI Input Image
      │
      ▼
U-Net Segmentation Model (PyTorch)
      │
      ▼
Tumor Mask + Confidence Score
      │
      ▼
Google Gemini AI (context-aware reasoning)
      │
      ▼
Treatment Recommendation + Visualization
      │
      ▼
Streamlit Web Interface (real-time output)
```

---

## ⚙️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Segmentation Model** | U-Net (PyTorch) |
| **Generative AI Layer** | Google Gemini AI |
| **Web Interface** | Streamlit |
| **Image Processing** | PIL, Matplotlib |
| **Language** | Python |

---

## ✨ Key Features

- 🔬 **High-precision MRI segmentation** using a trained U-Net model
- 🤖 **AI-generated treatment recommendations** powered by Gemini, using segmentation output and confidence scores as context
- 🖥️ **Real-time visualization** of MRI scans and predicted tumor regions
- 📊 **Confidence scoring** to support clinical interpretability
- ⚡ **Lightweight Streamlit deployment** for fast, accessible use

---

## 📂 Project Structure

```
brain-tumor-detection/
├── app.py                  # Streamlit application entry point
├── model/
│   └── unet_model.pth      # Trained U-Net weights
├── notebooks/
│   └── training.ipynb      # Model training & EDA
├── src/
│   ├── segmentation.py     # U-Net inference pipeline
│   └── gemini_integration.py  # Gemini API integration for recommendations
├── sample_images/
│   └── sample_mri.png      # Example MRI input
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- A Google Gemini API key ([get one here](https://ai.google.dev/))

### Installation

```bash
git clone https://github.com/Praveen071909/Brain-Tumor-Detection-and-Treatment-Recommendation-System.git
cd Brain-Tumor-Detection-and-Treatment-Recommendation-System
pip install -r requirements.txt
```

### Set your Gemini API key

```bash
export GEMINI_API_KEY="your-api-key-here"
```

### Run the application

```bash
streamlit run app.py
```

---

## 🧪 Model Details

- **Architecture**: U-Net (encoder-decoder with skip connections), optimized for biomedical image segmentation
- **Input**: MRI scan images
- **Output**: Binary/multi-class segmentation mask highlighting tumor regions
- **Post-processing**: Confidence scores passed to Gemini AI to contextualize recommendation generation

---

## 📈 Results

| Metric | Value |
|--------|-------|
| Segmentation Accuracy | *[add your metric]* |
| Dice Coefficient | *[add your metric]* |
| Inference Time | *[add your metric]* |

*(Add your actual evaluation numbers here once available — this table is a placeholder scaffold.)*

---

## 🔮 Future Improvements

- [ ] Expand training dataset for improved generalization across MRI scanner types
- [ ] Add multi-class tumor type classification
- [ ] Deploy as a containerized service (Docker)
- [ ] Add authentication for clinical-use simulation

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Feel free to check the [issues page](https://github.com/Praveen071909/Brain-Tumor-Detection-and-Treatment-Recommendation-System/issues).

---

## 📄 License

This project is licensed under the MIT License.

---

## 👤 Author

**Praveen D**
[GitHub](https://github.com/Praveen071909) · [LinkedIn](https://www.linkedin.com/in/praveen-d-707884281) · praveend@karunya.edu.in

