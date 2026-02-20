# 🩺 AI Pneumonia Detector (PyTorch & ResNet-18)

An end-to-end Deep Learning Computer Vision project that diagnoses pneumonia from chest X-ray images. Built with PyTorch and deployed as a live web application using Gradio.

### 🚀 Live Demo
Try the web app here: [Insert your Gradio link, or state "Run the Colab notebook to generate a live Gradio link"]

## 🧠 The Engineering Challenge
Medical datasets are notoriously imbalanced. The Kaggle Chest X-Ray dataset contained significantly more "Pneumonia" scans than "Normal" scans, causing initial bias. Furthermore, the model initially memorized the training data (overfitting). 

**How I solved it:**
* **Data Augmentation:** Implemented random rotations, flips, and scaling to force the model to learn the disease pathology rather than the specific image orientation.
* **Transfer Learning:** Fine-tuned the `layer4` block of a pre-trained **ResNet-18** model to recognize lung-specific textures.
* **Regularization:** Injected a 50% **Dropout Layer** and applied **Weight Decay** (L2 Regularization) to mathematically penalize memorization, dropping the training loss to `0.2651` while boosting real-world generalization.

## 📊 Results
* **Test Accuracy:** **89.74%** on unseen medical data.
* Successfully mitigated class imbalance using mathematically weighted `CrossEntropyLoss`.

## 🛠️ Tech Stack
* **Core ML:** PyTorch, Torchvision
* **Architecture:** ResNet-18 (Transfer Learning)
* **Deployment:** Gradio (Web UI)
* **Data Processing:** PIL, Matplotlib

## 💻 How to Run
1. Open the `.ipynb` notebook in Google Colab.
2. Ensure the Runtime is set to **T4 GPU**.
3. Run all cells to download the Kaggle dataset, train the model, and launch the interactive Gradio web interface.
