
---

# 🧠 Face Recognition App (LFW + MobileNetV2 + Streamlit)

A deep learning–based **Face Recognition System** built using **MobileNetV2** and **Streamlit**.
This project fine-tunes a pretrained CNN model on the **Labeled Faces in the Wild (LFW)** dataset to recognize people accurately, combining classical preprocessing with modern transfer learning.

---

## 🚀 Features

* 🔍 **Face Recognition** using fine-tuned MobileNetV2
* 🧠 **Transfer Learning** for high accuracy on limited data
* ⚙️ **Automated Preprocessing** (resize, grayscale → RGB, normalization)
* 🧩 **Training & Evaluation Pipeline**
* 🌐 **Streamlit Web App** for real-time demo
* 💾 Saves trained model (`.h5`) and results automatically

---

## 🗂️ Project Structure

```
face_recognition_lfw_pca_ann/
│
├── src/
│   ├── preprocess.py        # Data loading & preprocessing
│   ├── ann.py               # (optional legacy ANN code)
│
├── results/
│   ├── lfw_mobilenetv2_finetuned.h5  # Saved model
│   └── sample_face_tl.png             # Example face sample
│
├── main.py                   # Training script
├── app.py                    # Streamlit interface
├── requirements.txt          # Dependencies
└── README.md                 # Project documentation
```

---

## 🧩 Model Overview

The system uses **MobileNetV2** (a lightweight CNN) pretrained on ImageNet, then fine-tunes the top layers for face classification.

* Input: `96x96x3` images
* Output: Softmax layer for 15 identities
* Optimizer: Adam
* Loss: Categorical Crossentropy
* Data: LFW subset (Top 15 identities)

---

## 🧰 Installation & Setup

```bash
# 1️⃣ Clone this repository
git clone https://github.com/<your-username>/face_recognition_lfw_pca_ann.git
cd face_recognition_lfw_pca_ann

# 2️⃣ Create virtual environment
python -m venv .venv
.venv\Scripts\activate   # for Windows

# 3️⃣ Install dependencies
pip install -r requirements.txt

# 4️⃣ Run training (optional)
python main.py

# 5️⃣ Launch Streamlit app
streamlit run app.py
```

---

## 📸 Streamlit Demo

The web interface allows you to:

* Upload a face image
* Predict the person’s identity using the trained model
* View prediction confidence

---

## 📊 Results

| Metric            | Value                       |
| ----------------- | --------------------------- |
| Training Accuracy | ~90% (on fine-tuned subset) |
| Test Accuracy     | ~31% (initial phase)        |
| Model Size        | ~9 MB                       |
| Model Type        | CNN (MobileNetV2)           |

---

## 🧪 Future Improvements

* Use FaceNet or ResNet50 for better accuracy
* Apply face alignment (Dlib/MTCNN) before training
* Integrate PCA/feature embedding visualization
* Add camera input for real-time recognition

---

## 💼 Author

**Shivam Vighne**
🎓 Computer Science Student | 💻 Aspiring DevOps & AI Engineer
📍 Maharashtra, India

👉 Connect with me on [LinkedIn](https://www.linkedin.com/in/shivam-vighne-94a7bb239/)

---

## 🪪 License

This project is licensed under the **MIT License** – free to use, modify, and share.

---


