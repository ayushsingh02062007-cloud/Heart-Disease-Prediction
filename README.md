# 💓 CardioCare AI: Advanced Clinical Decision Support System

An interactive web application built with **Streamlit** and **Machine Learning** to predict the likelihood of heart disease, evaluate patient risk profiles, and generate comprehensive downloadable clinical reports.

---

## 🚀 Features
* **Professional UI**: Clean, responsive layout tailored for clinical and educational workflows.
* **Patient Information Section**: Manage patient names, IDs, and metadata.
* **Heart Disease Prediction**: Uses a tuned machine learning model to diagnose risk.
* **Risk Probability Meter**: Visual progress gauge indicating exact risk percentage.
* **Risk Categorization**: Automatically classifies patients into Low, Moderate, or High Risk.
* **Personalized Recommendations**: Tailored precautions, diet guides, exercise regimens, and suggested medical tests.
* **Visual Insights**: Global feature importance graph and patient-vs-healthy biometric comparison charts.
* **Report Generation & Export**: Download a full text/PDF medical report or view a print-friendly layout.
* **Prediction History Log**: Keep track of session predictions and export them as a CSV.

---

## 🛠️ Project Structure
```text
📦 CardioCare-AI
 ┣ 📜 app.py                         # Main Streamlit application script
 ┣ 📜 tuned_heart_disease_model.joblib # Trained machine learning model file
 ┣ 📜 requirements.txt               # Required Python packages
 ┗ 📜 README.md                      # Project documentation