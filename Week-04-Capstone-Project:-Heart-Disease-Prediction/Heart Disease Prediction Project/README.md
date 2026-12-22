# Heart Disease Prediction Using Machine Learning

## Project Overview

Heart Disease Prediction is a Machine Learning project developed to predict the presence or absence of heart disease based on patient health information.

The project uses classification algorithms and an interactive Streamlit web application to accept patient information and display the model's prediction.

## Objective

To develop a Machine Learning model that classifies heart disease using selected clinical and demographic features.

## Dataset

- **Dataset:** UCI Heart Disease Dataset
- **Target Column:** `num`
- **Classification Type:** Binary Classification

Target conversion:

- `0` – No Heart Disease
- `1, 2, 3, 4` – Heart Disease Present

## Features Used

- Age
- Sex
- Chest Pain Type
- Resting Blood Pressure
- Cholesterol
- Fasting Blood Sugar
- Resting ECG
- Maximum Heart Rate
- Exercise-Induced Angina
- Oldpeak
- ST Slope
- Number of Major Vessels
- Thal

## Project Workflow

1. Data loading and exploration
2. Data preprocessing
3. Missing value handling
4. Categorical encoding
5. Feature scaling
6. Train-test splitting
7. Model training
8. Model evaluation
9. Saving the trained model
10. Developing the Streamlit application

## Machine Learning Algorithms

1. Logistic Regression
2. Decision Tree Classifier

## Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC Curve and AUC

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Streamlit Application Features

- User-friendly patient information form
- Organized clinical input sections
- Heart disease prediction
- Model-estimated probability
- Clear prediction result display

## Project Structure

```text
Heart-Disease-Prediction/
│
├── heart-disease-prediction.ipynb
├── heartcare_app_updated.py
├── heart_disease_model.pkl
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit application

```bash
python -m streamlit run heartcare_app_updated.py
```

### 3. Open the application

Open the local URL displayed in the terminal.

## Learning Outcomes

- Developed an end-to-end Machine Learning project.
- Gained experience in healthcare dataset preprocessing.
- Implemented and compared classification algorithms.
- Learned model serialization using Joblib.
- Built an interactive web application using Streamlit.

## Conclusion

This project demonstrates the practical application of Machine Learning in a healthcare-related classification problem and the integration of a trained model into a web application.

## Disclaimer

This is an academic project. The model has not been clinically validated and should not be used for medical diagnosis or treatment decisions.
