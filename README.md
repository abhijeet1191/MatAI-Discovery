# 🔬 MatAI Discovery
### AI-Powered Material Band Gap Prediction and Discovery Platform

MatAI Discovery is a machine learning-based material discovery platform designed to predict experimental band gaps of materials, analyze material properties, understand model predictions, and explore promising material candidates.

The project combines machine learning, materials informatics, feature engineering, model explainability, and interactive visualization through a Streamlit web application.

---

## 🚀 Project Overview

Discovering materials with desired electronic properties is an important challenge in materials science.

MatAI Discovery aims to simplify this process by using machine learning techniques to analyze material compositions and predict their band gap properties.

The platform provides an interactive environment where users can explore predictions, compare machine learning models, investigate feature importance, and discover materials with desired band gap characteristics.

## ✨ Key Features

### 1. Machine Learning-Based Band Gap Prediction
- Predict experimental material band gaps.
- Utilize engineered material composition features.
- Apply trained machine learning models.
- Generate material property predictions.

### 2. Exploratory Data Analysis
- Dataset exploration and statistical analysis.
- Feature distributions and correlations.
- Material property analysis.
- Data quality investigation.

### 3. Feature Engineering and Selection
- Material composition-based feature extraction.
- Magpie-based elemental features.
- Feature importance analysis.
- Feature stability investigation.
- Feature selection and comparison.

### 4. Model Training and Optimization
- Machine learning model training.
- Hyperparameter optimization.
- Cross-validation.
- Model comparison and evaluation.
- Prediction reliability analysis.

### 5. SHAP Explainability
- Understand model prediction behavior.
- Identify influential material features.
- Analyze global feature importance.
- Visualize feature contributions.

### 6. Advanced Material Recommendation
- Explore materials based on desired band gap targets.
- Compare predicted material properties.
- Identify potentially interesting material candidates.

### 7. High Band Gap Analysis
- Investigate high-band-gap materials.
- Compare specialized and general prediction models.
- Analyze prediction errors and model reliability.

### 8. Interactive Streamlit Dashboard
- User-friendly interface.
- Interactive material prediction.
- Model visualization.
- Material recommendation.
- Prediction analysis.

---

## 🧠 Machine Learning Workflow

The project follows a structured machine learning workflow:

1. Dataset Acquisition
2. Exploratory Data Analysis
3. Feature Engineering
4. Data Validation
5. Model Training
6. Hyperparameter Tuning
7. SHAP Explainability
8. Material Prediction
9. Out-of-Fold Validation
10. Error Analysis
11. Feature Importance
12. Feature Stability
13. Feature Selection
14. Prediction Reliability
15. Group-Wise Analysis
16. High Band Gap Modeling
17. Routing Feasibility
18. Routing Optimization
19. Model Comparison
20. Final Model Selection
21. Deployment Preparation

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core Programming |
| Pandas | Data Processing |
| NumPy | Numerical Computing |
| Scikit-learn | Machine Learning |
| Extra Trees | Predictive Modeling |
| Matminer | Materials Feature Engineering |
| Pymatgen | Materials Composition Analysis |
| SHAP | Model Explainability |
| Matplotlib | Data Visualization |
| Streamlit | Interactive Web Application |
| Joblib | Model Serialization |

---

## 📂 Project Structure

```text
MatAI-Discovery/
│
├── app/
│   └── app.py
│
├── data/
│   └── matai_features.csv
│
├── results/
│   ├── best_extra_trees_model.pkl
│   ├── model_comparison.csv
│   ├── evaluation_metrics.csv
│   ├── predictions.csv
│   └── shap/
│
├── matbench_expt_gap.csv
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation and Setup

### Step 1: Clone Repository

```bash
git clone https://github.com/abhijeet1191/MatAI-Discovery.git
```

### Step 2: Navigate to Project

```bash
cd MatAI-Discovery
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Environment

Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run Streamlit Application

```bash
python -m streamlit run app/app.py
```

The application will open in your browser.

---

## 📊 Model and Results

The project maintains model evaluation and analysis artifacts, including:

- Model comparison results.
- Evaluation metrics.
- Actual vs. predicted values.
- Cross-validation results.
- Feature importance analysis.
- SHAP visualizations.
- Prediction error analysis.
- Material recommendation results.

The currently configured application model is:

`results/best_extra_trees_model.pkl`

---

## 🎯 Project Objectives

- Apply machine learning to materials discovery.
- Predict experimental band gap properties.
- Improve material property prediction workflows.
- Understand machine learning model behavior.
- Explore promising material candidates.
- Build an interactive materials informatics platform.

---

## 🔮 Future Scope

- Improve prediction accuracy and generalization.
- Explore advanced machine learning and deep learning models.
- Expand material recommendation capabilities.
- Improve model interpretability.
- Integrate additional materials datasets.
- Deploy the application for public access.
- Develop more advanced material discovery tools.

---

## 👨‍💻 Developer

**Abhijeet Singh**

B.Tech – Computer Science and Engineering

Interests:
- Data Science
- Machine Learning
- Artificial Intelligence
- Materials Informatics
- Deep Learning

---

## ⭐ Support

If you find this project interesting, consider giving the repository a star.

Contributions, suggestions, and feedback are welcome....

**MatAI Discovery – Exploring Materials Through Artificial Intelligence.**
