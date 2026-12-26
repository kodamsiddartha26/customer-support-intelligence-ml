
# Customer Support Intelligence – Machine Learning Project

## Project Overview

Customer Support Intelligence is a machine learning project designed to analyze customer support tickets and generate insights that can help businesses understand customer satisfaction, estimate ticket resolution intervals, and segment customers based on their support interactions.

The project includes machine learning models, data preprocessing, customer segmentation, a FastAPI backend, and an interactive web dashboard.

## 🚀 Live Project Links

- **Live Dashboard:** https://kodamsiddartha26.github.io/customer-support-intelligence-ml/
- **Backend API:** https://customer-support-intelligence-ml.onrender.com/
- **API Documentation:** https://customer-support-intelligence-ml.onrender.com/docs

## Business Problems

This project addresses three business use cases:

1. **Customer Satisfaction Analysis:** Analyze customer support information and predict satisfaction ratings.
2. **Resolution Time Estimation:** Estimate the time interval between first response and ticket resolution.
3. **Customer Segmentation:** Group customers into Low, Medium, and High Engagement segments using K-Means clustering.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Plotly
- FastAPI
- HTML, CSS and JavaScript
- Chart.js
- Git and GitHub

## Project Structure

```text
customer-support-ml/
│
├── backend/
│   └── main.py
│
├── dataset/
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── docs/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── models/
│   ├── satisfaction_model.pkl
│   ├── satisfaction_logistic_model.pkl
│   ├── resolution_model.pkl
│   └── customer_segmentation_model.pkl
│
├── notebooks/
│   └── eda.py
│
├── src/
│   ├── preprocessing.py
│   ├── data_preprocessing.py
│   ├── train_satisfaction.py
│   ├── train_resolution.py
│   ├── customer_segmentation.py
│   ├── analyze_satisfaction.py
│   └── analyze_resolution.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Machine Learning Models

### 1. Customer Satisfaction Prediction

- Random Forest Classifier
- Logistic Regression
- Majority-class baseline comparison

### 2. Resolution Interval Prediction

- Ridge Regression
- Median baseline comparison
- MAE, RMSE and R² evaluation metrics

### 3. Customer Segmentation

- K-Means Clustering
- StandardScaler
- SimpleImputer
- Three customer engagement segments

## Model Evaluation

| Model | Evaluation Result |
|---|---:|
| Random Forest Accuracy | 17.51% |
| Logistic Regression Accuracy | 18.95% |
| Majority Baseline Accuracy | 20.94% |
| Ridge Regression MAE | 4.98 hours |
| Ridge Regression RMSE | 5.97 hours |
| Ridge Regression R² | -0.072 |
| Median Baseline MAE | 4.78 hours |

**Note:** The current prediction models have not demonstrated reliable predictive performance. Further feature engineering and model improvement are required.

The resolution target represents the interval between first response and ticket resolution, not the total time from ticket creation.

## Customer Segmentation Results

| Segment | Customers |
|---|---:|
| Low Engagement | 4,217 |
| Medium Engagement | 3,966 |
| High Engagement | 137 |
| **Total** | **8,320** |

## Backend API

The application uses FastAPI.

Available endpoints:

- `GET /` – API home
- `GET /health` – Health check
- `GET /segments` – Customer segmentation summary
- `POST /predict/satisfaction` – Customer satisfaction prediction
- `POST /predict/resolution` – Resolution interval estimation

Interactive API documentation is available at `/docs`.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/kodamsiddartha26/customer-support-intelligence-ml.git
cd customer-support-intelligence-ml
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment (Windows)

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the dataset

Download the original dataset from Kaggle:

https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset

Place the required CSV file in the `dataset/` directory and run the appropriate preprocessing scripts before retraining the models.

The original customer dataset and customer-level segmentation records are intentionally excluded from this public repository to protect personal information.

### 6. Start the backend

```bash
uvicorn backend.main:app --reload
```

Open:

http://127.0.0.1:8000/docs

### 7. Start the frontend

Open `frontend/index.html` using VS Code Live Server.

Make sure the backend is running before testing predictions.

## Privacy and Security

- Raw customer datasets are not included in the public repository.
- Customer names and email addresses are excluded from Git tracking.
- Local virtual environments and Python cache files are excluded using `.gitignore`.

## Future Improvements

- Improve model accuracy through feature engineering.
- Experiment with additional classification and regression algorithms.
- Improve customer segmentation quality.
- Add model monitoring and better prediction validation.
- Deploy the application to a cloud hosting platform.

## Author

**Customer Support Intelligence**
