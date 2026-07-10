Intern ID : CITS4686
#  AI Loan Approval Predictor & Interactive Dashboard

An end-to-end Machine Learning project that trains a **Random Forest Classifier** to assess loan applicant risk profiles and serves predictions instantly via a responsive **Streamlit** web application dashboard.

## Project Overview
* **Machine Learning Pipeline:** Data preprocessing, scaling, handling target distribution imbalances, and model training/tuning.
* **Accuracy & Evaluation:** Includes feature importance metrics and predictive analysis visualized with Matplotlib/Seaborn.
* **Interactive Frontend:** Built with Streamlit, allowing users to tweak financial variables (CIBIL score, income, asset holdings) and see approval odds on the fly.

## Tech Stack & Libraries
* **Language:** Python
* **ML Framework:** Scikit-Learn
* **Dashboard Framework:** Streamlit
* **Data & Analytics:** Pandas, NumPy, Joblib
* **Visualization:** Matplotlib, Seaborn

## How to Run the App Locally
1. Clone this repository: `git clone https://github.com/shanu2707/Loan-Approval-Predictor.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Launch the dashboard: `cd app && streamlit run app.py`
