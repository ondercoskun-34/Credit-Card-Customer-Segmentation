# 💳 Credit Card Customer Segmentation

## 🌐 Live Application

[Launch Streamlit Application](https://ondercoskun-credit-card-segmentation.streamlit.app/)

A machine learning project designed to segment credit card customers
based on their financial behavior using unsupervised learning algorithms.

## 📌 Project Overview

The objective of this project is to identify customer segments based
on spending habits, credit limits, outstanding balances and payment
behavior.

Customer segmentation can help financial institutions better understand
customer behavior and develop personalized marketing strategies.

## 📊 Dataset

- Total Customers: 8,950
- Original Features: 18
- Selected Features: 4
- Learning Type: Unsupervised Learning

Dataset: [Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)

## 🔍 Selected Features

| Feature | Description |
|---------|-------------|
| BALANCE | Outstanding credit card balance |
| PURCHASES | Total purchase amount |
| CREDIT_LIMIT | Customer credit limit |
| PAYMENTS | Total payment amount |

## ⚙️ Project Workflow

- Exploratory Data Analysis (EDA)
- Missing Value Handling
- Feature Selection
- K-Means Clustering
- Elbow Method
- Yellowbrick Visualization
- Hierarchical Clustering
- Agglomerative Clustering
- DBSCAN Clustering
- Silhouette Score Evaluation
- Customer Segmentation
- Model Deployment with Streamlit

## 🤖 Model Performance

| Algorithm | Number of Clusters | Silhouette Score |
|-----------|-------------------|------------------|
| K-Means | 4 | 0.4257 |
| Agglomerative Clustering | 4 | 0.4408 |
| DBSCAN | 11 | Not evaluated |

Although Agglomerative Clustering achieved a slightly higher
Silhouette Score, K-Means was selected for deployment because
of its ability to assign new customers to existing clusters.

## 👥 Customer Segments

| Cluster | Customer Profile | Customers |
|---------|------------------|-----------|
| 0 | Low Spending Customers | 5,372 |
| 1 | Moderate Spending Customers | 2,595 |
| 2 | High Balance Customers | 866 |
| 3 | High Spending Customers | 117 |

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Yellowbrick
- Joblib
- Streamlit

## 🖥️ Application Preview

![Application Preview](prediction.png)

## 🚀 Run Locally

Install the required dependencies:

    pip install -r requirements.txt

Run the Streamlit application:

    streamlit run app.py

## 📂 Project Files

| File | Description |
|------|-------------|
| 7-CreditCardClustering.ipynb | Data analysis and model development |
| app.py | Streamlit application |
| model.pkl | Trained K-Means model |
| requirements.txt | Application dependencies |
| prediction.png | Application screenshot |
| README.md | Project documentation |

## 📈 Conclusion

Three clustering algorithms were applied to identify customer
segments based on financial behavior. The final K-Means model
classifies customers into four distinct segments and supports
interactive customer segmentation through a Streamlit application.

## 👨‍💻 Author

**Önder Coşkun**

Data Scientist
