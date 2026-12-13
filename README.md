# 🛍️ Shopper Spectrum
### Customer Segmentation and Product Recommendations in E-Commerce

Shopper Spectrum is a machine learning-based e-commerce analytics project that transforms retail transaction data into meaningful customer insights. It uses RFM analysis and K-Means clustering to segment customers and Item-Based Collaborative Filtering to recommend similar products.

## 🚀 Live Application
[Click here to explore Shopper Spectrum](https://shopperspectrum-lmrmmbzl9p6nauqqdejgua.streamlit.app/)

## 🎯 Problem Statement
E-commerce businesses generate large amounts of transaction data. Understanding customer purchasing behaviour and recommending relevant products can help businesses improve customer engagement and make better marketing decisions.

This project addresses two key objectives:
- Identify customer purchasing patterns through customer segmentation.
- Recommend similar products based on purchasing behaviour.

## 📂 Dataset
The project uses an online retail transaction dataset containing:
- InvoiceNo
- StockCode
- Description
- Quantity
- InvoiceDate
- UnitPrice
- CustomerID
- Country

## 🧹 Data Preprocessing
- Removed records with missing CustomerID.
- Excluded cancelled transactions.
- Removed invalid quantity and unit price values.
- Created a TotalPrice feature.
- Prepared transaction data for analysis.

## 📊 Exploratory Data Analysis
- Country-wise transaction analysis.
- Top-selling product analysis.
- Monthly sales trends.
- Customer spending distribution.
- RFM distribution analysis.

## 👥 Customer Segmentation
RFM analysis was performed using:

- **Recency:** Number of days since the customer's last purchase.
- **Frequency:** Number of unique invoices.
- **Monetary:** Total spending by the customer.

K-Means clustering was applied to identify four customer segments:
1. High-Value Customers
2. Regular Customers
3. Occasional Customers
4. At-Risk Customers

## 🛒 Product Recommendation
An Item-Based Collaborative Filtering approach was implemented.

- Created a Customer-Product purchase matrix.
- Calculated product similarity using Cosine Similarity.
- Generated the top five similar product recommendations.

## 🧰 Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- SciPy
- Matplotlib and Seaborn
- Streamlit
- Machine Learning

## ▶️ Run the Project Locally

**1. Clone the repository**

```bash
git clone https://github.com/pravalikabarepu/shopper_spectrum.git
```

**2. Navigate to the project folder**

```bash
cd shopper_spectrum
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```


## 📌 Project Features
- Interactive customer segmentation.
- RFM-based customer behaviour prediction.
- Four customer segments.
- Item-Based Collaborative Filtering.
- Top five similar product recommendations.
- Interactive Streamlit dashboard.

## 👩‍💻 Author
**Pravalika Barepu**

GitHub: [pravalikabarepu](https://github.com/pravalikabarepu)

---

**Shopper Spectrum | E-Commerce and Retail Analytics**
