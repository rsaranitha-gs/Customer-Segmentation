
# CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING

# 1. Import Required Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

print("All Libraries Imported Successfully!")


# 2. Load Customer Dataset

df = pd.read_csv("Mall_Customers.csv")

print("\nCUSTOMER DATASET LOADED SUCCESSFULLY!")


# 3. Display First 5 Records

print("\nFirst 5 Customer Records:")
print(df.head())


# 4. Dataset Information

print("\nDataset Information:")
df.info()


# 5. Dataset Shape

print("\nDataset Shape:")
print(df.shape)


# 6. Statistical Summary

print("\nStatistical Summary:")
print(df.describe())


# 7. Check Missing Values

print("\nMissing Values:")
print(df.isnull().sum())


# 8. Check Duplicate Records

print("\nDuplicate Records:")
print(df.duplicated().sum())


# 9. Customer Gender Distribution

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Gender")

plt.title("Customer Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()


# 10. Customer Age Distribution

plt.figure(figsize=(8, 5))

sns.histplot(df["Age"], bins=15, kde=True)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# 11. Annual Income Distribution

plt.figure(figsize=(8, 5))

sns.histplot(df["Annual Income (k$)"], bins=15, kde=True)

plt.title("Annual Income Distribution")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# 12. Spending Score Distribution

plt.figure(figsize=(8, 5))

sns.histplot(df["Spending Score (1-100)"], bins=15, kde=True)

plt.title("Customer Spending Score Distribution")
plt.xlabel("Spending Score (1-100)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# 13. Correlation Analysis

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(8, 6))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Customer Data Correlation Heatmap")

plt.tight_layout()
plt.show()


# 14. Select Features for Clustering

X = df[[
    "Annual Income (k$)",
    "Spending Score (1-100)"
]]

print("\nSelected Features:")
print(X.head())


# 15. Feature Scaling

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFeature Scaling Completed!")
print(X_scaled[:5])


# 16. Elbow Method

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)


plt.figure(figsize=(8, 5))

plt.plot(range(1, 11), wcss, marker="o")

plt.title("Elbow Method for Optimal Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.grid(True)

plt.tight_layout()
plt.show()


# 17. Apply K-Means Clustering

kmeans = KMeans(
    n_clusters=5,
    init="k-means++",
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nCustomer Clustering Completed!")

print("\nFirst 10 Clustered Records:")
print(df.head(10))


# 18. Cluster Distribution

print("\nCluster Distribution:")
print(df["Cluster"].value_counts().sort_index())


# 19. Customer Segmentation Visualization

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="viridis",
    s=100
)

centers = scaler.inverse_transform(kmeans.cluster_centers_)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    s=250,
    color="red",
    label="Cluster Centers"
)

plt.title("Customer Segmentation Using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="Customer Cluster")

plt.tight_layout()
plt.show()


# 20. Evaluate Clustering Performance

score = silhouette_score(X_scaled, df["Cluster"])

print("\nClustering Evaluation")
print("Silhouette Score:", round(score, 3))


# 21. Customer Segment Analysis

segment_analysis = df.groupby("Cluster").agg({
    "Age": "mean",
    "Annual Income (k$)": "mean",
    "Spending Score (1-100)": "mean",
    "CustomerID": "count"
}).round(2)

segment_analysis.rename(
    columns={"CustomerID": "Customer Count"},
    inplace=True
)

print("\nCUSTOMER SEGMENT ANALYSIS")
print(segment_analysis)


# 22. Export Final Customer Data

df.to_csv("Customer_Segmentation_Results.csv", index=False)

segment_analysis.to_csv("Customer_Segment_Summary.csv")

print("\nFinal Customer Segmentation Files Saved Successfully!")

print("\nPROJECT EXECUTION COMPLETED!")
# 23. Customer Segment Classification

def classify_customer(row):

    income = row["Annual Income (k$)"]
    spending = row["Spending Score (1-100)"]

    if income >= 70 and spending >= 60:
        return "Premium Customers"

    elif income >= 70 and spending < 40:
        return "High Income Low Spending"

    elif income < 40 and spending >= 60:
        return "Low Income High Spending"

    elif income < 40 and spending < 40:
        return "Low Value Customers"

    else:
        return "Average Customers"


df["Customer Category"] = df.apply(
    classify_customer, axis=1
)

print("\nCUSTOMER CATEGORY ANALYSIS")
print(df["Customer Category"].value_counts())

# Save Updated Results

df.to_csv(
    "Customer_Segmentation_Results.csv",
    index=False
)

print("\nCustomer Categories Added Successfully!")
plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    y="Customer Category",
    order=df["Customer Category"].value_counts().index
)

plt.title("Customer Category Distribution")
plt.xlabel("Number of Customers")
plt.ylabel("Customer Category")

plt.tight_layout()
plt.show()