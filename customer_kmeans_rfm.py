# %% ----------------- IMPORTS -----------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

sns.set(style="whitegrid")

# %% ----------------- LOAD / PREPARE DATA -----------------
"""
Mall_Customers.csv assumptions (Kaggle):
- Columns (exact or very similar):
    CustomerID
    Gender
    Age
    Annual Income (k$)
    Spending Score (1-100)
We'll cluster customers based on Annual Income and Spending Score.
"""

df = pd.read_csv("Mall_Customers.csv")

print("Head of raw data:")
print(df.head())

# rename columns if needed to safe names
df = df.rename(columns={
    "Annual Income (k$)": "AnnualIncome",
    "Spending Score (1-100)": "SpendingScore"
})

# select features for clustering
features = ["AnnualIncome", "SpendingScore"]
X = df[features].copy()

# %% ----------------- BASIC DISTRIBUTIONS -----------------
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
sns.histplot(df["AnnualIncome"], bins=20, kde=True)
plt.title("Annual Income distribution")

plt.subplot(1, 2, 2)
sns.histplot(df["SpendingScore"], bins=20, kde=True)
plt.title("Spending Score distribution")

plt.tight_layout()
plt.show()

# %% ----------------- SCALE FEATURES -----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# %% ----------------- ELBOW METHOD (CHOOSE K) -----------------
wcss = []
K_range = range(1, 11)

for k in K_range:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

plt.figure(figsize=(6, 4))
plt.plot(K_range, wcss, marker="o")
plt.title("Elbow Method for Optimal k")
plt.xlabel("Number of clusters (k)")
plt.ylabel("WCSS (Inertia)")
plt.grid(True)
plt.tight_layout()
plt.show()

# choose k after seeing elbow (commonly 5 for this dataset)
k_opt = 5

# %% ----------------- FINAL K-MEANS MODEL -----------------
kmeans = KMeans(n_clusters=k_opt, init="k-means++", n_init=10, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

print("Clustered data head:")
print(df.head())

# %% ----------------- CLUSTER SIZE BAR CHART -----------------
cluster_counts = df["Cluster"].value_counts().sort_index()

plt.figure(figsize=(6, 4))
sns.barplot(x=cluster_counts.index, y=cluster_counts.values, palette="viridis")
plt.title("Number of Customers per Cluster")
plt.xlabel("Cluster")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# %% ----------------- 2D SCATTER PLOTS -----------------
plt.figure(figsize=(6, 4))
sns.scatterplot(
    data=df,
    x="AnnualIncome", y="SpendingScore",
    hue="Cluster", palette="viridis"
)
plt.title("Clusters: Annual Income vs Spending Score")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
sns.scatterplot(
    data=df,
    x="Age", y="SpendingScore",
    hue="Cluster", palette="viridis"
)
plt.title("Clusters: Age vs Spending Score")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
sns.scatterplot(
    data=df,
    x="Age", y="AnnualIncome",
    hue="Cluster", palette="viridis"
)
plt.title("Clusters: Age vs Annual Income")
plt.tight_layout()
plt.show()

# %% ----------------- PAIRPLOT -----------------
sns.pairplot(
    df[["Age", "AnnualIncome", "SpendingScore", "Cluster"]],
    vars=["Age", "AnnualIncome", "SpendingScore"],
    hue="Cluster",
    diag_kind="kde",
    corner=True
)
plt.suptitle("Mall Customers Pairplot by Cluster", y=1.02)
plt.show()

# %% ----------------- CLUSTER PROFILE (MEANS) -----------------
cluster_profile = df.groupby("Cluster")[["Age", "AnnualIncome", "SpendingScore"]].mean().reset_index()
print("Cluster profile (means):")
print(cluster_profile)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cluster_profile.set_index("Cluster"),
    annot=True, fmt=".1f", cmap="viridis"
)
plt.title("Cluster Profile (Age, Income, Score)")
plt.tight_layout()
plt.show()

# %% ----------------- SAVE RESULTS -----------------
df.to_csv("mall_customers_with_clusters.csv", index=False)
cluster_profile.to_csv("mall_cluster_profiles.csv", index=False)

print("Saved mall_customers_with_clusters.csv and mall_cluster_profiles.csv")
