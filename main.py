import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import PCA

# -------------------------

# LOAD DATASETS

# -------------------------

print("Loading datasets...")

df1 = pd.read_csv("data/asthma_disease_data.csv")
df2 = pd.read_csv("data/adult23.csv")

print("Dataset1 shape:", df1.shape)
print("Dataset2 shape:", df2.shape)

# -------------------------

# DATASET 1 PROCESSING

# -------------------------

print("\nProcessing Dataset 1...")

X1 = df1.drop("Diagnosis", axis=1)
y1 = df1["Diagnosis"]

# -------------------------

# DATASET 2 CLEANING

# -------------------------

print("\nCleaning Dataset 2...")

df2 = df2[~df2["AFNOW"].isin([7, 9])]
df2["AFNOW"] = df2["AFNOW"].map({1:1, 2:0})

# remove rows where mapping created NaN

df2 = df2.dropna(subset=["AFNOW"])

X2 = df2.drop("AFNOW", axis=1)
y2 = df2["AFNOW"]

# -------------------------

# CONVERT CATEGORICAL TO NUMERIC

# -------------------------

print("\nEncoding categorical variables...")

X1 = pd.get_dummies(X1)
X2 = pd.get_dummies(X2)

# -------------------------

# TRAIN TEST SPLIT

# -------------------------

print("\nSplitting datasets...")

X_train1, X_test1, y_train1, y_test1 = train_test_split(
X1, y1, test_size=0.2, random_state=42
)

X_train2, X_test2, y_train2, y_test2 = train_test_split(
X2, y2, test_size=0.2, random_state=42
)

# -------------------------

# APPLY SMOTE

# -------------------------

print("\nApplying SMOTE...")

smote = SMOTE(random_state=42)

X_train1, y_train1 = smote.fit_resample(X_train1, y_train1)
X_train2, y_train2 = smote.fit_resample(X_train2, y_train2)

print("Dataset1 after SMOTE:", X_train1.shape)
print("Dataset2 after SMOTE:", X_train2.shape)

# -------------------------

# WOS

# -------------------------

print("\nCreating WOS datasets...")

X1_WOS = X_train1
X2_WOS = X_train2

# -------------------------

# WS

# -------------------------

print("Creating WS datasets...")

selector = SelectKBest(score_func=chi2, k=20)

X1_WS = selector.fit_transform(X_train1, y_train1)
X2_WS = selector.fit_transform(X_train2, y_train2)

# -------------------------

# PCA

# -------------------------

print("Creating PCA datasets...")

pca = PCA(n_components=10)

X1_PCA = pca.fit_transform(X_train1)
X2_PCA = pca.fit_transform(X_train2)

# -------------------------

# PCA + WS

# -------------------------

print("Creating PCA + Selection datasets...")

X1_PCA_WS = selector.fit_transform(X1_PCA, y_train1)
X2_PCA_WS = selector.fit_transform(X2_PCA, y_train2)

# -------------------------

# VERIFY DATASETS

# -------------------------

print("\n------ DATASET SHAPES ------")

print("Dataset1 WOS:", X1_WOS.shape)
print("Dataset1 WS:", X1_WS.shape)
print("Dataset1 PCA:", X1_PCA.shape)
print("Dataset1 PCA_WS:", X1_PCA_WS.shape)

print()

print("Dataset2 WOS:", X2_WOS.shape)
print("Dataset2 WS:", X2_WS.shape)
print("Dataset2 PCA:", X2_PCA.shape)
print("Dataset2 PCA_WS:", X2_PCA_WS.shape)

print("\n8 datasets created successfully.")
