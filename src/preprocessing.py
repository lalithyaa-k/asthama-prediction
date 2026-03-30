import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')


def get_all_datasets():
    all_data = {}

    # === DATASET 1 ===
    df1 = pd.read_csv('data/asthma_disease_data.csv')

    X1 = df1.drop('Diagnosis', axis=1)
    y1 = df1['Diagnosis']

    for col in X1.select_dtypes(['object']).columns:
        X1[col] = pd.factorize(X1[col])[0]

    X1 = X1.fillna(X1.median())

    X1_tr, X1_te, y1_tr, y1_te = train_test_split(
        X1, y1, test_size=0.2, random_state=42, stratify=y1
    )

    smote = SMOTE(random_state=42)
    X1_tr, y1_tr = smote.fit_resample(X1_tr, y1_tr)

    all_data['DS1'] = (X1_tr, X1_te, y1_tr, y1_te)

    # === DATASET 2 ===
    df2 = pd.read_csv('data/adult23.csv')

    df2 = df2[~df2['AFNOW'].isin([7, 9])].copy()
    df2['AFNOW'] = df2['AFNOW'].map({1: 1, 2: 0})
    df2 = df2.dropna(subset=['AFNOW'])

    numeric_cols = df2.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols.remove('AFNOW')

    if len(numeric_cols) > 50:
        variances = df2[numeric_cols].var()
        numeric_cols = variances.nlargest(50).index.tolist()

    X2 = df2[numeric_cols]
    y2 = df2['AFNOW']

    X2 = X2.fillna(X2.median())

    X2_tr, X2_te, y2_tr, y2_te = train_test_split(
        X2, y2, test_size=0.2, random_state=42, stratify=y2
    )

    if len(y2_tr.unique()) > 1 and min(y2_tr.value_counts()) > 1:
        X2_tr, y2_tr = smote.fit_resample(X2_tr, y2_tr)

    all_data['DS2'] = (X2_tr, X2_te, y2_tr, y2_te)

    # === CREATE VARIANTS ===
    results = {}

    for name, (X_tr, X_te, y_tr, y_te) in all_data.items():
        n_features = X_tr.shape[1]

        # WOS
        results[f'{name}_WOS'] = (X_tr, X_te, y_tr, y_te)

        # WS
        k = min(10, n_features)
        selector = SelectKBest(score_func=f_classif, k=k)
        X_tr_fs = selector.fit_transform(X_tr, y_tr)
        X_te_fs = selector.transform(X_te)
        results[f'{name}_WS'] = (X_tr_fs, X_te_fs, y_tr, y_te)

        # PCA
        n_comp = min(5, n_features)
        pca = PCA(n_components=n_comp, random_state=42)
        X_tr_pca = pca.fit_transform(X_tr)
        X_te_pca = pca.transform(X_te)
        results[f'{name}_WPCA-WOS'] = (X_tr_pca, X_te_pca, y_tr, y_te)

        # PCA + FS
        k_pca = min(5, X_tr_pca.shape[1])
        selector_pca = SelectKBest(score_func=f_classif, k=k_pca)
        X_tr_pca_fs = selector_pca.fit_transform(X_tr_pca, y_tr)
        X_te_pca_fs = selector_pca.transform(X_te_pca)
        results[f'{name}_WPCA-WS'] = (X_tr_pca_fs, X_te_pca_fs, y_tr, y_te)

    # 🔥 PRINT ALL VARIANTS FIRST
    print("\nDATASET VARIANTS SUMMARY\n")

    for name, (X_tr, X_te, _, _) in results.items():
        print(f"{name:15} Train: {X_tr.shape}  Test: {X_te.shape}")

    return results