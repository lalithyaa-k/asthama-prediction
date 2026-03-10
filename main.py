import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_K_FEATURES = 20
MAX_PCA_COMPONENTS = 10


def prepare_asthma_dataset(path: str):
    """Load asthma_disease_data.csv and return features/target."""
    df = pd.read_csv(path)

    X = df.drop(columns=["Diagnosis"])
    y = df["Diagnosis"]

    return X, y


def prepare_adult_dataset(path: str):
    """Load adult23.csv, clean AFNOW target, and return features/target."""
    df = pd.read_csv(path)

    # Keep only valid AFNOW labels and map to binary target
    df = df[~df["AFNOW"].isin([7, 9])].copy()
    df["AFNOW"] = df["AFNOW"].map({1: 1, 2: 0})
    df = df.dropna(subset=["AFNOW"])

    X = df.drop(columns=["AFNOW"])
    y = df["AFNOW"].astype(int)

    return X, y


def preprocess_features(X: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode and impute all missing feature values."""
    X_encoded = pd.get_dummies(X, dummy_na=False)

    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X_encoded),
        columns=X_encoded.columns,
        index=X_encoded.index,
    )

    return X_imputed


def create_dataset_variants(X_train: pd.DataFrame, y_train: pd.Series):
    """Create WOS, WS, WPCA-WOS, WPCA-WS variants from the resampled train set."""
    variants = {}

    # WOS (without feature selection)
    variants["WOS"] = X_train

    # WS (with feature selection)
    k_features = min(MAX_K_FEATURES, X_train.shape[1])
    ws_selector = SelectKBest(score_func=f_classif, k=k_features)
    variants["WS"] = ws_selector.fit_transform(X_train, y_train)

    # WPCA-WOS (PCA without feature selection)
    pca_components = min(MAX_PCA_COMPONENTS, X_train.shape[1], X_train.shape[0])
    pca = PCA(n_components=pca_components, random_state=RANDOM_STATE)
    variants["WPCA-WOS"] = pca.fit_transform(X_train)

    # WPCA-WS (PCA with feature selection)
    k_features_pca = min(MAX_K_FEATURES, variants["WPCA-WOS"].shape[1])
    pca_selector = SelectKBest(score_func=f_classif, k=k_features_pca)
    variants["WPCA-WS"] = pca_selector.fit_transform(variants["WPCA-WOS"], y_train)

    return variants


def run_pipeline(name: str, X: pd.DataFrame, y: pd.Series):
    """Run split -> SMOTE -> variant generation for one dataset."""
    X_processed = preprocess_features(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_processed,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # SMOTE must happen only after missing-value handling
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    variants = create_dataset_variants(X_train_balanced, y_train_balanced)

    print(f"\n{name} original shape: {X.shape}")
    print(f"{name} processed train shape: {X_train.shape}, test shape: {X_test.shape}")
    print(f"{name} after SMOTE: {X_train_balanced.shape}")

    return variants


def main():
    print("Loading datasets...")
    X1, y1 = prepare_asthma_dataset("data/asthma_disease_data.csv")
    X2, y2 = prepare_adult_dataset("data/adult23.csv")

    print("Dataset1 (asthma_disease_data) loaded.")
    print("Dataset2 (adult23) loaded and AFNOW cleaned.")

    variants_1 = run_pipeline("Dataset1", X1, y1)
    variants_2 = run_pipeline("Dataset2", X2, y2)

    print("\n------ FINAL DATASET SHAPES (8 TOTAL) ------")
    for variant_name in ["WOS", "WS", "WPCA-WOS", "WPCA-WS"]:
        print(f"Dataset1 {variant_name}: {variants_1[variant_name].shape}")
    for variant_name in ["WOS", "WS", "WPCA-WOS", "WPCA-WS"]:
        print(f"Dataset2 {variant_name}: {variants_2[variant_name].shape}")

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
