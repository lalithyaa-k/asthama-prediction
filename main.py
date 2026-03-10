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


def load_dataset(path: str, target_column: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a CSV dataset and split into features and target."""
    df = pd.read_csv(path)

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' was not found in {path}.")

    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def preprocess_features(X: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns and impute missing values with median."""
    X_encoded = pd.get_dummies(X, dummy_na=False)

    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(
        imputer.fit_transform(X_encoded),
        columns=X_encoded.columns,
        index=X_encoded.index,
    )
    return X_imputed


def create_variants(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, pd.DataFrame]:
    """Create WOS, WS, WPCA-WOS, and WPCA-WS dataset variants."""
    variants: dict[str, pd.DataFrame] = {}

    # WOS: Without feature selection
    variants["WOS"] = X_train.copy()

    # WS: With feature selection
    k_features = min(MAX_K_FEATURES, X_train.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k_features)
    ws_array = selector.fit_transform(X_train, y_train)
    ws_columns = X_train.columns[selector.get_support()]
    variants["WS"] = pd.DataFrame(ws_array, columns=ws_columns)

    # WPCA-WOS: PCA without feature selection
    pca_components = min(MAX_PCA_COMPONENTS, X_train.shape[0], X_train.shape[1])
    pca = PCA(n_components=pca_components, random_state=RANDOM_STATE)
    pca_array = pca.fit_transform(X_train)
    pca_columns = [f"PC{i + 1}" for i in range(pca_components)]
    variants["WPCA-WOS"] = pd.DataFrame(pca_array, columns=pca_columns)

    # WPCA-WS: PCA then feature selection
    k_features_pca = min(MAX_K_FEATURES, variants["WPCA-WOS"].shape[1])
    pca_selector = SelectKBest(score_func=f_classif, k=k_features_pca)
    pca_ws_array = pca_selector.fit_transform(variants["WPCA-WOS"], y_train)
    pca_ws_columns = variants["WPCA-WOS"].columns[pca_selector.get_support()]
    variants["WPCA-WS"] = pd.DataFrame(pca_ws_array, columns=pca_ws_columns)

    return variants


def run_pipeline(name: str, X: pd.DataFrame, y: pd.Series) -> dict[str, pd.DataFrame]:
    """Preprocess, split, apply SMOTE to train set, and generate dataset variants."""
    X_processed = preprocess_features(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_processed,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    variants = create_variants(X_train_balanced, y_train_balanced)

    print(f"\n{name} -> processed train shape: {X_train.shape}, test shape: {X_test.shape}")
    print(f"{name} -> train shape after SMOTE: {X_train_balanced.shape}")

    return variants


def main() -> None:
    # Dataset 1: asthma_disease_data.csv with target Diagnosis
    X1, y1 = load_dataset("data/asthma_disease_data.csv", "Diagnosis")

    # Dataset 2: adult23.csv with target AFNOW and required label cleanup
    X2_raw, y2_raw = load_dataset("data/adult23.csv", "AFNOW")
    df2 = X2_raw.copy()
    df2["AFNOW"] = y2_raw
    df2 = df2[~df2["AFNOW"].isin([7, 9])].copy()
    df2["AFNOW"] = df2["AFNOW"].map({1: 1, 2: 0})
    df2 = df2.dropna(subset=["AFNOW"])
    X2 = df2.drop(columns=["AFNOW"])
    y2 = df2["AFNOW"].astype(int)

    variants_1 = run_pipeline("Dataset1", X1, y1)
    variants_2 = run_pipeline("Dataset2", X2, y2)

    print("\n------ FINAL DATASET SHAPES (8 TOTAL) ------")
    for variant_name in ["WOS", "WS", "WPCA-WOS", "WPCA-WS"]:
        print(f"Dataset1 {variant_name}: {variants_1[variant_name].shape}")
    for variant_name in ["WOS", "WS", "WPCA-WOS", "WPCA-WS"]:
        print(f"Dataset2 {variant_name}: {variants_2[variant_name].shape}")


if __name__ == "__main__":
    main()
