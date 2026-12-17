"""Otomatisasi preprocessing dataset Breast Cancer Wisconsin (Diagnostic).

Mengonversi tahapan preprocessing dari Eksperimen_fadhil_fajri_raht1hr.ipynb
menjadi pipeline siap pakai yang menghasilkan train.csv dan test.csv.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "namadataset_raw" / "dataset.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "dataset_preprocessing"
TARGET_COL = "target"


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Membaca dataset mentah dari file CSV."""
    if not path.exists():
        raise FileNotFoundError(f"File dataset mentah tidak ditemukan: {path}")
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:
    """Menghapus duplikat, mengisi nilai kosong dengan median, dan clipping outlier IQR."""
    cleaned = df.drop_duplicates().copy()
    feature_cols = [c for c in cleaned.columns if c != target_col]

    for col in feature_cols:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    for col in feature_cols:
        q1 = cleaned[col].quantile(0.25)
        q3 = cleaned[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)

    return cleaned


def split_and_scale(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Membagi data latih/uji secara stratified lalu melakukan StandardScaler."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X.columns, index=X_test.index
    )

    train_df = X_train_scaled.copy()
    train_df[target_col] = y_train.values

    test_df = X_test_scaled.copy()
    test_df[target_col] = y_test.values

    return train_df, test_df


def run_preprocessing(
    raw_path: Path = RAW_DATA_PATH, output_dir: Path = OUTPUT_DIR
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menjalankan seluruh tahapan preprocessing dan menyimpan hasilnya ke CSV."""
    df_raw = load_raw_data(raw_path)
    df_clean = clean_data(df_raw)
    train_df, test_df = split_and_scale(df_clean)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Raw shape   : {df_raw.shape}")
    print(f"Clean shape : {df_clean.shape}")
    print(f"Train saved : {train_path} {train_df.shape}")
    print(f"Test saved  : {test_path} {test_df.shape}")
    return train_df, test_df


if __name__ == "__main__":
    run_preprocessing()
