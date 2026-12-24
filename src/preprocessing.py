import gc
import numpy as np
import pandas as pd


def load_and_split_ieee_cis(
    transaction_path: str, identity_path: str, train_ratio: float = 0.70
):
  # gercek hayatta dolandiricilik zamanla evrilir. veriyi rastgele (random split) bolmek
  # modele gelecegin kopyasini vermektir. bu yuzden kronolojik duvar oruyoruz.
  tx = pd.read_csv(transaction_path)
  id_df = pd.read_csv(identity_path)

  # kimlik bilgisi olmayan islemleri kaybetmemek icin left join sart
  df = tx.merge(id_df, on='TransactionID', how='left')
  del tx, id_df
  gc.collect()

  # zaman akisini bozmamak icin eskiden yeniye sirala
  df = df.sort_values('TransactionDT', ascending=True).reset_index(drop=True)

  # 64-bit ondalik sayilar 590 bin satirda RAM'i sisirir; hassasiyet kaybetmeden 32-bit'e indiriyoruz
  for col in df.select_dtypes(include=['float64']).columns:
    df[col] = df[col].astype('float32')

  # ilk %70 gecmis (egitim), son %30 hic gorulmemis gelecek (test)
  split_idx = int(len(df) * train_ratio)
  train_df = df.iloc[:split_idx].copy()
  test_df = df.iloc[split_idx:].copy()

  del df
  gc.collect()
  return train_df, test_df


def encode_categoricals_zero_leakage(
    X_train: pd.DataFrame, X_test: pd.DataFrame
):
  # metin kategorilerinin frekans haritasi sadece gecmis (X_train) icinden cikarilir.
  # gelecekte ilk kez gorulen bir kategori cikarsa gecmiste hic gorulmedigi icin 0 atanir.
  cat_cols = X_train.select_dtypes(
      include=['object', 'category']
  ).columns.tolist()
  for col in cat_cols:
    freq_map = X_train[col].astype(str).fillna('Missing').value_counts()
    X_train[col] = (
        X_train[col].astype(str).fillna('Missing').map(freq_map).astype('float32')
    )
    X_test[col] = (
        X_test[col]
        .astype(str)
        .fillna('Missing')
        .map(freq_map)
        .fillna(0)
        .astype('float32')
    )
  return X_train, X_test


def scale_in_place_robust(X_train: pd.DataFrame, X_test: pd.DataFrame):
  # hazir scaler fonksiyonlari arka planda float64 kopya acip 12.7 GB RAM sinirini patlatti.
  # bu yuzden sutun sutun yerinde (in-place) medyan doldurma + IQR olcekleme yaparak
  # ekstra bellek tuketimini sifira indiriyoruz.
  for col in X_train.columns:
    median_val = X_train[col].median()
    if np.isnan(median_val):
      median_val = 0.0
    q25 = X_train[col].quantile(0.25)
    q75 = X_train[col].quantile(0.75)
    iqr = (q75 - q25) if (q75 - q25) > 0 else 1.0

    X_train[col] = ((X_train[col].fillna(median_val) - median_val) / iqr).astype(
        'float32'
    )
    X_test[col] = ((X_test[col].fillna(median_val) - median_val) / iqr).astype(
        'float32'
    )
  return X_train, X_test

