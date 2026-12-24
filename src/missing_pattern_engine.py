from catboost import CatBoostClassifier
import lightgbm as lgb
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest


def discover_missing_signals(
    train_df: pd.DataFrame,
    min_support: int = 50,
    high_lift: float = 1.50,
    low_lift: float = 0.65,
    fdr_alpha: float = 0.05,
):
  # eksik veriyi (NaN) korlemesine medyanla doldurmak bilgiyi yok eder.
  # bazen formda bir kutunun bos birakilmasi icindeki sayidan daha guclu bir davranis sinyalidir.
  # gelecekten tek bir bit bile sizmamasi icin tarama sadece gecmis veride (train_df) yapilir.
  missing_map = train_df.isna().astype('int8')
  drop_cols = ['isFraud', 'TransactionID', 'TransactionDT']
  X_miss = missing_map.drop(columns=drop_cols)
  y_target = train_df['isFraud']

  # tek bir algoritmanin kor noktasina takilmamak icin iki farkli agac mimarisi kullaniyoruz.
  # yaprak bazli derinlesen LightGBM ve simetrik agac kuran CatBoost adaylari ayri ayri tarar.
  lgb_expert = lgb.LGBMClassifier(
      n_estimators=100, random_state=42, n_jobs=-1, verbose=-1
  )
  lgb_expert.fit(X_miss, y_target)
  lgb_imp = pd.Series(
      lgb_expert.feature_importances_, index=X_miss.columns
  ).sort_values(ascending=False)
  lgb_candidates = lgb_imp[lgb_imp > 0].head(30).index.tolist()

  cb_expert = CatBoostClassifier(iterations=150, random_seed=42, verbose=0)
  cb_expert.fit(X_miss, y_target)
  cb_imp = pd.Series(
      cb_expert.get_feature_importance(), index=X_miss.columns
  ).sort_values(ascending=False)
  cb_candidates = cb_imp[cb_imp > 0].head(30).index.tolist()

  # iki uzmanin buldugu adaylari birlestirip (OR) tekrar edenleri temizle
  union_candidates = sorted(list(set(lgb_candidates) | set(cb_candidates)))

  # agaclarin ezberledigi tesadufi bosluklari elemek icin istatistiksel denetim uyguluyoruz.
  # cift yonlu bakmamizin sebebi sahada sasirtici bir bulgu yakalamamiz:
  # addr1 gibi adres bosluklari sucu 3.22 kat artirirken, M4 gibi alanlarin bos olmasi
  # riski %51 dusuruyor (guvenilir musteri sinyali).
  total_n = len(y_target)
  total_fraud = y_target.sum()
  base_rate = total_fraud / total_n

  records = []
  for col in union_candidates:
    miss_mask = X_miss[col] == 1
    n_miss = int(miss_mask.sum())
    n_present = total_n - n_miss
    if n_miss == 0 or n_present == 0:
      continue

    k_miss = int(y_target[miss_mask].sum())
    k_present = int(total_fraud - k_miss)
    lift = (k_miss / n_miss) / base_rate
    _, p_val = proportions_ztest([k_miss, k_present], [n_miss, n_present])

    records.append({
        'column': col,
        'missing_count': n_miss,
        'lift': round(lift, 2),
        'raw_p': p_val,
    })

  # 40+ sutunu ayni anda test ederken tesadufen anlamli cikanlari (false discovery) yakalamak icin BH-FDR duzeltmesi
  judge_df = pd.DataFrame(records)
  _, judge_df['fdr_p'], _, _ = multipletests(judge_df['raw_p'], method='fdr_bh')

  approved_df = judge_df[
      (judge_df['missing_count'] >= min_support)
      & (judge_df['fdr_p'] < fdr_alpha)
      & ((judge_df['lift'] >= high_lift) | (judge_df['lift'] <= low_lift))
  ].sort_values(by='lift', ascending=False)

  return approved_df['column'].tolist(), approved_df
