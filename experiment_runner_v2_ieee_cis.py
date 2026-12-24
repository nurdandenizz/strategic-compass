import gc
from sklearn.metrics import average_precision_score, roc_auc_score
from src.decision_engine import (
    calculate_financial_loss,
    calibrate_prior_probabilities,
    evaluate_dynamic_bayes_and_quota,
)
from src.meta_router import simulate_temporal_meta_router
from src.missing_pattern_engine import discover_missing_signals
from src.models_v2_ieee_cis import create_v2_models
from src.preprocessing import (
    encode_categoricals_zero_leakage,
    load_and_split_ieee_cis,
    scale_in_place_robust,
)

# 590 bin gercek banka islemini uctan uca isleyen ana deney motoru.
# rastgele veri bolmek yerine kronolojik zaman duvari orer, sadece gecmisten ogrenilen
# bosluk sinyallerini cikarir, modelleri yaristirir ve gercek dolar kaybini olcer.


def run_v2_pipeline(
    tx_path: str = "data/train_transaction.csv",
    id_path: str = "data/train_identity.csv",
    review_cost: float = 15.0,
):
  # 1. gelecekten tek bir bilgi bile sizmamasi icin veriyi %70 gecmis / %30 gelecek olarak bol
  print("1. Loading & applying Chronological Temporal Wall (70/30)...")
  train_df, test_df = load_and_split_ieee_cis(
      tx_path, id_path, train_ratio=0.70
  )

  # 2. sadece gecmis veriye bakarak dolandiriciligi ele veren 8 bosluk sinyalini cikar
  print("2. Discovering bidirectional missingness flags (Train only)...")
  golden_cols, _ = discover_missing_signals(train_df)
  for col in golden_cols:
    train_df[f"{col}_is_missing"] = train_df[col].isna().astype("int8")
    test_df[f"{col}_is_missing"] = test_df[col].isna().astype("int8")

  drop_cols = ["isFraud", "TransactionID", "TransactionDT"]
  X_train = train_df.drop(columns=drop_cols).copy()
  y_train = train_df["isFraud"].values.copy()
  X_test = test_df.drop(columns=drop_cols).copy()
  y_test = test_df["isFraud"].values.copy()
  test_amounts = test_df["TransactionAmt"].values.copy()

  # 12.7 GB RAM sinirini asmamak icin isi biten dev ham tablolari bellekten hemen temizle
  del train_df, test_df
  gc.collect()

  # 3. metin kategorilerini sizintisiz frekans kodlamasiyla sayiya cevir
  print("3. Encoding categoricals (Zero Leakage)...")
  X_train, X_test = encode_categoricals_zero_leakage(X_train, X_test)

  # 4. agac modelleri NaN degerleri dogal isledigi icin olcekleme yapmadan once egitilir.
  # scale_in_place_robust matrisi yerinde degistirdigi icin Logistic Regression en sona birakilir.
  print("4. Training Heavyweight Model Pool...")
  lgb_model, cb_model, lr_model = create_v2_models(seed_value=42)

  lgb_model.fit(X_train, y_train)
  lgb_raw_p = lgb_model.predict_proba(X_test)[:, 1]

  cb_model.fit(X_train, y_train)
  cb_raw_p = cb_model.predict_proba(X_test)[:, 1]

  X_train, X_test = scale_in_place_robust(X_train, X_test)
  lr_model.fit(X_train, y_train)
  lr_raw_p = lr_model.predict_proba(X_test)[:, 1]

  for name, prob in [
      ("LightGBM", lgb_raw_p),
      ("CatBoost", cb_raw_p),
      ("LogisticRegression", lr_raw_p),
  ]:
    print(
        f"{name:20s} | ROC-AUC: {roc_auc_score(y_test, prob):.4f} | PR-AUC:"
        f" {average_precision_score(y_test, prob):.4f}"
    )

  # 5. dengeli agirlik (balanced) sismesi kalibre edildikten sonra gercek dolar kaybi olculur
  print("\n5. Calibrating probabilities & evaluating Bayes Decision Engine...")
  true_prior = float(y_train.mean())
  lgb_p = calibrate_prior_probabilities(lgb_raw_p, true_prior)
  cb_p = calibrate_prior_probabilities(cb_raw_p, true_prior)
  lr_p = calibrate_prior_probabilities(lr_raw_p, true_prior)

  baseline_loss, _ = calculate_financial_loss(
      y_test, lgb_p, 0.50, test_amounts, review_cost
  )
  results = evaluate_dynamic_bayes_and_quota(
      y_test, lgb_p, cb_p, test_amounts, review_cost, quota_percentile=0.99
  )

  print(f"Standard 0.50 Threshold Loss : ${baseline_loss:,.2f}")
  print(
      f"Dynamic Bayes Risk Loss      : ${results['bayes_total_loss']:,.2f}"
  )
  print(
      f"Bayes + 1% Value Quota Loss  : ${results['quota_total_loss']:,.2f}"
  )
  print(
      "Net Savings (vs Standard)    :"
      f" +${baseline_loss - results['quota_total_loss']:,.2f}"
  )

  # 6. 6 gelecek zaman diliminde saldiri kaymalarini ve otonom yonlendiriciyi test et
  print("\n6. Simulating Temporal Concept Drift Meta-Router...")
  router_history = simulate_temporal_meta_router(
      y_test, lgb_p, cb_p, lr_p, test_amounts, n_windows=6, review_cost=review_cost
  )
  total_router = sum(w["routed_loss"] for w in router_history)
  print(f"Autonomous Meta-Router Total Loss (6 Windows): ${total_router:,.2f}")


if __name__ == "__main__":
  run_v2_pipeline()
