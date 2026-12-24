from catboost import CatBoostClassifier
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

# 439 boyutlu gercek dunya verisinde tek bir mimariye guvenmek risklidir.
# v1.0.0'daki sentetik veride sampiyon olan Logistic Regression, gercek verideki karmasik
# ve dogrusal olmayan iliskilerde cok geride kaldi (0.1315 PR-AUC). buna karsilik
# yaprak bazli derinlesen LightGBM ve simetrik agac kuran CatBoost sahada liderligi aldi.
# yuzde 3.5'lik nadir suclari kacirmamak icin ucunu de dengeli sinif agirliklariyla egitiyoruz.


def create_v2_models(seed_value: int = 42):
  lgb_model = lgb.LGBMClassifier(
      n_estimators=300,
      learning_rate=0.05,
      class_weight="balanced",
      random_state=seed_value,
      n_jobs=-1,
      verbose=-1,
  )
  cb_model = CatBoostClassifier(
      iterations=400,
      learning_rate=0.08,
      auto_class_weights="Balanced",
      random_seed=seed_value,
      verbose=0,
  )
  lr_model = LogisticRegression(
      max_iter=300,
      class_weight="balanced",
      random_state=seed_value,
  )
  return lgb_model, cb_model, lr_model
