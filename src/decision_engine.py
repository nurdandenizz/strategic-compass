import numpy as np


def calibrate_prior_probabilities(p_balanced: np.ndarray, true_prior: float):
  # class_weight='balanced' modele sanki her 2 islemden 1'i (%50) hirsizlikmis gibi egitim verir.
  # ilk denemede bu sismis olasiliklari dogrudan bayes esigine soktugumuzda model aşırı panik yapip
  # on binlerce masum musteriye $15 inceleme faturasi kesti ve kasayi eksiye dusurdu.
  # bu yuzden ciktiları egitim setindeki gercek suc oranina (true_prior ~ %3.5) geri cekiyoruz.
  p = np.clip(p_balanced, 1e-6, 1 - 1e-6)
  return (p * true_prior) / (p * true_prior + (1.0 - p) * (1.0 - true_prior))


def calculate_financial_loss(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: np.ndarray | float,
    amounts: np.ndarray,
    review_cost: float = 15.0,
):
  # standart dogruluk (accuracy) bankanin kasasina para koymaz; asimetrik maliyet koyar.
  # hirsizi kacirmanin bedeli (FN) calinan islem tutaridir.
  # masum musteriyi durdurmanin bedeli (FP) sabit inceleme maliyetidir ($15).
  preds = (probs >= threshold).astype(int)
  fn_loss = float(amounts[(y_true == 1) & (preds == 0)].sum())
  fp_loss = float(((y_true == 0) & (preds == 1)).sum() * review_cost)
  return fn_loss + fp_loss, fn_loss


def evaluate_dynamic_bayes_and_quota(
    y_true: np.ndarray,
    lgb_probs: np.ndarray,
    cb_probs: np.ndarray,
    amounts: np.ndarray,
    review_cost: float = 15.0,
    quota_percentile: float = 0.99,
):
  # 5 dolarlik islemle 2.000 dolarlik isleme ayni 0.50 esigini koymak maliyet hatasidir.
  # T = C_FP / (C_FP + Tutar) formuluyle tutar buyudukce karar esigini otomatik asagi cekeriz.
  dynamic_threshold = review_cost / (review_cost + amounts)
  bayes_total, bayes_fn = calculate_financial_loss(
      y_true, lgb_probs, dynamic_threshold, amounts, review_cost
  )

  # iki modelin (LightGBM ve CatBoost) fikir ayriligi epistemik belirsizligi verir.
  # baslangicta sadece belirsizlige bakip en kararsiz %5'i insana yolladigimizda, kucuk tutarli
  # islemlere odenen $15 inceleme masraflari net kari 56 bin dolar eritti.
  # bu yuzden belirsizligi islem tutariyla carpip sadece en kritik %1'lik dilimi insana devrediyoruz.
  uncertainty = np.abs(lgb_probs - cb_probs)
  risk_score = uncertainty * amounts
  cutoff = np.quantile(risk_score, quota_percentile)
  routed_to_human = risk_score >= cutoff

  bayes_preds = (lgb_probs >= dynamic_threshold).astype(int)
  hybrid_fn = float(
      amounts[(y_true == 1) & (bayes_preds == 0) & (~routed_to_human)].sum()
  )
  hybrid_fp = float(
      (
          ((y_true == 0) & (bayes_preds == 1) & (~routed_to_human)).sum()
          + routed_to_human.sum()
      )
      * review_cost
  )

  return {
      "bayes_total_loss": bayes_total,
      "bayes_fn_loss": bayes_fn,
      "quota_total_loss": hybrid_fn + hybrid_fp,
      "quota_fn_loss": hybrid_fn,
  }
