import numpy as np
from src.decision_engine import calculate_financial_loss


def simulate_temporal_meta_router(
    y_true: np.ndarray,
    lgb_probs: np.ndarray,
    cb_probs: np.ndarray,
    lr_probs: np.ndarray,
    amounts: np.ndarray,
    n_windows: int = 6,
    review_cost: float = 15.0,
):
  # dolandiricilik oruntuleri zamanla kaydigi icin (concept drift) sahada tek bir modele bagli kalmak risklidir.
  # teoride "guvenli liman" olarak dusundugumuz Logistic Regression gercek veride cok yuksek zarar
  # yazdirdigi icin hakem denetiminde hic secilmedi; sarsinti anlarinda guvenli liman gorevini
  # simetrik agac yapisi sayesinde CatBoost devraldi (3, 5 ve 6. pencerelerde liderligi aldi).
  windows = np.array_split(np.arange(len(y_true)), n_windows)
  active_model = "LightGBM"
  history = []

  for idx_num, idx in enumerate(windows, 1):
    amt_w = amounts[idx]
    y_w = y_true[idx]
    thresh_w = review_cost / (review_cost + amt_w)

    loss_lgb, _ = calculate_financial_loss(
        y_w, lgb_probs[idx], thresh_w, amt_w, review_cost
    )
    loss_cb, _ = calculate_financial_loss(
        y_w, cb_probs[idx], thresh_w, amt_w, review_cost
    )
    loss_lr, _ = calculate_financial_loss(
        y_w, lr_probs[idx], thresh_w, amt_w, review_cost
    )

    # gelecegi bilmedigimiz icin mevcut pencerede bir onceki dilimin kazananini kullaniyoruz.
    # bu durum liderligin sik el degistirdigi araliklarda dogal bir 1 adimlik gecikme (lag) yaratir.
    routed_loss = loss_lgb if active_model == "LightGBM" else loss_cb
    next_model = "CatBoost" if loss_cb < loss_lgb else "LightGBM"

    history.append({
        "window": idx_num,
        "active_model": active_model,
        "routed_loss": routed_loss,
        "lgb_loss": loss_lgb,
        "cb_loss": loss_cb,
        "lr_loss": loss_lr,
        "next_model": next_model,
    })
    active_model = next_model

  return history

