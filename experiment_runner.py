import argparse
import os
import matplotlib.pyplot as plt
import numpy as np

from src.models import create_decision_tree_model
from src.models import create_logistic_regression_model
from src.models import create_random_forest_model


def generate_synthetic_bank_data():
  """
    simülasyon için zamansal kayma (concept drift) içeren sentetik bankacılık veri seti üretir.
    dengesiz bir dağılımı (%95 normal, %5 sahtekarlık) simüle eder
    ve sahtekarlık işlemlerine gerçekçi davranışsal sinyaller enjekte eder.
    """
  rng = np.random.default_rng(seed=42)
  total_transactions = 1000
  num_features = 10

  x = rng.standard_normal((total_transactions, num_features))
  y = rng.choice(list((0, 1)), size=total_transactions, p=list((0.95, 0.05)))

  # zamansal kayma (concept drift): işlem davranışları zaman içinde kademeli olarak kayar
  time_trend = np.linspace(0.0, 0.6, total_transactions)
  x[:, 0] += time_trend
  x[:, 1] -= time_trend * 0.5

  # sahtekarlık (y == 1) işlemlerine davranışsal anormallikler enjekte ediliyor
  fraud_indices = np.where(y == 1)[0]

  # 1. ve 2. özellikler (işlem tutarı ve hızı): sahtekarlık vakalarında daha yüksek ortalama
  x[fraud_indices, 0] += 2.2
  x[fraud_indices, 1] += 1.8

  # 3. özellik (hesap yaşı veya konum tutarlılığı): sahtekarlık vakalarında daha düşük ortalama
  x[fraud_indices, 2] -= 1.5

  return x, y


def compute_binary_entropy(prob_array):
  """shannon ikili entropi formülü: h(p) = -p*log2(p) - (1-p)*log2(1-p)"""
  p = np.clip(prob_array, 1e-15, 1.0 - 1e-15)
  return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def save_benchmark_plot(
    losses,
    composite_scores,
    instabilities,
    history_dict,
    output_path="assets/benchmark.png",
):
  os.makedirs(os.path.dirname(output_path), exist_ok=True)
  plt.style.use("seaborn-v0_8-whitegrid")
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

  order = ["lr", "dt", "rf"]
  labels = ["Logistic Regression\n(Champion)", "Decision Tree", "Random Forest"]
  net_loss_vals = [losses[k] for k in order]
  comp_risk_vals = [composite_scores[k] for k in order]

  x = np.arange(len(order))
  width = 0.35

  rects1 = ax1.bar(
      x - width / 2,
      net_loss_vals,
      width,
      label="Net Financial Loss ($)",
      color="#4A90E2",
  )
  rects2 = ax1.bar(
      x + width / 2,
      comp_risk_vals,
      width,
      label="Composite Risk Score",
      color="#1B365D",
  )

  ax1.set_title(
      "Cost & Composite Risk Comparison (Lower is Better)",
      fontsize=11,
      fontweight="bold",
  )
  ax1.set_xticks(x)
  ax1.set_xticklabels(labels, fontsize=9.5)
  ax1.set_ylabel("Cost ($) / Risk Score")
  ax1.set_ylim(0, max(comp_risk_vals) * 1.18)
  ax1.legend()

  for rect in rects1 + rects2:
    h = rect.get_height()
    ax1.annotate(
        f"{h:.1f}",
        xy=(rect.get_x() + rect.get_width() / 2, h),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
    )

  style_map = {
      "lr": {
          "label": (
              f"Logistic Regression (Instability: {instabilities['lr']:.4f})"
          ),
          "color": "#2E7D32",
      },
      "dt": {
          "label": f"Decision Tree (Instability: {instabilities['dt']:.4f})",
          "color": "#D32F2F",
      },
      "rf": {
          "label": f"Random Forest (Instability: {instabilities['rf']:.4f})",
          "color": "#F57C00",
      },
  }

  for code in order:
    round_means = history_dict[code].mean(axis=1)
    ax2.plot(
        range(1, len(round_means) + 1),
        round_means,
        label=style_map[code]["label"],
        color=style_map[code]["color"],
        linewidth=2.0,
        alpha=0.88,
    )

  ax2.set_title(
      "Inter-Round Prediction Stability (50 Bootstrap Runs)",
      fontsize=11,
      fontweight="bold",
  )
  ax2.set_xlabel("Bootstrap Round (1 to 50)")
  ax2.set_ylabel("Mean Predicted Fraud Probability")
  ax2.legend(fontsize=8.5)

  plt.tight_layout()
  plt.savefig(output_path)
  plt.close()


def main():
  # -------------------------------------------------------------------------
  # aşama 1: altyapı ve komut satırı argüman yönetimi
  # -------------------------------------------------------------------------
  parser = argparse.ArgumentParser(
      description=(
          "asymmetric financial risk and model stability benchmark platform"
          " (final)"
      ),
      formatter_class=argparse.RawTextHelpFormatter,
  )
  parser.add_argument(
      "--rounds",
      type=int,
      default=50,
      help="number of bootstrap rounds (default: 50)",
  )
  parser.add_argument(
      "--fn-cost",
      type=float,
      default=20.0,
      help="false negative cost (default: 20.0)",
  )
  parser.add_argument(
      "--fp-cost",
      type=float,
      default=1.0,
      help="false positive cost (default: 1.0)",
  )
  parser.add_argument(
      "--instability-penalty",
      type=float,
      default=50.0,
      help="epistemic instability penalty weight (default: 50.0)",
  )
  args = parser.parse_args()

  print("[INFO] Benchmark engine initialized successfully...")
  print(
      f"[INFO] Parameters -> Rounds: {args.rounds} | FN Cost: {args.fn_cost} |"
      f" FP Cost: {args.fp_cost}"
  )

  x, y = generate_synthetic_bank_data()

  # zaman duvarı: veri sızıntısını önlemek için kronolojik bölme
  x_train, x_test = x[:750], x[750:]
  y_train, y_test = y[:750], y[750:]
  print("[INFO] Temporal wall applied! Training set: 750, Test set: 250\n")

  model_pool = {
      "dt": {
          "name": "Decision Tree (Rule-Based Tree Model)",
          "func": create_decision_tree_model,
      },
      "rf": {
          "name": "Random Forest (Ensemble Tree Model)",
          "func": create_random_forest_model,
      },
      "lr": {
          "name": "Logistic Regression (Linear Parametric Model)",
          "func": create_logistic_regression_model,
      },
  }

  final_model_losses = {}
  final_model_instabilities = {}
  final_composite_scores = {}
  all_models_history = {}

  # -------------------------------------------------------------------------
  # aşama 2: monte carlo simülasyonu ve bootstrap veri pertürbasyonu
  # -------------------------------------------------------------------------
  for model_code, model_info in model_pool.items():
    model_name = model_info["name"]
    model_factory_func = model_info["func"]

    print(
        f"[!] Starting {args.rounds}-round Monte Carlo stress test for"
        f" {model_name}..."
    )
    all_rounds_probabilities = []

    for perturbation_seed in range(1, args.rounds + 1):
      rng = np.random.default_rng(seed=perturbation_seed)

      selected_indices = rng.choice(
          len(x_train), size=len(x_train), replace=True
      )
      x_train_perturbed = x_train[selected_indices]
      y_train_perturbed = y_train[selected_indices]

      model = model_factory_func(perturbation_seed)
      model.fit(x_train_perturbed, y_train_perturbed)

      round_predictions = model.predict_proba(x_test)[:, 1]
      all_rounds_probabilities.append(round_predictions)

    # -------------------------------------------------------------------------
    # aşama 3: epistemik belirsizlik (turlar arası gerçek model kararsızlığı)
    # -------------------------------------------------------------------------
    predictions_matrix = np.array(all_rounds_probabilities)
    all_models_history[model_code] = predictions_matrix
    mean_probabilities = np.mean(predictions_matrix, axis=0)

    total_entropy = compute_binary_entropy(mean_probabilities)
    mean_round_entropy = np.mean(
        compute_binary_entropy(predictions_matrix), axis=0
    )
    epistemic_instability = np.maximum(0.0, total_entropy - mean_round_entropy)

    overall_model_instability = float(np.mean(epistemic_instability))
    final_model_instabilities[model_code] = overall_model_instability

    # -------------------------------------------------------------------------
    # aşama 4: maliyete duyarlı değerlendirme (asimetrik finansal filtre)
    # -------------------------------------------------------------------------
    c_fn = args.fn_cost
    c_fp = args.fp_cost

    financial_threshold = c_fp / (c_fp + c_fn)
    financial_decisions = (mean_probabilities >= financial_threshold).astype(
        int
    )

    actual_frauds = y_test.astype(int)
    false_alarms = int(np.sum((financial_decisions == 1) & (actual_frauds == 0)))
    missed_frauds = int(
        np.sum((financial_decisions == 0) & (actual_frauds == 1))
    )
    total_financial_loss = (false_alarms * c_fp) + (missed_frauds * c_fn)

    composite_risk_score = total_financial_loss + (
        overall_model_instability * args.instability_penalty
    )

    final_model_losses[model_code] = total_financial_loss
    final_composite_scores[model_code] = composite_risk_score

    print(
        f"    [+] Optimal Threshold: {financial_threshold:.4f} | FP:"
        f" {false_alarms} | FN: {missed_frauds}"
    )
    print(
        f"    [+] Financial Loss: {total_financial_loss:.1f} USD | Epistemic"
        f" Instability: {overall_model_instability:.4f}\n"
    )

  # -------------------------------------------------------------------------
  # aşama 5: karşılaştırmalı analiz ve risk ağırlıklı model seçimi
  # -------------------------------------------------------------------------
  print("=" * 88)
  print("           OFFICIAL FINANCIAL BENCHMARK AND MODEL COMPARISON REPORT")
  print("=" * 88)

  for model_code in model_pool:
    print(
        f"MODEL: {model_code.upper():<4} | Epistemic Instability:"
        f" {final_model_instabilities[model_code]:.4f} | Financial Loss:"
        f" {final_model_losses[model_code]:>6.1f} USD | Composite Risk Score:"
        f" {final_composite_scores[model_code]:>6.2f}"
    )

  champion_model_code = min(
      final_composite_scores, key=final_composite_scores.get
  )

  print("\n[ANALYSIS RESULT AND DYNAMIC MODEL SELECTION]")
  print(f"     SELECTED CHAMPION MODEL: {model_pool[champion_model_code]['name']}")
  print("=" * 88 + "\n")
  save_benchmark_plot(
      final_model_losses,
      final_composite_scores,
      final_model_instabilities,
      all_models_history,
  )
  print("[INFO] Benchmark visualization saved to assets/benchmark.png")


if __name__ == "__main__":
  main()
