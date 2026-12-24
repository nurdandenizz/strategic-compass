# strategic-compass

> **Engineering Notes:** For detailed field findings, broken assumptions, and step-by-step design decisions from `v1.0.0` to `v2.0.0`, see **[CHANGELOG.md](CHANGELOG.md)**.
>
> **Mühendislik Notları:** `v1.0.0`'dan `v2.0.0`'a geçişte sahada yakalanan bulgular ve adım adım karar gerekçeleri için **[CHANGELOG.md](CHANGELOG.md)** dosyasını inceleyin.

---

## English Overview: How It Works & Mathematical Architecture

**Strategic Compass** is a fraud decision engine built on a simple real-world rule: **missing a \$2,000 theft and blocking a \$10 coffee purchase do not carry the same cost.** In environments where attacker behavior shifts continuously (*temporal concept drift*), standard accuracy metrics hide silent financial losses. To prevent data leakage, the system enforces a strict **Chronological Temporal Wall** (training only on the past, testing strictly on the unseen future) and optimizes directly for net dollar loss.

### Core Mechanism & Formulas
1. **Reading the Silence (`src/missing_pattern_engine.py`):** Instead of blindly filling missing fields (`NaN`) with averages, two independent tree models (`LightGBM` + `CatBoost`) scan binary missingness masks on past data. A 4-stage statistical judge (`Support ≥ 50`, `Bidirectional Lift ≥ 1.50 or ≤ 0.65`, `Two-Proportion Z-Test`, `Benjamini-Hochberg FDR < 0.05`) filters out noise and keeps **8 proven behavioral flags** (e.g., missing `addr1` increases fraud risk by **3.22x**, while missing `M4` cuts risk by **51%**).
2. **Bayesian Prior Calibration (`src/decision_engine.py`):** Training with `class_weight="balanced"` inflates predicted probabilities. Before making cost decisions, outputs are calibrated back to the true historical fraud rate (π ≈ 0.035):
   \[P_{\text{calibrated}} = \frac{p \cdot \pi}{p \cdot \pi + (1 - p) \cdot (1 - \pi)}\]
3. **Dynamic Bayes Minimum Risk Threshold:** Replaces the rigid `0.50` cutoff with a transaction-specific threshold balancing fixed manual review cost (\(C_{\text{FP}} = \$15\)) against potential stolen amount:
   \[T = \frac{C_{\text{FP}}}{C_{\text{FP}} + \text{TransactionAmt}}\]
4. **Value-Weighted 1% Human Abstain Quota:** When `LightGBM` and `CatBoost` disagree on high-value transactions, the model refuses to guess. Only the top **1%** highest-risk cases (\(\text{Risk} = \vert P_{\text{LGB}} - P_{\text{CB}} \vert \times \text{TransactionAmt}\)) are routed to human analysts.
5. **Concept Drift Meta-Router (`src/meta_router.py`):** Across chronological future windows, realized dollar loss is tracked continuously, dynamically switching traffic between `LightGBM` and `CatBoost` as fraud patterns evolve.

### Benchmark Results (`v1.0.0` Synthetic -> `v2.0.0` Real-World IEEE-CIS)
* **`v1.0.0` (1,000 Synthetic Rows, 50 Bootstrap Rounds):** `Logistic Regression` achieved the lowest epistemic instability (`0.0090`) and minimum loss (`$29.0`) under linear drift ([assets/benchmark.png](assets/benchmark.png)).
* **`v2.0.0` (590,540 Real IEEE-CIS Transactions, 439 Features):** Non-linear real-world complexity shifted leadership to **LightGBM (`0.9038 ROC-AUC`)** and **CatBoost (`0.8999 ROC-AUC`)**, saving **+\$451.6K** across `177,162` unseen future transactions.

![Strategic Compass v2.0.0 Benchmark](assets/benchmark_v2.png)

| Decision Strategy (`v2.0.0` — 177,162 Future Transactions) | Total Loss (\$) | Missed Fraud (\$) | Net Savings |
| :--- | :---: | :---: | :---: |
| **Standard 0.50 Threshold (Calibrated LightGBM)** | `$835,905.19` | `$826,645.19` | Baseline |
| **Bayes Risk + 5% Blind Uncertainty Quota** | `$440,327.47` | `$248,222.47` | `+$395,577.72` |
| **Bayes Risk + 1% Value-Weighted Quota** | `$390,245.06` | `$275,920.06` | **`+$445,660.13`** |
| **Dynamic Bayes Minimum Risk** | **`$384,288.34`** | `$292,503.34` | **`+$451,616.85`** |

---

## Türkçe Özet: Sistem Mantığı ve Matematiksel Mimari

**Strategic Compass**, gerçek dünyadaki basit ama kritik bir kurala dayanır: **2.000 dolarlık bir hırsızlığı kaçırmakla, 10 dolarlık bir kahve ödemesini yanlışlıkla durdurmanın bedeli aynı değildir.** Saldırı yöntemlerinin sürekli değiştiği (*temporal concept drift*) ortamlarda standart doğruluk skorları gizli finansal kayıpları saklar. Veri sızıntısını önlemek için sistem kesin bir **Kronolojik Zaman Duvarı** kurar (yalnızca geçmişten öğrenir, hiç görülmemiş gelecekte sınanır) ve doğrudan net dolar kaybını en aza indirmeye odaklanır.

### Temel Mekanizma ve Formüller
1. **Sessizliği Okuma (`src/missing_pattern_engine.py`):** Formda boş bırakılan alanları (`NaN`) ortalamayla doldurup davranışı silmek yerine, iki farklı ağaç modeli (`LightGBM` + `CatBoost`) geçmiş verideki boşluk haritasını tarar. 4 aşamalı istatistik hakemi (`Benjamini-Hochberg FDR < 0.05`) rastgele gürültüyü eleyerek **8 kanıtlanmış sinyali** seçer (`addr1` boşluğu hırsızlık riskini **3,22 kat** artırırken, `M4` boşluğu riski **%51** düşürür).
2. **Bayes Prior Kalibrasyonu (`src/decision_engine.py`):** Dengeli sınıf ağırlığı (`balanced`) nedeniyle yapay olarak şişen olasılıklar, maliyet hesabından önce gerçek tarihsel suç oranına (π ≈ 0.035) geri çekilir:
   \[P_{\text{calibrated}} = \frac{p \cdot \pi}{p \cdot \pi + (1 - p) \cdot (1 - \pi)}\]
3. **Dinamik Bayes Minimum Risk Eşiği:** Körlemesine kullanılan `0.50` sınırı yerine, sabit inceleme maliyetini (\(C_{\text{FP}} = \$15\)) işlem tutarıyla dengeleyen dinamik eşik uygulanır:
   \[T = \frac{C_{\text{FP}}}{C_{\text{FP}} + \text{TransactionAmt}}\]
4. **Tutar Ağırlıklı %1 İnsan Onayı:** `LightGBM` ve `CatBoost` yüksek tutarlı bir işlemde birbiriyle çeliştiğinde sistem kumar oynamaz; risk skoru (\(\vert P_{\text{LGB}} - P_{\text{CB}} \vert \times \text{TransactionAmt}\)) en yüksek olan **%1'lik** dilim insan analistine devredilir.
5. **Concept Drift Meta-Router (`src/meta_router.py`):** Gelecek zaman pencerelerinde gerçekleşen dolar kaybını izleyerek saldırı örüntüleri değiştikçe trafiği otonom olarak `LightGBM` ve `CatBoost` arasında kaydırır.

---

## Structure / Proje Yapısı

```text
strategic-compass/
├── assets/
│   ├── benchmark.png                     # v1.0.0 Synthetic Proof-of-Concept visual
│   └── benchmark_v2.png                  # v2.0.0 IEEE-CIS 590K Real-World visual (300 DPI)
├── data/                                 # Local dataset directory (gitignored)
├── src/
│   ├── __init__.py
│   ├── models.py                         # v1.0.0 Synthetic model pool
│   ├── models_v2_ieee_cis.py             # v2.0.0 Real-world LightGBM, CatBoost & LR pool
│   ├── missing_pattern_engine.py         # v2.0.0 Dual-model + FDR missingness discovery
│   ├── preprocessing.py                  # v2.0.0 Zero-leakage encoding & RAM-safe scaling
│   ├── decision_engine.py                # v2.0.0 Prior calibration, Bayes Risk & 1% Value Quota
│   └── meta_router.py                    # v2.0.0 Temporal Concept Drift autonomous router
├── experiment_runner.py                  # v1.0.0 Synthetic benchmark runner
├── experiment_runner_v2_ieee_cis.py      # v2.0.0 End-to-end IEEE-CIS benchmark runner
├── CHANGELOG.md                          # Detailed field notes & v1 -> v2 evolution
├── requirements.txt
└── README.md
```

---

## Usage / Kullanım

```bash
# Install dependencies / Bağımlılıkları yükleyin
pip install -r requirements.txt

# Run v1.0.0 Synthetic Proof-of-Concept (1,000 rows)
python experiment_runner.py --rounds 50 --fn-cost 20 --fp-cost 1

# Run v2.0.0 Real-World IEEE-CIS Pipeline (590,540 rows — place Kaggle CSVs in data/)
python experiment_runner_v2_ieee_cis.py
```
