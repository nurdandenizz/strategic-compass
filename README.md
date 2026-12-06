# strategic-compass

> **Guide:** This repository is structured into two layers: [**Part I (Philosophy & Core Logic)**](#part-i-philosophy--core-logic) explains the intuitive reasoning and real-world risk strategy, while [**Part II (Academic & Mathematical Architecture)**](#part-ii-academic--mathematical-architecture) covers the formal equations, stress-test mechanics, and benchmark results.

> **Rehber:** Bu depo iki katmandan oluşur: [**1. Bölüm (Felsefe ve Temel Mantık)**](#1-bölüm-felsefe-ve-temel-mantık) sezgisel gerekçeleri ve gerçek dünya risk stratejisini açıklarken, [**2. Bölüm (Akademik ve Matematiksel Mimari)**](#2-bölüm-akademik-ve-matematiksel-mimari) formülleri, stres testi mekanizmasını ve deney sonuçlarını içerir.


---

## Part I: Philosophy & Core Logic

**Strategic Compass** is a domain-agnostic decision framework designed for environments where human behavior shifts continuously (*temporal concept drift*)—testing models not on deceptive surface accuracy, but on root causes and real-world risk. When error costs are unequal, ignoring that asymmetry is costly; because no system is infallible, **we deliberately choose which mistake the model should favor (*Bayes Minimum Risk*)**. By replacing the blind `0.50` cutoff with a cost-calibrated threshold (`0.0476` via `C_FP / (C_FP + C_FN)`, balancing a recoverable `$1` false alarm against a `$20` missed fraud), we prevent silent financial losses. This same decision logic directly transfers to any critical domain with severe, unequal error costs—from catching a life-threatening diagnosis in medicine to preventing a major data breach in cybersecurity.

To separate true learning from memorization, models are trained on a strict chronological split (`750` train / `250` unseen future test) and challenged across `50` *bootstrap* scenarios—because **a model that keeps changing its answer across 50 variations has memorized rather than learned**. At the same time, a `50%` midpoint prediction does not always mean a broken model; sometimes the data itself is inherently ambiguous. Our mutual information (*BALD*) entropy gap (`total_entropy - mean_round_entropy`) explicitly separates **inherent data noise (*aleatoric uncertainty*) from genuine model confusion (*epistemic instability*)**.

Benchmarking three distinct mathematical architectures reveals why internal mechanics matter more than complexity:
* **Decision Tree (Rigid Boundaries):** Splits data with strict yes/no rules, turning brittle (*high variance*) and unpredictable when real-world patterns drift.
* **Random Forest (Uncoordinated Crowd):** Uses 50 trees inspecting different slices independently (*bagging*) without interactive consensus—proving that crowd size alone does not guarantee reliable decisions.
* **Logistic Regression (Balanced Adaptability — Champion):** Separates data with a smooth, balanced linear boundary that adapts cleanly over time; evaluated under our composite risk score (`Net Loss + Instability × 50`), it achieves the lowest instability (`0.0090`) and minimum net financial loss (`$29.0`).

---

## 1. Bölüm: Felsefe ve Temel Mantık

**Strategic Compass**, teknolojinin ve insan davranışlarının sürekli değiştiği (*temporal concept drift*) bir dünyada, modelleri yüzeysel doğruluk skorlarıyla değil kök nedenleri ve gerçek riskleriyle sınayan, her alana uyarlanabilir bir karar pusulasıdır. Hataların bedelinin eşit olmadığı kritik sistemlerde bunu göz ardı etmek büyük bir kayıptır; hiçbir sistem mükemmel olamayacağı için, sistem hata yapacaksa **hangi hataya daha yatkın olacağını maliyet hesabıyla (*Bayes Minimum Risk*) biz seçeriz**. Bu doğrultuda, körlemesine bırakılan `0.50` karar sınırı yerine, masum müşteriyi kırmanın telafi edilebilir bedeli (`1$`) ile hırsızı kaçırmanın ağır bedelini (`20$`) dengeleyen `0.0476` eşiğini (`C_FP / (C_FP + C_FN)`) kullanarak büyük kayıpların önüne geçeriz. Bu aynı karar mantığı; tıpta ciddi bir hastalığı gözden kaçırmaktan siber güvenlikte büyük bir veri sızıntısını önlemeye kadar, hataların ağır ve eşitsiz bedeller taşıdığı her kritik alana doğrudan uyarlanabilir.


Ezberleyen modelleri gerçek öğrenenlerden ayırmak için, verileri kesin bir zaman duvarıyla böler (`750` eğitim / `250` hiç görülmemiş gelecek testi) ve eğitim senaryolarını `50` kez *bootstrap* ile esnetiriz; çünkü **aynı soruya 50 farklı denemede sürekli değişen cevaplar veren bir model konuyu öğrenmemiş, ezberlemiş ve güvensizdir**. Bununla birlikte, bir algoritmanın tam ortalarda (`%50` civarında) olasılık vermesi her zaman sistemin bozuk olduğu anlamına gelmez; bazen verinin kendisi yeterince bilgi barındırmayan bulanık bir veridir. Kurduğum karşılıklı bilgi (*Mutual Information / BALD*) ve entropi farkı formülü (`total_entropy - mean_round_entropy`), **verinin kendi bulanıklığı (*aleatoric uncertainty*) ile modelin kendi bilgisizliğini (*epistemic instability*) birbirinden net biçimde ayırır.**

Farklı matematiksel yapılara sahip üç algoritmayı yarıştırdığımızda, iç mekanizmalarının zamana karşı nasıl tepki verdiğini net biçimde gördük:
* **Decision Tree (Keskin Kuralcılık):** Veriyi katı "evet/hayır" sınırlarıyla böldüğü için koşulların değiştiği karmaşık sistemlerde aşırı kırılgan (*high variance*) ve öngörüsüz kalır.
* **Random Forest (Etkileşimsiz Kalabalık):** 50 ayrı ağaç verinin farklı noktalarına odaklanıp birbirleriyle etkileşime girmeden bağımsız yorum (*bagging*) yaptığı için, sırf sayıca kalabalık olmaları her zaman ortak ve doğru bir karar üretecekleri anlamına gelmez.
* **Logistic Regression (Dengeli Uyum — Şampiyon):** Veriyi ortadan yumuşak ve doğrusal bir çizgiyle ayırdığı için değişen koşullara uyum sağlar; net finansal zarar ile kararsızlık cezasını birleştiren bileşik risk skorunda (`Net Zarar + Kararsızlık × 50`), en düşük kararsızlık (`0.0090`) ve en az zararla (`$29.0`) uzun vadede ayakta kalan model olur.

![Strategic Compass Benchmark](assets/benchmark.png)

---


## Part II: Academic & Mathematical Architecture

A lightweight simulation and benchmarking tool for imbalanced fraud detection under temporal concept drift. Instead of standard accuracy metrics, it evaluates models based on epistemic instability (mutual information), asymmetric financial cost (Bayes minimum risk), and composite risk scores.

#### How It Works

- **Chronological Split with Concept Drift:** Injects a gradual temporal trend into `1,000` synthetic transactions and splits them strictly by time (`750` train / `250` test) to prevent data leakage.
- **Model Pool (`src/models.py`):** Compares Logistic Regression, Decision Tree, and Random Forest using isolated factory functions.
- **50-Round Stress Test:** Uses bootstrap resampling across `50` iterations to measure true inter-round epistemic instability (`total entropy - mean round entropy`).
- **Asymmetric Cost Filter:** Replaces the default `0.50` threshold with the Bayes minimum risk threshold (`C_FP / (C_FP + C_FN)`). With a `1:20` cost ratio (`FP = $1`, `FN = $20`), the threshold is set to `0.0476`.
- **Risk-Weighted Selection:** Combines net financial loss and instability penalty (`Net Loss + Instability × 50`) into a composite risk score to dynamically select the champion model.

#### Structure

```text
strategic-compass/
├── assets/
│   └── benchmark.png
├── data/
├── src/
│   ├── __init__.py
│   └── models.py
├── experiment_runner.py
├── requirements.txt
└── README.md
```


#### Benchmark Output

Results from a 50-round run with a `1:20` cost ratio (threshold = `0.0476`, instability penalty = `50.0`):

| Model | Epistemic Instability | False Positives | Missed Frauds | Net Loss | Composite Risk |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.0090** | **29** | **0** | **\$29.0** | **29.45** |
| Decision Tree | 0.0934 | 33 | 1 | \$53.0 | 57.67 |
| Random Forest | 0.0118 | 40 | 1 | \$60.0 | 60.59 |

Logistic Regression achieved both the lowest epistemic instability (`0.0090`) and the lowest net financial loss (`$29.0`) under temporal concept drift, making it the selected champion model.

#### Usage

```bash
pip install -r requirements.txt
python experiment_runner.py --rounds 50 --fn-cost 20 --fp-cost 1
```

---

## 2. Bölüm: Akademik ve Matematiksel Mimari 

Zamansal kayma (*concept drift*) içeren dengesiz finansal sahtekarlık (*fraud*) tespiti için hafif bir simülasyon ve kıyaslama aracıdır. Standart doğruluk metrikleri yerine, modelleri epistemik kararsızlık (*mutual information*), asimetrik finansal maliyet (*Bayes minimum risk*) ve bileşik risk skoru üzerinden değerlendirir.

#### Nasıl Çalışır?

- **Zamansal Kaymalı Kronolojik Bölme:** `1.000` sentetik işleme kademeli bir zaman trendi ekler ve veri sızıntısını önlemek için zamana göre kesin olarak böler (`750` eğitim / `250` test).
- **Model Havuzu (`src/models.py`):** Logistic Regression, Decision Tree ve Random Forest modellerini izole fabrika fonksiyonları kullanarak kıyaslar.
- **50 Turluk Stres Testi:** Turlar arası gerçek epistemik kararsızlığı (`toplam entropi - tur içi ortalama entropi`) ölçmek için `50` iterasyon boyunca bootstrap örnekleme kullanır.
- **Asimetrik Maliyet Süzgeci:** Varsayılan `0.50` eşiğini Bayes minimum risk eşiği (`C_FP / (C_FP + C_FN)`) ile değiştirir. `1:20` maliyet oranında (`FP = $1`, `FN = $20`) eşik değeri `0.0476` olarak ayarlanır.
- **Risk Dengeli Seçim:** Net finansal zarar ile kararsızlık cezasını (`Net Zarar + Kararsızlık × 50`) tek bir bileşik risk skorunda birleştirerek lider modeli dinamik olarak seçer.

#### Yapı

```text
strategic-compass/
├── assets/
│   └── benchmark.png
├── data/
├── src/
│   ├── __init__.py
│   └── models.py
├── experiment_runner.py
├── requirements.txt
└── README.md
```


#### Benchmark Çıktısı

`1:20` maliyet oranı ile 50 turluk çalıştırma sonuçları (eşik = `0.0476`, kararsızlık cezası = `50.0`):

| Model | Epistemik Kararsızlık | Yanlış Alarmlar | Kaçırılan Sahtekarlık | Net Zarar | Bileşik Risk |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.0090** | **29** | **0** | **\$29.0** | **29.45** |
| Decision Tree | 0.0934 | 33 | 1 | \$53.0 | 57.67 |
| Random Forest | 0.0118 | 40 | 1 | \$60.0 | 60.59 |

Zamansal kayma altında Logistic Regression hem en düşük epistemik kararsızlığa (`0.0090`) hem de en düşük net finansal zarara (`$29.0`) ulaşarak lider model olarak seçilmiştir.

#### Kullanım

```bash
pip install -r requirements.txt
python experiment_runner.py --rounds 50 --fn-cost 20 --fp-cost 1
```


