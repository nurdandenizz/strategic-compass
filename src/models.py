from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# model genel bakışı:
# - Logistic Regression: Doğrusal denklemlere dayalı lineer model.
# - Decision Tree: Basit evet/hayır ayrımları kullanan tekil kural tabanlı model.
# - Random Forest: Birden fazla karar ağacını çoğunluk oylamasıyla birleştiren topluluk (ensemble) modeli.
#
# neden bu 3 model?
# 50 pertürbasyon turu boyunca onlarca model çalıştırmak CPU ve bellek israfına yol açardı.
# bu üç model tamamen farklı matematiksel yapılara sahip olduğu için aynı veri seti üzerinde
# net ve dengeli bir karşılaştırma imkanı sunar.


def create_decision_tree_model(seed_value: int) -> DecisionTreeClassifier:
  """
    tek bir Decision Tree (Karar Ağacı) sınıflandırıcısı oluşturur.
    - max_depth=5: eğitim verisini ezberlemeyi (overfitting) önler.
    - güçlü yönü: çok hızlıdır ve yorumlanması kolaydır.
    - zayıf yönü: yüksek varyanslıdır; verideki küçük değişikliklere karşı hassastır.
    """
  model = DecisionTreeClassifier(max_depth=5, random_state=seed_value)
  return model


def create_random_forest_model(seed_value: int) -> RandomForestClassifier:
  """
    50 bağımsız ağaçtan oluşan bir random forest modeli oluşturur.
    - güçlü yönü: kararsızlığı azaltır; birden fazla ağaç tekil hataları düzeltir.
    - zayıf yönü: tekil modellere kıyasla daha fazla CPU ve RAM kullanır.
    """
  model = RandomForestClassifier(
      n_estimators=50, max_depth=5, random_state=seed_value
  )
  return model


def create_logistic_regression_model(seed_value: int) -> LogisticRegression:
  """
    lineer bir logistic regression modeli oluşturur.
    - max_iter=1000: çözücüye en iyi karar sınırını bulması için yeterli adım tanır.
    - güçlü yönü: veri değişimlerine karşı çok kararlıdır; minimum kaynak tüketir.
    - zayıf yönü: karmaşık ve doğrusal olmayan dolandırıcılık örüntülerini yakalayamaz.
    """
  model = LogisticRegression(random_state=seed_value, max_iter=1000)
  return model
