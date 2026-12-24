# v1.0.0 -> v2.0.0 Geçişinde Neler Oldu ve Neden Yaptık?

v1.0.0 sürümünde 1.000 satırlık yapay veride kurduğumuz mantığı, v2.0.0'da 590.540 gerçek banka işlemine (IEEE-CIS) taşıdık. Gerçek veriye geçince kağıt üstündeki bazı tahminler tutmadı, bazıları ise hiç beklemediğimiz sonuçlar verdi. Her adımı "neden buna ihtiyacımız var ve neyin önüne geçiyoruz?" mantığıyla kurguladık.

## 1. Yapay Veride Kazanan Model Gerçek Veride Çöktü
* **v1.0.0'da ne olmuştu:** 1.000 satırlık basit veride Logistic Regression en az zararla ($29) birinci olmuştu.
* **Gerçek veride ne oldu:** 439 sütunlu gerçek banka işlemlerinde Logistic Regression yetersiz kaldı (0.1315 PR-AUC) ve 6 zaman diliminin hiçbirinde seçilmedi.
* **Neden değiştirdik ve neyin önüne geçtik:** Tek bir modele güvenip sahada kör kalmanın önüne geçmek için ağaç tabanlı LightGBM (0.9038 ROC-AUC) ve CatBoost (0.8999 ROC-AUC) modellerini devreye aldık.

## 2. Boş Bırakılan Alanlar Hem Suçu Hem Masumiyeti Gösterdi
* **Başta ne sanıyorduk:** Formda boş bırakılan yerlerin sadece hırsızlık işareti olduğunu düşünüyorduk.
* **Gerçekte ne çıktı:** Çift yönlü test yaptığımızda şaşırtıcı bir ayrım gördük: `addr1` (adres) boşsa hırsızlık riski 3,22 kat artıyor, ama `M4` gibi bazı doğrulama alanları boşsa hırsızlık riski %51 düşüyordu.
* **Neden yaptık ve neyin önüne geçtik:** Eksik verileri medyanla doldurup bu davranışı yok etmenin ve ağaçların rastgele gürültü ezberlemesinin önüne geçmek için 4 aşamalı istatistik hakemi (FDR < 0.05) kurduk ve bu 8 boşluk sinyalini modele ekledik.

## 3. Dengeli Ağırlık (balanced) + Bayes Eşiği Kasayı Eksiye Düşürdü
* **Ne oldu:** Nadir hırsızlıkları yakalamak için modelleri `class_weight="balanced"` ile eğittik. Ama bu ayar olasılıkları fazla şişirdi. Bu şişmiş olasılıkları Bayes eşiğine sokunca sistem aşırı panik yapıp on binlerce temiz müşteriye $15 inceleme faturası kesti ve kasayı -$681.825 zarara soktu.
* **Neden yaptık ve neyin önüne geçtik:** Modelin masum müşterilere gereksiz alarm üretip bankayı inceleme faturasıyla batırmasının önüne geçmek için şişen olasılıkları gerçek suç oranına (~%3,5) geri çektik (Bayes Prior kalibrasyonu). Zarar bir anda +$451.617 net tasarrufa döndü.

## 4. Sabit %5 İnsan Kotası Kârı Eritti
* **Ne oldu:** İki modelin kararsız kaldığı en belirsiz %5 işlemi insan analistine gönderdiğimizde, 10-20 dolarlık küçük işlemler için bile $15 inceleme masrafı ödedik ve net kâr 56 bin dolar düştü.
* **Neden yaptık ve neyin önüne geçtik:** 15 dolarlık inceleme masrafını 10 dolarlık küçük işlemlere harcama hatasının önüne geçmek için belirsizliği işlem tutarıyla çarptık (`Belirsizlik x Tutar`) ve insan kotasını sadece en riskli %1'e indirdik. Bu değişiklik kasaya +$50.082 ekstra tasarruf ekledi (toplam +$445.660 net tasarruf).

## 5. Bellek (RAM) ve Zaman Duvarı
* **Zaman duvarı:** Modelin geleceği ezberleyip sahte başarı göstermesinin önüne geçmek için veriyi rastgele değil, zamana göre %70 geçmiş / %30 gelecek diye böldük.
* **12.7 GB RAM sınırı:** Hazır ölçekleme fonksiyonları arka planda kopya açıp belleği çökerttiği için tüm veriyi `float32` yaptık ve sütun sütun yerinde (in-place) ölçekleme yazdık.
* **Zaman kayması gecikmesi:** Saldırılar değiştikçe tek bir modele saplanıp kalmanın önüne geçmek için Meta-Router kurduk; trafik zamanla LightGBM'den CatBoost'a kaydı (Dilim 3, 5 ve 6). Bir önceki dilime bakıp karar verdiği için oluşan doğal 1 adımlık gecikme payıyla toplam $389.298 zarar yazdı (tek başına CatBoost'tan daha iyi).

## 6. Sistemin Baştan Sona Çalışma Mantığı

Projede atılan her adımın ne yaptığı ve neden kurgulandığı:

1. **Veriyi Zaman Duvarıyla Bölme (`src/preprocessing.py`):**
   590.540 işlem `TransactionDT` zaman damgasına göre eskiden yeniye sıralandı ve ilk %70'i eğitim, son %30'u test olarak ayrıldı. Gerçek hayatta insan davranışı ve saldırı yöntemleri zamanla değişir. Veriyi rastgele bölmek modele geleceğin kopyasını vermektir; zaman duvarı kurarak modelin geleceği görmesini (data leakage) sıfıra indirdik.

2. **Bellek (RAM) Mühendisliği (`src/preprocessing.py`):**
   Tablodaki `float64` sütunlar `float32` formatına indirildi ve hazır ölçekleyiciler yerine sütun sütun yerinde (in-place) medyan + IQR ($IQR = Q_{75} - Q_{25}$) ölçekleme yazıldı. 590.540 satır ve 439 sütunda hazır kütüphaneler arka planda `float64` kopya açarak 12.7 GB RAM sınırını çökertiyordu. Medyan ve çeyrekler açıklığı kullanarak aykırı değerlerden etkilenmeyen ve sıfır ekstra bellek kopyası üreten bir yapı kurduk.

3. **Sızıntısız Kategorik Frekans Kodlaması (`src/preprocessing.py`):**
   Metin sütunlarındaki her kategorinin görülme sıklığı (frekansı) sadece eğitim setinden hesaplandı; test setinde ilk kez görülen kategorilere `0` atandı. Test setinin istatistiğini eğitime karıştırmamak için frekans haritasını geçmişle sınırladık ve gelecekte ilk kez çıkan bir kategorinin geçmişte hiç görülmediğini modele `0` değeriyle bildirdik.

4. **İki Rakip Algoritma + İstatistik Hakemiyle Boşluk Keşfi (`src/missing_pattern_engine.py`):**
   Sadece eğitim verisinin `0/1` boşluk haritası (`isna()`) çıkarıldı. Yaprak bazlı LightGBM ve simetrik ağaç kuran CatBoost bu haritada ayrı ayrı eğitildi. Eksik veriyi doğrudan ortalama veya medyanla doldurmak davranışı siler; tek bir algoritmanın kör noktasına takılmamak için iki farklı ağaç yapısını yarıştırdık. Ağaçların rastgele gürültüyü ezberlemesini önlemek için de her sütunu dört filtreden geçirdik:
   * **Minimum Destek:** En az 50 işlemde boş bırakılmış olma şartı.
   * **Çift Yönlü Lift:** Boşluk varken suç oranının genel suç oranına oranı ($\text{Lift} = \frac{P(\text{Fraud} \mid \text{Boş})}{P(\text{Fraud})}$). Hem riski artıranları ($\ge 1.50$) hem düşürenleri ($\le 0.65$) yakaladık.
   * **İki Oran Z-Testi:** Boş olan ve olmayan gruplar arasındaki farkın tesadüf olup olmadığını ölçen hipotez testi.
   * **Benjamini-Hochberg FDR (< 0.05):** 40'tan fazla sütunu aynı anda test ederken ortaya çıkan tesadüfi yanılmaları temizleyen çoklu test düzeltmesi.

5. **Farklı Matematiksel Yapıların Yarıştırılması (`src/models_v2_ieee_cis.py`):**
   Yaprak bazlı derinleşen LightGBM, simetrik ağaç kuran CatBoost ve doğrusal sınır çizen Logistic Regression aynı veride dengeli sınıf ağırlıklarıyla (`balanced`) eğitildi. Her veri yapısı farklı algoritmaya yanıt verdiği için üç ayrı mimariyi yarıştırdık ve nadir görülen %3,5'lik suçu modelin göz ardı etmemesi için azınlık sınıfının ağırlığını artırdık.

6. **Bayes Prior Olasılık Kalibrasyonu (`src/decision_engine.py`):**
   Dengeli ağırlık (`balanced`) nedeniyle yapay olarak şişen olasılıklar, eğitim setindeki gerçek suç oranına ($\pi \approx 0.035$) geri çekildi:
   $$P_{\text{gerçek}} = \frac{p \cdot \pi}{p \cdot \pi + (1 - p) \cdot (1 - \pi)}$$
   Dengeli eğitim, modele dünyadaki her iki işlemden birinin hırsızlık olduğunu varsaydırır. Şişmiş olasılıklar maliyet hesabını bozup masum müşterilere gereksiz alarm ürettirdiği için olasılıkları gerçek dünya frekansına kalibre ettik.

7. **Asimetrik Maliyet ve Dinamik Bayes Minimum Risk Eşiği (`src/decision_engine.py`):**
   Körlemesine kullanılan `0.50` karar eşiği yerine, her işlemin kendi dolar tutarına göre değişen dinamik eşik uygulandı:
   $$T = \frac{C_{\text{FP}}}{C_{\text{FP}} + \text{TransactionAmt}}$$
   Hırsızı kaçırmanın bedeli (işlem tutarı) ile masum müşteriyi durdurmanın bedeli ($15 inceleme masrafı) eşit değildir. İşlem tutarı büyüdükçe karar eşiğini aşağı çekerek büyük vurgunları durdurduk, 10-15 dolarlık küçük işlemlerde ise gereksiz inceleme masrafından kaçındık.

8. **Epistemik Belirsizlik ve Tutar Ağırlıklı %1 İnsan Onayı (`src/decision_engine.py`):**
   LightGBM ve CatBoost'un olasılık tahminleri arasındaki mutlak fark ($|P_{\text{LGB}} - P_{\text{CB}}|$) işlem tutarıyla çarpıldı ve bu skorun en yüksek olduğu %1'lik dilim insan analistine yönlendirildi. İki farklı algoritmanın aynı işlemde birbirinden çok farklı olasılık vermesi modelin o noktada bilgisiz olduğunu gösterir. Sabit %5 kota küçük işlemlerde inceleme maliyetini artırdığı için belirsizliği dolar tutarıyla ağırlıklandırıp yalnızca yüksek riskli %1'lik dilimde kararı insana bıraktık.

9. **Zaman Kayması (Concept Drift) ve Otonom Meta-Router (`src/meta_router.py`):**
   Gelecek test verisi 6 kronolojik zaman dilimine bölündü. Her dilim sonunda modellerin gerçek dolar zararı hesaplandı ve bir sonraki dilimde trafik daha az zarar ettiren modele aktarıldı. Modelleri doğruluk skoruna göre değil, bankanın kasasından çıkan net dolara göre denetledik ve saldırı örüntüleri zamanla değiştiğinde sistemin tek bir modele saplanıp kalmasını önledik.
