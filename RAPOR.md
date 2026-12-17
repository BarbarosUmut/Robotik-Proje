# Robotik Ödev Raporu — Ters Kinematik Çözümü

**Öğrenci:** Umut Barbaros Babahan
**Öğrenci No:** 230212065 (KLXY = 2065)
**YÖNTEM:** Yapay Sinir Ağları yöntemi
**Ders:** Robotik
**Tarih:** 11 Mayıs 2026

---

## 1. Özet

Bu raporda, 2 eklemli (2-DOF) düzlemsel robot kolun ters kinematik problemi (Soru 3) yapay sinir ağları yöntemiyle çözülmüştür. Ağ, NumPy ile sıfırdan yazılmış bir MLP'dir (Multi-Layer Perceptron).

Öğrenci numarasından gelen parametrelerle (a₁=3, a₂=1, hedef (6, 5)) hedefin çalışma uzayı dışında kaldığı tespit edilmiştir. Hedefi doğrudan ağa vermenin güvenilmez bir sonuç ürettiği gösterilmiş (ekstrapolasyon); bu nedenle hedef önce çalışma uzayının sınırına izdüşürülmüş, ardından YSA ile çözülmüştür. Bu yaklaşımla elde edilen çözüm, hedefe teorik olarak mümkün olan en küçük uzaklığa (3.810) çok yakın bir sonuç vermiştir (3.817).

---

## 2. Problem Tanımı

### 2.1 Manipulatör Modeli

İki döner eklemli (R-R) düzlemsel manipulatörün uç-efektör konumu **ileri kinematik** ile:

$$x = a_1 \cos(q_1) + a_2 \cos(q_1 + q_2)$$
$$y = a_1 \sin(q_1) + a_2 \sin(q_1 + q_2)$$

şeklindedir. **Ters kinematik problemi**: verilen (x, y) için (q₁, q₂) değerlerini bulmaktır.

### 2.2 Parametreler

| Soru | a₁ | a₂ | Hedef (x, y) | Kaynak |
|---|---|---|---|---|
| Soru 3 | 3 | 1 | (6, 5) | KLXY=2065 (a₁=K+1, a₂=L+1, x=X, y=Y) |

## 3. Yapay Sinir Ağı ile Ters Kinematik

### 3.1 Problem Analizi

**Veriler:** a₁ = 3, a₂ = 1, hedef (x, y) = (6, 5)

2 eklemli düzlemsel kolun **çalışma uzayı**, iki dairenin arasında kalan halkadır:

- **Dış yarıçap (max erişim):** a₁ + a₂ = **4**
- **İç yarıçap (min erişim):** |a₁ − a₂| = **2**

Hedef noktanın orijine uzaklığı:
$$r = \sqrt{6^2 + 5^2} = \sqrt{61} \approx 7.81$$

7.81 > 4 olduğundan **hedef geometrik olarak ulaşılamaz**. Hedef değerleri ödev gereği öğrenci numarasının son iki hanesinden (XY = 65) alındığı için bu durum verinin bir özelliğidir. Analitik IK bu noktada çözüm vermez (cos(q₂) > 1 çıkar, arccos tanımsızdır). YSA ise her girişe bir çıktı üretir; ancak eğitim verisi yalnızca r ≤ 4 bölgesini kapsadığından, bu bölgenin dışındaki bir giriş için ağın çıktısı **ekstrapolasyondur ve güvenilir değildir** (bkz. 3.4).

Bu nedenle uygulanan yaklaşım şudur: ulaşılamayan bir hedef için kolun yapabileceği en iyi şey, hedefe **en yakın ulaşılabilir noktaya** gitmektir. Bu nokta hedefle aynı doğrultuda, çalışma uzayının dış sınırındadır. Hedef önce bu noktaya izdüşürülür, ardından YSA'ya verilir (bkz. 3.5).

### 3.2 Yöntem — Multi-Layer Perceptron (MLP)

#### 3.2.1 Veri Üretimi (Adım 1)

İleri kinematik kullanılarak 8000 sentetik eğitim örneği üretildi. Ters kinematik çok-değerli olduğundan (dirsek-yukarı/aşağı) ağı eğitirken **tek konfigürasyon** seçildi:

- q₁ ∈ [0°, 180°] (yarı düzlem, üst yarı)
- q₂ ∈ [0°, 180°] (yalnızca **dirsek-aşağı** çözümler)

```python
q1_train = np.random.uniform(0, π, 8000)
q2_train = np.random.uniform(0, π, 8000)
x_train = a1·cos(q1) + a2·cos(q1+q2)
y_train = a1·sin(q1) + a2·sin(q1+q2)
```

Bu kısıtlama IK fonksiyonunu **tek-değerli** hale getirir; aksi takdirde aynı (x, y) için iki farklı (q₁, q₂) eğitim örneği olur, MSE kaybı iki çözümün ortalamasına yakınsar ve ağ doğru sonuç veremez.

#### 3.2.2 Çıkış Kodlaması — Açısal Süreklilik Problemi

Açıları doğrudan q₁, q₂ olarak hedeflemek **açısal sıçramaya** (örn. 359° → 1°) ve ağda hataya yol açar. Bu nedenle her açıyı **(sin, cos)** çifti olarak öğretiyoruz:

- Çıkış vektörü: [sin q₁, cos q₁, sin q₂, cos q₂] (4 boyutlu)
- Tahmin sonrası: q = atan2(sin q, cos q)

Bu kodlama açısal süreklilik sağlar.

#### 3.2.3 Mimari (Adım 2)

| Katman | Nöron Sayısı | Aktivasyon |
|---|---|---|
| Giriş | 2 (x, y) | — |
| Gizli-1 | 64 | tanh |
| Gizli-2 | 64 | tanh |
| Çıkış | 4 (sin q₁, cos q₁, sin q₂, cos q₂) | Linear |

**Eğitim parametreleri:**
- Kayıp fonksiyonu: **Mean Squared Error (MSE)**
- Optimizer: **Adam** (β₁=0.9, β₂=0.999, ε=1e-8)
- Öğrenme oranı (learning rate): **0.005**
- Mini-batch boyutu: **128**
- Epoch sayısı: **400**
- Ağırlık başlatma: LeCun başlatma (std = 1/√fan_in)
- Giriş normalizasyonu: z-score (sıfır ortalama, birim varyans)

#### 3.2.4 İleri ve Geri Yayılım

**İleri yayılım:**
$$h_1 = \tanh(X W_1 + b_1)$$
$$h_2 = \tanh(h_1 W_2 + b_2)$$
$$\hat{y} = h_2 W_3 + b_3$$

**Geri yayılım (zincir kuralı):**
$$\frac{\partial L}{\partial \hat{y}} = \frac{2}{n}(\hat{y} - y)$$
$$\frac{\partial L}{\partial W_3} = h_2^T \cdot \frac{\partial L}{\partial \hat{y}}, \quad \frac{\partial L}{\partial h_2} = \frac{\partial L}{\partial \hat{y}} \cdot W_3^T$$

tanh türevi: $\frac{d}{dz}\tanh(z) = 1 - \tanh^2(z)$

Adam güncelleme:
$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$
$$\theta_t = \theta_{t-1} - \alpha \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

#### 3.2.5 Eğitim Eğrisi (Adım 3)

| Epoch | MSE |
|---:|---:|
| 1 | 0.142817 |
| 40 | 0.001027 |
| 80 | 0.000765 |
| 120 | 0.000483 |
| 160 | 0.000381 |
| 200 | 0.000400 |
| 240 | 0.000295 |
| 280 | 0.000305 |
| 320 | 0.000393 |
| 360 | 0.000330 |
| **400** | **0.000291** |

Kayıp 0.143'ten **0.000291**'e düşmüştür — yaklaşık **490 kat** iyileşme. Ağ ters kinematiği başarıyla öğrenmiştir.

### 3.3 Doğrulama — Ulaşılabilir Bir Test Noktası (Adım 4a)

Ağın çalışma uzayı içinde IK'yı öğrendiğini kontrol etmek için, bilinen açılardan üretilen bir noktayla doğrulama yapıldı:

- **Gerçek açılar:** q₁ = 45°, q₂ = 60°
- **İleri kinematik ile hedef:** (x, y) = (1.8625, 3.0872)
- **YSA tahmini:** q₁ = **45.0084°**, q₂ = **58.5540°**
- **Geri-kontrol (FK):** efektör konumu (1.8865, 3.0937)
- **Konum hatası:** **0.025** birim

Bu örnekte konum hatası 0.025 birimdir (kol boyunun yaklaşık %0.6'sı). q₂'deki açı hatası ise yaklaşık 1.45°'dir; ağ yaklaşık bir çözüm üretmektedir.

### 3.4 Hedefi Doğrudan Ağa Vermek — Ekstrapolasyon Sorunu (Adım 4b)

Karşılaştırma amacıyla (6, 5) hedefi önce hiçbir ön işlem yapılmadan ağa verildi.

**YSA çıkışı (ham):**
- sin q₁ = 1.1443, cos q₁ = 0.3690
- sin q₂ = −2.8723, cos q₂ = 2.0066

**Tahmin:**
- q₁ = atan2(1.1443, 0.3690) = **72.13°**
- q₂ = atan2(−2.8723, 2.0066) = **−55.06°**

**İleri kinematik kontrolü:**
- Efektör konumu: (1.8766, 3.1487)
- Hedefe uzaklık: **4.5199** (teorik minimum 3.8102)

**Yorum:** Bu çıktı güvenilir değildir:
1. Sinüs ve kosinüs değerlerinin mutlak değeri 1'i aşmıştır; bunlar geçerli bir açıya karşılık gelmez.
2. q₂ = −55°, eğitim aralığının ([0°, 180°]) dışındadır.
3. Kol, hedefin yönüne (39.8°) değil 72° yönüne bakmaktadır; hedefe uzaklık teorik minimumdan belirgin biçimde fazladır.

Sebep, (6, 5) noktasının (r ≈ 7.81) eğitim verisinin kapsadığı bölgenin (r ≤ 4) çok dışında olmasıdır. Ağ bu bölgede ekstrapolasyon yapmaktadır. Bu, YSA tabanlı IK'nın bilinen bir sınırlamasıdır: ağ yalnızca eğitildiği bölgede güvenilirdir.

### 3.5 Önerilen Çözüm — Çalışma Uzayı Sınırına İzdüşüm (Adım 4c)

Ulaşılamayan bir hedef için kolun yapabileceği en iyi şey, hedefe en yakın ulaşılabilir noktaya gitmektir. Bu nokta hedefle aynı doğrultuda, çalışma uzayının dış sınırındadır:

$$(x_p, y_p) = (x, y) \cdot \frac{a_1 + a_2}{\sqrt{x^2 + y^2}}$$

Tam sınırda (r = a₁ + a₂) q₂ = 0° olur; bu, eğitim aralığının tam kenarıdır. Ağın kenarda daha az doğru olabileceği düşünülerek nokta sınırın %0.1 içine alınmıştır (ölçek katsayısı 0.999). Hedef iç yarıçapın içinde kalsaydı (r < |a₁ − a₂|), aynı mantıkla iç sınıra izdüşürülecekti; kod bu durumu da ele almaktadır.

**İzdüşürülmüş hedef:** (3.0698, 2.5582), r = 3.996

**YSA tahmini:**
- q₁ = **37.47°**
- q₂ = **7.40°**

**İleri kinematik kontrolü:**
- Efektör konumu: (3.0897, 2.5306)
- İzdüşürülmüş noktaya hata: 0.034
- Asıl hedef (6, 5)'e uzaklık: **3.8168**

**Teorik en iyi çözüm** (kol tam uzanmış): q₁ = atan2(5, 6) = 39.81°, q₂ = 0°, hedefe uzaklık = √61 − 4 = **3.8102**.

İzdüşüm + YSA yaklaşımı, hedefe uzaklığı 4.52'den 3.817'ye indirmiştir. Bu değer teorik minimumdan yalnızca 0.007 birim fazladır.

---

## 4. Genel Sonuç ve Karşılaştırma

### 4.1 Sonuç Tablosu

| Durum | Yöntem | q₁ | q₂ | Hedefe uzaklık |
|---|---|---:|---:|---:|
| Doğrulama (45°, 60°) | YSA | 45.01° | 58.55° | 0.025 |
| Hedef (6, 5) | YSA — doğrudan (ekstrapolasyon) | 72.13° | −55.06° | 4.520 |
| **Hedef (6, 5)** | **İzdüşüm + YSA (önerilen)** | **37.47°** | **7.40°** | **3.817** |
| Hedef (6, 5) | Teorik en iyi (referans) | 39.81° | 0.00° | 3.810 |

Hedef çalışma uzayı dışında olduğundan 3.81 birimlik uzaklık geometrik olarak kaçınılmazdır.

### 4.2 Yöntem Karşılaştırması

| Özellik | Analitik | Geometrik | YSA |
|---|---|---|---|
| Tam doğruluk | ✓ | ✓ | ✗ (yaklaşık) |
| Çoklu çözüm | ✓ (2 adet açıkça) | ✓ (2 adet açıkça) | ✗ (tek konfig.) |
| Çalışma uzayı dışında | ✗ (tanımsız) | ✗ (tanımsız) | ✗ (ekstrapolasyon güvenilmez; ön işlem gerekir) |
| Çoklu eklem (n ≥ 3) | Zor | Çok zor | ✓ (genişler) |
| Hesaplama maliyeti (test) | Çok düşük | Çok düşük | Düşük (ileri yayılım) |
| Eğitim maliyeti | Yok | Yok | Yüksek (offline) |

### 4.3 Değerlendirme

- **Analitik ve geometrik yöntemler**, 2-DOF gibi düşük serbestlik dereceli sistemlerde **en doğru ve verimli** seçimdir.
- **YSA**, analitik çözümün zor olduğu daha karmaşık (yüksek-DOF) sistemlerde avantaj sağlar.
- Bu çalışmadaki YSA, çalışma uzayı **içinde** yaklaşık çözümler üretmiştir (doğrulama noktasında hata 0.025). Çalışma uzayı **dışındaki** bir hedef doğrudan verildiğinde ise güvenilmez sonuç vermiştir.
- Hedefin önce çalışma uzayı sınırına izdüşürülmesi bu sorunu çözmüş ve teorik en iyi sonuca çok yakın bir çözüm (3.817 vs 3.810) elde edilmiştir. Bu, öğrenme tabanlı yöntemlerin, geçerlilik bölgesini kontrol eden basit bir geometrik ön işlemle birlikte kullanılması gerektiğini göstermektedir.

---

## 5. Kullanılan Araçlar

- **Programlama dili:** Python 3.12
- **Kütüphaneler:** Yalnızca **NumPy** (MLP sıfırdan, üçüncü-parti ML kütüphanesi yok)
- **Geliştirme ortamı:** Windows 11

---

## 6. Eklere İlişkin Notlar

- **Kaynak kod:** `homework_solution.py`
- Çalıştırma: `python homework_solution.py`
- Tüm çıktılar konsola yazdırılır; ek bağımlılık yoktur.

---

*Bu çalışma 11 Mayıs 2026 tarihinde, "Robotik" dersi final sınavı oturumunda teslim edilmek üzere hazırlanmıştır.*
