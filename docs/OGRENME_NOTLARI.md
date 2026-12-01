# Öğrenme Notları — SAYZEK

Proje bittikten sonra çalışmak için. Her modülde: ne yaptık, neden, mülakatta
sorulabilecekler (kısa cevaplarıyla).

---

## F0 — Ortam ve ilk test

**Ne yaptık:** Python 3.11 sanal ortamı (`.venv`), numpy/matplotlib/pytest, Git deposu, ilk test.

**Kavramlar**
- Sanal ortam (virtual environment): her projenin kütüphaneleri ayrı; `requirements.txt` ile yeniden kurulur.
- `python -m pip`: paketi tam olarak etkin Python'a kurar.
- `.gitignore`: üretilebilen/kişisel dosyaları (.venv, results, cache) depodan uzak tutar.
- `@` matris çarpımı (satır × sütun), `*` eleman eleman (Hadamard) çarpım.
- `np.allclose`: kayan nokta (floating-point) sayıları toleransla karşılaştırır; `==` güvenilmez.

**Mülakat soruları**
- *Neden testi bilerek bozduk?* → Hiç kalmayan test hiçbir şeyi test etmiyor olabilir; testin hatayı yakaladığını görmek gerekir.
- *`P = F P Fᵀ + Q` yazarken `*` kullanırsan ne olur?* → Kod çalışır ama sonuç yanlıştır (sessiz hata); bu yüzden testler değerleri de kontrol eder.

---

## F1 — Referans yörünge (ground truth)

**Dosya:** `src/motion_model.py`

**Ne yaptık:** Gerçek hareketi analitik formüllerle ürettik: sabit hız, sabit dönüş ve bunları uç uca ekleyen parçalı yörünge.

**Formüller**
- Sabit hız: `p(t) = p₀ + v·t`
- Sabit dönüş: `θ(t) = θ₀ + ωt`, `v = s[cos θ, sin θ]`,
  `px = px₀ + (s/ω)[sin θ − sin θ₀]`, `py = py₀ + (s/ω)[cos θ₀ − cos θ]`
- Yarıçap `R = s/|ω|`, tam tur süresi `T = 2π/|ω|`. ω > 0 → sola dönüş.

**Kararlar ve nedenleri**
- *Kapalı formül, adım adım toplama değil:* kayan nokta hatası birikmez.
- *N = round(T/dt) + 1:* iki uç da dahil (off-by-one); `round` → 5999.999 tuzağı.
- *ω ≈ 0 özel durumu:* `s/ω` sıfıra bölme olur; düz harekete düşülür.
- *Parçalı yörüngede ilk örneği atlamak:* bölüm sınırındaki an iki kez yazılmasın.
- *Neden dönüş ekledik:* Filtre sabit hız (CV) modeli kullanacak. Gerçek de CV olursa filtre
  kendi varsayımında test edilir → **ters suç (inverse crime)**, sonuçlar iyimser çıkar.

**Mülakat soruları**
- *Gerçek yörüngeyi filtre modeliyle (F, Q) üretmek neden kötü?* → Model uyumsuzluğu hiç oluşmaz; manevradaki zayıflık görünmez.
- *Dönüş testi neyi kontrol ediyor?* → Sürat sabit, yarıçap R, tam turda başa dönüş, hız = konumun türevi.

---

## F2 — Sensör simülatörü

**Dosya:** `src/sensor_simulator.py`

**Ne yaptık:** İki sanal konum sensörü. Her biri kendi zamanında örnekler, Gauss gürültüsü
ekler, her pakete rastgele gecikme verir, bazı paketleri kaybeder.

**Ölçüm paketi (`Measurement`)**: `sensor_id, packet_id, t_meas, t_arrival, z, R`
- `t_meas`: ölçümün alındığı an. `t_arrival`: filtreye ulaştığı an. Gecikme = fark.
- `z = p_gerçek(t_meas) + n`, `n ~ N(0, σ²I)`
- `R = σ²I`: sensörün beyan ettiği (nominal) kovaryans. Birim m², σ değil σ²!
- **Gerçek konum pakette YOK** → filtreye sızamaz (veri sızıntısı önlenir).

**Senaryo (K10):**
| | Hız | Gürültü σ | Gecikme | Kayıp |
|---|---|---|---|---|
| A | 10 Hz | 1 m | 300–1000 ms | %10 |
| B | 10 Hz (0,05 s kaydırmalı) | 3 m | 0–100 ms | %10 |

Örnek çalıştırmada (seed=42) 455 paketten 179'u sıra dışı geldi → OOSM problemi gerçek.

**Kararlar ve nedenleri**
- *Tohum (seed) + `SeedSequence.spawn`:* aynı tohum → aynı veri (tekrar üretilebilirlik);
  her sensörün kendi bağımsız rastgele akışı var.
- *Tüm rastgele sayılar önce çekiliyor:* kayıp oranını değiştirmek diğer paketlerin gürültüsünü değiştirmez → yöntemler adil karşılaştırılır.
- *Paketler varış sırasına göre birleştiriliyor:* gerçek sistemde filtre veriyi bu sırayla görür.
- *`np.interp`:* sensör anı yörünge ızgarasına denk gelmeyebilir; dt = 0,01 s ile hata ihmal edilebilir.

**Mülakat soruları**
- *Gürültünün doğru üretildiğini nasıl test ettin?* → 6000 örnekte hata std ≈ σ (%5), ortalama ≈ 0 (4σ/√N sınırı).
- *Kayıp oranı testi neden tolerans kullanıyor?* → Kayıp rastgele (binom); beklenen sapma √(p(1−p)/N).
- *Neden B'yi "gürültülü ama hızlı" yaptın?* → Gerçek bir değiş tokuş: filtre eski-doğru ile taze-gürültülü ölçümü tartmalı.
