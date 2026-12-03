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

**Dosya:** `rsf/motion_model.py`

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

**Dosya:** `rsf/sensor_simulator.py`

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

---

## F3 — Tek sensörlü standart Kalman filtresi

**Dosya:** `rsf/kalman_filter.py`

**Model (boyutlar parantezde)**
- Durum `x = [px, py, vx, vy]ᵀ` (4), ölçüm `z = [px, py]ᵀ` (2), `H` (2×4) yalnız konumu seçer.
- `F(Δt)` (4×4): `p ← p + vΔt`, `v ← v`.
- `Q(Δt) = G diag(σa², σa²) Gᵀ`, `G = [[Δt²/2,0],[0,Δt²/2],[Δt,0],[0,Δt]]` → tek eksen için
  `σa²·[[Δt⁴/4, Δt³/2],[Δt³/2, Δt²]]`. σa [m/s²] = modelin beklediği rastgele ivme.

**Döngü**
```
Tahmin:    x⁻ = F x,   P⁻ = F P Fᵀ + Q
İnovasyon: r = z − H x⁻,   S = H P⁻ Hᵀ + R
Kazanç:    K = P⁻ Hᵀ S⁻¹           (kodda: K = solve(S, H P⁻)ᵀ)
Güncelle:  x⁺ = x⁻ + K r
           P⁺ = (I−KH) P⁻ (I−KH)ᵀ + K R Kᵀ   (Joseph)
NIS = rᵀ S⁻¹ r  ~ χ²(2)  →  ortalama 2, %95 eşiği 5.991
NEES = eᵀ P⁻¹ e ~ χ²(4)  →  ortalama 4  (e = gerçek − tahmin; yalnız çevrimdışı)
```

**Kararlar ve nedenleri**
- *Olay tabanlı Δt:* filtre her ölçümün zamanına ilerletilir; F ve Q her seferinde Δt ile yeniden kurulur.
- *`solve` yerine `inv` değil:* ters matris almak hem yavaş hem sayısal olarak daha hassas.
- *Joseph formu:* yuvarlama hatalarında bile P simetrik ve pozitif yarı-belirli kalır.
- *Başlatma ilk ölçümle:* konum = z, hız = 0, hız belirsizliği büyük (5 m/s). Gerçek başlangıç kullanılmaz.
- *Tutarlılık testi bilinçli "ters suç":* gerçeği filtrenin kendi modeliyle üretip ANEES≈4, ANIS≈2 olduğunu gösterdik
  (50 koşu: 3.97 / 1.98). Bu, kodun matematiksel doğruluğunun kanıtı; performans deneyi değil.

**İlk deney (tek tohum, seed=42, A sensörü, gecikme yok) — tek koşu, genelleme yapma!**
| σa | konum RMSE | düz | dönüş | NIS>5.991 |
|---|---|---|---|---|
| 0.1 | 1.87 m | 1.90 | 1.77 | %30 |
| 0.5 | 0.67 m | 0.58 | 0.92 | %8 |
| 2.0 | 0.51 m | 0.49 | 0.58 | %5 |
Ham ölçüm RMSE: 1.36 m.

Gözlem: σa küçükse filtre "robot düz gider" diye fazla emin olur; dönüşte geride kalır, hata
ham ölçümden bile kötüleşir ve NIS eşiği sık aşılır. σa büyükse dönüşü izler ama düzde daha
gürültülü olabilir. Bu, **sabit Q / model uyumsuzluğu** problemidir ve sensör arızasıyla
karıştırılabilir (F7'de önemli). Kesin sonuç için 30+ tohum gerekir (F9).

**Mülakat soruları**
- *Hız ölçülmüyor; filtre hızı nasıl buluyor?* → F, konumu hızla ilişkilendirir; ardışık konum
  ölçümleri P'deki konum–hız çapraz kovaryansı üzerinden hızı düzeltir (gözlemlenebilirlik).
- *NIS ile NEES farkı?* → NIS yalnız ölçümle hesaplanır (gerçek zamanda kullanılabilir); NEES gerçek değere ihtiyaç duyar (yalnız simülasyonda).
- *σa'yı nasıl seçersin?* → Beklenen manevraya göre (dönüşte yanal ivme = s·ω ≈ 0.63 m/s²); NIS/NEES tutarlılığıyla ve ayrı tohumlarda doğrulanır, test verisinde ayarlanmaz.
- *P'nin ±2σ bandı dönüşte neden hatayı kapsamıyor?* → Filtre modelin doğru olduğunu varsayar; model yanlışken P gerçek hatayı küçük gösterir (aşırı güven).

---

## F4 — İki sensör füzyonu (gecikme yok, ideal)

**Dosyalar:** `rsf/fusion.py`, `rsf/metrics.py`, `KalmanFilterCV.predicted_at`

**Ne yaptık:** A ve B ölçümlerini ölçüm zamanı sırasıyla aynı filtreye verdik. Her ölçüm
kendi R'siyle güncelleniyor (B'nin R'si 9 kat büyük → filtre B'ye daha az güveniyor).
Ayrıca 100 Hz sabit çıkış ızgarasında tahmin üretiyoruz: filtrenin durumu değişmeden ileri tahmin.

**Kararlar ve nedenleri**
- *"İdeal" mod:* gecikmeler yok sayıldı → F5'teki gecikme yöntemleri için ulaşılabilir üst sınır (referans).
- *Nedensellik testi:* T anındaki çıkış, T'den sonraki ölçümler silinince değişmemeli → gelecek bilgisi sızmıyor.
- *Değerlendirme 100 Hz ızgarada, ilk 1 s hariç:* yöntemler aynı anlarda karşılaştırılır; başlangıç geçici rejimi sonucu çarpıtmaz.
- *30 tohum, tüm yöntemlerde aynı tohumlar:* tek koşu yanıltıcı olabilir; ortalama ± std raporlanır.

**Sonuçlar (30 tohum, ortalama ± std, konum RMSE)**
| σa | yalnız A | yalnız B | A + B | ANEES (A+B) |
|---|---|---|---|---|
| 0.5 | 0.640 ± 0.088 | 1.684 ± 0.250 | 0.727 ± 0.097 | 13.6 |
| 2.0 | 0.612 ± 0.060 | 1.483 ± 0.200 | 0.565 ± 0.063 | 2.6 |

Bölümlere ayrınca (σa=0.5): füzyon düz bölümlerde A'dan **iyi** (0.461 vs 0.490; 0.386 vs 0.421),
ama dönüşte ve hemen sonrasında **kötü** (0.976 vs 0.751).

**Önemli bulgu — "daha çok sensör her zaman daha iyi değildir":**
σa küçükken filtre sabit hız modeline fazla güvenir. B'nin ek ölçümleri P'yi daha da
küçültür → filtre kendinden daha emin olur → ölçümlere verdiği kazanç düşer → dönüşte daha çok
geride kalır. ANEES 13.6 (ideal 4) bu aşırı güveni (overconfidence) sayısal olarak gösteriyor.
σa=2.0'da model manevraya izin verdiği için füzyon her bölümde kazanç sağlıyor (ANEES < 4:
biraz temkinli). Sonuç: füzyonun faydası, süreç modelinin gerçeğe uygunluğuna bağlı.
Bu, projenin "manevra mı, sensör arızası mı?" sorusunun ilk somut kanıtı.

**Mülakat soruları**
- *Füzyon neden bazen tek sensörden kötü çıktı?* → Model uyumsuzluğunda ek ölçümler filtreyi aşırı güvenli yapar; ANEES ile ölçülür. Çözüm yönleri: σa'yı artırmak, manevra algılama, adaptif Q.
- *ANEES > 4 ve < 4 ne demek?* → > 4: filtre hatasını küçük görüyor (aşırı güven); < 4: hatasını büyük görüyor (temkinli).
- *Çıkış ızgarası neden var?* → Ölçüm anları sensöre göre değişir; yöntemleri ortak anlarda karşılaştırmak ve gerçek zamanlı çıktıyı modellemek için.

---

## F5 — Gecikme yönetimi (projenin ana konusu)

**Dosya:** `rsf/delay_handling.py`

**Kural:** Paketler filtreye **varış sırasıyla** gelir. t anındaki tahmin yalnız `t_arrival ≤ t`
olan paketleri kullanır ve kaydedildikten sonra değişmez (gerçek zamanlı değerlendirme).
OOSM sonradan geçmişi düzeltse bile o düzeltme geçmiş çıktılara yazılmaz → hile yok.

**Yöntemler**
- *naive:* ölçümü varış anında alınmış sanar. 600 ms önceki konumu "şimdi" diye kullanır → robot 2 m/s
  ile gidiyorsa ~1.2 m sistematik hata. Filtre bunun farkında değil → ANEES 17 (aşırı güven).
- *reject:* ölçümü kendi zamanında kullanır; filtre o zamanı geçmişse atar. B hep taze geldiği için filtre
  hep B'nin zamanında; A'nın neredeyse tamamı reddediliyor (%49.6 = A'nın payı) → sonuç "yalnız B" ile aynı.
- *oosm (geri sar + yeniden oynat):* her güncellemeden sonra durum (x, P) bir geçmiş tamponuna yazılır.
  Eski ölçüm gelince: ölçümün zamanından hemen önceki kayda dön → ölçümü uygula → sonraki ölçümleri
  sırayla yeniden uygula. Tampon dışında kalan çok eski ölçüm reddedilir.

**Ana doğrulama testi:** Tampon yeterince büyükse OOSM'nin son durumu, tüm ölçümlerin ölçüm zamanı
sırasıyla işlendiği ideal filtreyle **birebir aynı** (x ve P). Yani yeniden oynatma matematiksel olarak doğru.

**Sonuçlar (30 tohum, σa = 2.0, konum RMSE)**
| yöntem | RMSE [m] | ANEES | kullanılan | süre/koşu |
|---|---|---|---|---|
| ideal (ulaşılamaz üst sınır) | 0.565 ± 0.063 | 2.6 | %100 | 52 ms |
| yalnız B | 1.531 ± 0.205 | 2.5 | — | 47 ms |
| naive | 1.344 ± 0.076 | **17.0** | %100 | 56 ms |
| reject | 1.531 ± 0.204 | 2.5 | %50 | 47 ms |
| oosm, tampon 0.5 s | 0.961 ± 0.101 | 2.2 | %80 | 83 ms |
| oosm, tampon 1.5 s | **0.866 ± 0.089** | 2.1 | %100 | 122 ms |

**Yorum**
- OOSM (1.5 s), gerçekçi yöntemler arasında en iyisi: naive'e göre ~%36, reject'e göre ~%43 daha az hata.
- İdeale ulaşamaz: t anında A'nın son 0.3–1.0 s'lik ölçümleri henüz gelmemiştir; bu bilgi gecikmesinin
  kaçınılmaz bedelidir. OOSM yalnız, gelen bilgiyi doğru zamana yerleştirir.
- Tampon en büyük gecikmeden kısaysa (0.5 s < 1.0 s) ölçümlerin ~%20'si kaybolur.
- Bedeli hesaplama: yeniden oynatma süreyi ~2.4 kat artırır (Python, masaüstü; gömülü garanti değil).
- naive'in hatası yalnız RMSE'de değil tutarlılıkta da görünüyor (ANEES 17): filtre yanlış ve emin.

**Mülakat soruları**
- *OOSM nedir, alternatifleri?* → Sıra dışı ölçüm. Geri sar/yeniden oynat (basit, kesin, maliyetli);
  Bar-Shalom tipi tek adımlı OOSM güncellemesi (geçmişe dönmeden, yaklaşık/kapalı form); durum genişletme.
- *Tampon uzunluğu nasıl seçilir?* → En büyük beklenen gecikmeden biraz uzun; uzun tampon = daha çok bellek ve yeniden oynatma.
- *Neden geriye dönük düzeltilmiş tahminlerle RMSE hesaplamadın?* → Gerçek zamanlı sistemde o tahminler o anda yoktu; kullanmak sonucu olduğundan iyi gösterir (zamansal sızıntı).
- *reject neden yalnız B ile aynı çıktı?* → B hep daha taze ulaştığı için filtre zamanı hep A'nın ölçüm zamanını geçmiş oluyor.

---

## F6 — Arıza enjeksiyonu ve temel çizgiler (baseline)

**Dosyalar:** `rsf/fault_injection.py`, `rsf/detection_metrics.py`, `DelayedFusion(gate_threshold=...)`

**Arıza türleri** (yalnız aktif aralıkta, yalnız hedef sensörde):
bias (sabit sapma), drift (zamanla büyüyen sapma), noise (ek gürültü), outage (kesinti).
- Sensör arızalı olduğunu **bilmez**: paketteki nominal R değişmez.
- Arıza etiketi pakete **konmaz**; ayrı sözlükte döner, yalnız değerlendirmede kullanılır (test ile korunuyor).
- Senaryolar bilerek dönüşle (10–15 s) çakışıyor: manevra ve arıza ayırt edilebilmeli.

**Temel çizgiler** (hepsi OOSM 1.5 s ile): sabit R, NIS kapı %99 (9.210), NIS kapı %95 (5.991).
Kapı: güncellemeden önce NIS hesaplanır, eşiği aşan ölçüm atlanır; filtre tahmine devam eder.

**Tespit ölçütleri:** kesinlik (precision) = reddedilenlerin ne kadarı gerçekten arızalı;
duyarlılık (recall) = arızalı paketlerin ne kadarı reddedildi; yanlış alarm = sağlam paketlerin ne kadarı reddedildi.

**Sonuçlar (30 tohum, konum RMSE [m])**
| senaryo | sabit R | kapı %99 | kapı %95 |
|---|---|---|---|
| normal | 0.866 | 0.876 | 0.910 |
| A bias (4 m) | 2.380 | 2.449 | 2.531 |
| B bias (8 m) | 1.553 | 1.152 | **0.999** |
| A drift (0.4 m/s) | 2.481 | 2.664 | 2.888 |
| B gürültü (+9 m) | 1.187 | **0.952** | 0.965 |
| A kesinti | 1.157 | 1.157 | 1.212 |
| birleşik | 2.155 | **1.931** | 1.972 |

**Önemli bulgular**
1. *NIS kapısı az güvenilen sensörün (B) arızasında işe yarıyor*, çok güvenilen sensörün (A) arızasında
   **kötüleştiriyor.** Neden: A'nın R'si küçük → filtre A'ya uyar → tahmin A'nın sapmasına kayar →
   artık **sağlam B ölçümleri** aykırı görünür ve atılır. A bias'ta %95 kapı 30 tohumda 700 sağlam
   B paketini reddetti (A'dan reddedilen 826 paketin ancak 455'i arızalı). Kesinlik ~%30.
2. *Yavaş kayma (drift) en zor durum:* sapma her adımda küçük olduğu için NIS'i hiç yükseltmeden
   filtreyi peşinden sürükler (duyarlılık %1–5).
3. *Bedava değil:* normal durumda bile kapı %1–5 yanlış alarm üretir ve hatayı biraz artırır.
4. *Kesinti:* arıza ölçüm değil, ölçüm yokluğu; kapının yapacağı bir şey yok. OOSM + tahmin devam ediyor.

**Sonuç → F7'nin gerekçesi:** NIS tek başına "bir şeyler ters" der ama **hangi sensörün** suçlu
olduğunu söylemez (doküman da bunu belirtiyordu). Güvenilirlik katmanı en az şunları kullanmalı:
sensörler arası tutarlılık (A ile B aynı yere mi işaret ediyor?), geçmişe yayılmış tutarlılık (drift için),
ve manevra/arıza ayrımı (iki sensör birlikte saparsa → model hatası, biri tek başına saparsa → sensör).

**Mülakat soruları**
- *Chi-kare kapısı neden güvenilir sensörün arızasında başarısız?* → Filtre arızalı sensöre kilitlenir; suç yanlış sensöre yüklenir (attribution problemi).
- *Drift neden zor?* → Her adımdaki inovasyon küçük; filtre sapmayı hareket gibi yorumlar.
- *Kapı eşiğini %95 mi %99 mu seçersin?* → Yanlış alarm ↔ duyarlılık ödünleşimi; normal senaryodaki yanlış alarm oranı ≈ teorik değer (%5 / %1) olmalı — bizde %4.6 / %0.9.

---

## F7a — Güvenilirlik tabanlı adaptif füzyon (iki sensör) — ARAŞTIRMA KATKISI

**Dosya:** `rsf/reliability.py` (+ `DelayedFusion`'a `r_scale_fn`, `state_at`, `refresh` kancaları)

**Mimari:** İz-A ve İz-B (her biri yalnız kendi sensörüyle çalışan OOSM-KF) + ana füzyon filtresi.
Sensör s'nin ölçümü ana filtrede `R_adaptif = R0 / max(c_s, ε)` ile kullanılır.

**Özellikler (nedensel)**
- *Öz-tutarlılık:* yeni ölçümün kendi izine göre NIS'i (izine eklenmeden önce). Sensör kendi geçmişinden aniden saptı mı?
- *Çapraz tutarlılık:* `d = Δpᵀ (P_A + P_B)⁻¹ Δp` — iki iz aynı yeri mi gösteriyor? Manevrada iki iz birlikte gecikir, d küçük kalır.

**Karar mantığı (tasarım sürecinde 3 kez değişti — nedenleriyle)**
1. *İlk deneme:* "öz bozuk VE çapraz bozuk" aynı anda → neredeyse hiç tetiklenmedi. Çünkü arızanın başında öz-NIS kısa
   süre sıçrar ve iz kendini ayarlar; ayrışma (d) ise **sonra** büyür. İkisi aynı anda nadiren görülür.
2. *Hafızalı sürüm:* "ayrışma var ve son 1 s içinde öz-anomali olan sensör suçlu" → ayar tohumlarında iyi, ama
   hiç görülmemiş tohumlarda (200–204) **yanlış sensörü suçladı** (4.6 m hata). Uzun bir ayrışma sırasında sağlam
   sensördeki rastgele küçük anomali suçlamaya yetiyordu. **Testler bunu yakaladı.**
3. *Olay (episode) tabanlı + birikimli kanıt (son sürüm):* ayrışma ≥ 0.3 s sürerse olay başlar; suç başlangıçtan 1 s
   sonra **bir kez** atanır; ölçüt, [başlangıç − 1 s, şimdi] aralığındaki ortalama öz-NIS (H0 altında ≈ 2) > 3.0 olan
   en büyük sensör. Aday yoksa "belirsiz", olay bitene kadar yeni suç yok. Olay sonu: d < 3.0 en az 1 s → kademeli toparlanma.
   Ek kural: bir sensörde son 2 s'de ≥ 8 öz-anomali, diğerinde hiç yok → gürültü şüphesi.

**Bilimsel temizlik:** ayar tohumları 100–109, sağlamlık 200–219, raporlanan test 0–29 (ayrı).

**Sonuçlar (test tohumları 0–29, konum RMSE [m])**
| senaryo | sabit R | NIS kapı %95 | **F7a** |
|---|---|---|---|
| normal | 0.866 | 0.910 | **0.866** (yanlış alarm %0) |
| A bias | 2.380 | 2.531 | **1.629** |
| B bias | 1.553 | **0.999** | 1.340 ± 0.627 |
| A drift | **2.481** | 2.888 | 2.559 |
| B gürültü | 1.187 | 0.965 | **0.921** |
| A kesinti | 1.157 | 1.212 | 1.157 |
| birleşik | 2.155 | 1.972 | 1.858 |
| **ortalama değişim** | 0 | −4.3 % | **−11.2 %** |

**Ablasyon (sabit R'ye göre ort. değişim):** tam −11.2 %; çapraz yok −6.4 %; kilit yok −7.8 %; gürültü kuralı yok −8.9 %;
**öz yok +21.8 %** (suç atayamadığı için iki sensörü birden cezalandırıyor → en önemli bileşen öz-tutarlılık).

**Dürüst yorum**
- Ana kazanç: NIS kapısının başaramadığı **güvenilen sensör (A) arızası** — 2.38 → 1.63 m. Normal durumda hiç yanlış alarm yok.
- B bias'ta NIS kapısı daha iyi; F7a bazı koşularda arızayı belirsiz bırakıyor (std 0.63 → iki tepeli dağılım). İki yöntem birbirini tamamlıyor.
- A drift: iki sensörle suç atanamıyor (beklenen temel sınır); hafif kötüleşme (+3 %).
- Birleşik: üst üste binen arızalarda olay uzayınca sağlam sensör de gereğinden uzun şüpheli kalabiliyor (yanlış alarm %24).
- Bunlar F7b'nin (hız sensörü hakemi) gerekçesi: drift ve belirsiz durumlarda üçüncü, farklı türde bilgi.

**Mülakat soruları**
- *Arızalı sensörü nasıl buluyorsun?* → Sensör başına ayrı iz; ani sapmayı kendi izinde (öz-NIS), ayrışmayı izler arası Mahalanobis uzaklığında görüyorum; suçu ayrışma başında birikimli kanıta göre bir kez atıyorum.
- *Neden tek seferlik karar?* → Uzun ayrışma boyunca sağlam sensörün rastgele anomalileri yanlış suçlamaya yol açıyordu (görülmemiş tohumlarda test yakaladı).
- *Neden ayar ve test tohumları ayrı?* → Parametreleri test verisinde ayarlamak sonucu olduğundan iyi gösterir (aşırı uyum).
- *Yöntemin sınırları?* → İki sensörde yavaş kayma atanamaz; üst üste binen arızalar; eşikler simülasyona göre ayarlı.

---

## F7b — Hız sensörü hakem (C) — kapsam genişletmesi (kullanıcı fikri)

**Fikir:** İki sensör anlaşamazsa üçüncü, **farklı türde** bir sensör hakemlik yapsın (2-out-of-3 oylama mantığı).
C = hız sensörü (odometri benzeri, 20 Hz, σ = 0.1 m/s, ~0–20 ms gecikme). **Sıcak yedek:** baştan beri çalışır,
geçmişi hazırdır; ama ana füzyona girmez, yalnız güven kararlarına katılır.
Neden hız? Konum sensörleriyle aynı arızaya düşmez (ortak mod arızası yok); araç üstünde olduğu için gecikmesi düşük.

**Özellik — ölü hesap karşılaştırması (dead reckoning):**
```
Δp_C = Σ v_C,k · Δt_k                         (C'nin [t0, t1] içindeki integrali)
Δp_s = p_s(t1) − p_s(t0)                      (konum izinin yer değiştirmesi)
D_s  = (Δp_s − Δp_C)ᵀ Σ⁻¹ (Δp_s − Δp_C),  Σ = P_s(t1) + P_s(t0) + R_C·ΣΔt²
W = t1 − t0 = 5 s,  t1 = son C ölçümü − 1 s (gecikmeli konum paketleri gelmiş olsun)
```
Manevrada C gerçek hızı ölçtüğü için dönüşü "bilir"; konum izlerinin ikisi birden hafif sapar.

**Kurallar**
- *Olay ataması:* ayrışma olayında önce hakeme sorulur; tek bir iz hakemle tutarsızsa suç ona. Değilse F7a (öz-kanıt).
- *Kayma kuralı:* bir iz hakemle 2 s ortalamada sürekli tutarsız (> 7), diğeri tutarlı (< 3) → o sensör şüpheli.
- *Hakem sağlığı:* tüm izler hakemle tutarsız ama birbirleriyle tutarlı → sorun hakemde → hakem devre dışı.
- *Bekleme süresi:* serbest bırakılan/toparlanan sensör hakkında W + 1 s boyunca hakem kararı verilmez.

**Geliştirirken bulunan hatalar (mülakat için iyi hikâye)**
1. Hakem kararıyla şüpheli olan sensör, hakem devre dışı kalınca/verisi kesilince hiç serbest bırakılmıyordu → düzeltildi.
2. 5 s'lik pencere, arızanın **bitişindeki** geri sıçramayı 6 s boyunca "tutarsızlık" sanıp iyileşmiş sensörü
   yeniden suçluyordu; ikinci bir olayda da suçu yanlış sensöre atıyordu → bekleme süresi eklendi.
3. Arızasız 10 koşudan 1'inde kısa yanlış alarm (B) — etkisi < %1; test "sıfır alarm" yerine etkiyi ölçecek şekilde yazıldı.

**Sonuçlar (test tohumları 0–29, konum RMSE [m])**
| senaryo | sabit R | NIS kapı | F7a | **F7b** |
|---|---|---|---|---|
| normal | 0.866 | 0.910 | 0.866 | 0.868 |
| A bias | 2.380 | 2.531 | 1.629 | **1.507** |
| B bias | 1.553 | **0.999** | 1.340 | 1.087 |
| A drift | 2.481 | 2.888 | 2.559 | **1.857** |
| B gürültü | 1.187 | 0.965 | **0.921** | **0.921** |
| A kesinti | 1.157 | 1.212 | 1.157 | 1.181 |
| birleşik | 2.155 | 1.972 | **1.858** | 1.887 |
| C ölçek (hakem arızalı) | 0.866 | 0.910 | 0.866 | 0.896 |
| A drift + C ölçek | 2.481 | 2.888 | 2.559 | **1.943** |
| **ort. değişim** | 0 | −1.0 % | −8.3 % | **−15.8 %** |

**Yorum:** Hakem, iki sensörün temel sınırı olan **yavaş kaymayı** atanabilir hâle getirdi (−25 %) ve B bias'taki
belirsizliği büyük ölçüde çözdü. Hakem kendisi bozulduğunda bedel küçük (+3.5 %); kayma sırasında hakem bozulsa bile
(A drift + C ölçek) kazanç büyük ölçüde korunuyor. Birleşik senaryoda F7a ile aynı seviyede.

**Mülakat soruları**
- *Üçüncü sensör neden hız ölçüyor?* → Farklı fizik = ortak mod arızası yok; kaymada konum değişimi ile ölçülen hız çelişir.
- *Hakemin kendisi bozulursa?* → Tüm izler hakemle tutarsız ama birbirleriyle tutarlıysa hakem devre dışı bırakılır.
- *Neden C ana füzyona girmiyor?* → Katkıyı ayrı ölçmek ve hakem arızasının konum tahminini doğrudan bozmasını önlemek için. (İleride füzyona eklemek ayrı bir deney olabilir.)

---

## F7c — Gecikme farkındalıklı bütünlük izleme + zaman damgası arızaları (ANA KATKI)

**Dosyalar:** `rsf/integrity.py`, `rsf/reliability.py` (zaman alanı izleme + onarım, `record_tracks`), `fault_injection` (`clock`)

### Literatür konumu (dürüst çerçeve)
- *Bütünlük izleme* (koruma seviyesi PL, bütünlük riski, HMI) havacılık/GNSS kökenli; robot konumlandırmaya taşınmış
  (Arana, Joerger, Spenko — Kalman tabanlı lokalizasyonda bütünlük). **Kalman tabanlı çözüm ayrımı (solution separation)**
  bilinen bir yöntem — biz icat etmedik, temel olarak kullandık.
- *Zaman damgası hataları* (ofset, kayma, jitter) pratikte iyi bilinir; çevrimiçi zaman kalibrasyonu çalışılmıştır.
- **Bizim eklediğimiz:** (1) çözüm ayrımının sıra dışı gelen gecikmeli ölçümlerle (OOSM) ve güvenilirlik ağırlıklı füzyonla
  birlikte, **gecikme farkındalıklı** alt çözümlerle uygulanması ve bunun neden gerekli olduğunun ablasyonla gösterilmesi;
  (2) zaman damgası arızalarının **değer yerine gecikme imzasından** tespiti ve sensörü dışlamak yerine **onarılması**.
  İlk taramada bu birleşimi ele alan akademik bir çalışma görmedik → raporda "bildiğimiz kadarıyla" denir; iddia için sistematik tarama gerekir.

### Bütünlük izleme
```
PL₀ = K·√λmax(P₀)                                  arızasız koruma seviyesi
Δ_s = x₀ − x₍₋ₛ₎,  Σ_Δ = P₍₋ₛ₎ − P₀                 "s arızalı" hipotezinin ayrımı
alarm: Δ_sᵀ Σ_Δ⁻¹ Δ_s > −2 ln P_FA
PL_s = K_FA·√λmax(Σ_Δ) + K_MD·√λmax(P₍₋ₛ₎),  PL = max(PL₀, PL_s),  K = √(−2 ln α)
```
- Alt çözüm = diğer sensörün izi (F7'deki iz filtreleri zaten var — mimari bunu bedavaya getirdi).
- **Gecikme farkındalığı:** alt çözümler şimdiki ana ilerletilir; gecikmeli gelen sensörün izinin belirsizliği büyür → PL genişler.
- Ölçütler: HMI = hata > PL ve alarm yok (bütünlük riski); kullanılabilirlik = PL < AL ve alarm yok.

### Zaman alanı izleme ve onarım
- Isınmada (ilk 3 s) her sensörün olağan gecikme aralığı ve ortalaması μ öğrenilir.
- İmkânsız paket (t_meas > t_arrival) veya son 10 paketin ≥ yarısı aralık dışı → saat arızası.
- **Onarım:** değer doğru, yalnız zaman yanlış → `ê = ort(son gecikmeler) − μ`, `t_düzeltilmiş = t_meas + ê`; paket c = 0.5 ile kullanılır.
- Sınır: gecikme dağılımı durağan varsayılır; gerçek ağ tıkanıklığı da saat hatası sanılabilir.

### Sonuçlar (test tohumları 0–29, 10 senaryo)
**Konum RMSE:** sabit R'ye göre F7b −12.0 %, **F7c −13.8 %**. Saat arızalarında: A saat kayması 1.084 → **0.931**
(dışlama yaklaşımı ayar tohumlarında 1.21'e kötüleştiriyordu), B saat ofseti 0.896 → 0.873. Diğer senaryolar değişmedi.

**Bütünlük (HMI oranı, AL = 10 m):**
| | kov. PL (sabit R) | kov. PL (F7c) | SS gecikmeyi yok sayan | **SS gecikme-farkında** |
|---|---|---|---|---|
| A bias | **36.8 %** | 5.7 % | 0 | **0** |
| A drift | **35.7 %** | 12.6 % | 0 | **0** |
| birleşik | 21.2 % | 7.0 % | 0 | **0** |
| tüm senaryolar | 10.9 % | 2.8 % | 0 | **0** |
| alarm (normal senaryoda) | 0 % | 0 % | **100 %** | **0 %** |
| medyan PL | 2.6 m | 2.9 m | 6.7 m | 7.6 m |

**Yorum**
- Yaygın "kovaryansla PL" yaklaşımı arıza altında tehlikeli: zamanın üçte birinden fazlasında gerçek hata, sistemin
  "garanti" ettiği sınırın dışında ve alarm yok.
- Gecikme farkındalıklı çözüm ayrımı HMI'yı her senaryoda sıfıra indiriyor ve arızasız durumda hiç alarm vermiyor.
- **Gecikmeyi yok sayan sürüm %100 alarm veriyor** → gecikme farkındalığı bir iyileştirme değil, zorunluluk (en net ablasyon).
- Bedel: PL büyük (~7.6 m). Neden: A'nın arızası hipotezinde güvenilecek tek alt çözüm zayıf sensör B (σ = 3 m).
  Bu "iki sensörlü yedekliliğin bedeli"dir. Gelecek iş: hız sensörünü (C) alt çözümlere katmak, daha iyi B.

### Mülakat soruları
- *Koruma seviyesi ile kovaryans arasındaki fark?* → Kovaryans "model doğruysa" hatayı anlatır; PL, arıza hipotezlerini de kapsayan ve doğrulanabilir bir üst sınır iddiasıdır.
- *HMI nedir, neden önemli?* → Sistem emin ama yanlış; güvenlik kritik uygulamada en tehlikeli durum.
- *Neden gecikme farkındalığı gerekli?* → Gecikmeli sensörün izi eskidir; şimdiki ana taşımadan ayrım hesaplanırsa sağlam durumda bile büyük fark çıkar (bizde %100 yanlış alarm).
- *Zaman damgası arızasını nasıl yakaladın, neden düzelttin?* → Değere bakmadan, gecikme imzasının olağan aralıktan çıkmasıyla; ölçülen değer doğru olduğu için sensörü atmak bilgi kaybıdır — saat hatasını kestirip etiketi düzelttim.

---

## F7d — Hız sensörü (C) ana füzyonda + 3 hipotezli bütünlük + C için arıza tespit/dışlama (FDE)

### Fikir
F7c'de C yalnız "hakem"di (karar veriyordu ama ana tahmine girmiyordu). PL büyüktü (~7.6 m), çünkü "A arızalı"
hipotezinde elde yalnız zayıf B (σ = 3 m) kalıyordu. F7d'de C ana füzyona girer:
- Hız ölçüm modeli: `z_C = H_v x + v`, `H_v = [[0,0,1,0],[0,0,0,1]]` (durumun hız kısmını ölçer) — boyut: z [m/s], R [(m/s)²].
- Alt çözümler (her biri bir sensörü dışlar): **A arızalı → B+C**, **B arızalı → A+C**, **C arızalı → A+B**.
- Hız paketi filtreyi BAŞLATAMAZ (konum bilgisi yok).

### Yeni tehlike: C'ye bağımlılık
C çok doğru (σ = 0.1 m/s) → ana çözüm C'ye "yaslanır". C bozulursa (ör. tekerlek kayması → ölçek hatası) ana çözüm
de bozulur: C ölçek senaryosunda hata 0.90 → 1.45 m. Hakem sağlık kuralı bunu yakalamadı (5 s'lik yer değiştirme
farkı eşiğin altında kaldı). Denenen ve **işe yaramayan** yollar (kayıt için):
1. C'nin R'sini şişirmek → sağlamlık artar ama doğruluk/kullanılabilirlik kaybolur ("bedava çözüm yok").
2. "A ve B ana çözümle tutarsız" kuralı → ya A drift'te C'yi yanlışlıkla attı ya da hiç tetiklenmedi.
3. C'nin hızını C'siz çözümün HIZ tahminiyle karşılaştırmak (hız NIS'i) → C'siz çözümün hız belirsizliği büyük,
   %20 ölçek hatası anlık NIS'te görünmüyor (ort. < 4).

### Çalışan çözüm: "C arızalı" hipotezinin çözüm ayrımı testi (RAIM FDE mantığı)
Hız hatası konumda **birikir**. Bu yüzden test konum alanında:
```
Δx = x̂_ana − x̂_C'siz          ΔP = P_C'siz − P_ana        T = Δxᵀ ΔP⁻¹ Δx   (≈ χ²(2))
```
- 10 C paketlik pencere ortalaması > 4.61 **ve** A–B uyumlu (d < 1.0) **ve** 0.3 s sürerse → C ana füzyondan dışlanır
  (R/c_min ile), tampon geri sarılır (OOSM refresh).
- Ortalama < 2.0 olup 1 s sürerse C geri alınır.
- Eşikler ayar tohumlarıyla (100–109) seçildi. Örnekler zamanda ilişkili olduğu için χ² olasılık anlamı yalnız **nominal**.
- **Yakalanan hata:** dışlamadan sonra alt çözümler C'yi hâlâ tam güvenle kullanıyordu → ana çözüm alt çözümlerden
  "daha az bilgili" oldu, `ΔP` pozitif tanımlı olmaktan çıktı → normal senaryoda %21 yanlış alarm. Düzeltme: alt
  çözümler C'ye ana ile **aynı** güveni verir (iç içe/nested yapı korunur). Ders: çözüm ayrımı, alt çözüm ana
  çözümün bilgisinin bir **alt kümesi** olduğu sürece geçerlidir.

### Sonuçlar (test tohumları 0–29, 10 senaryo)
| | F7c | **F7d** |
|---|---|---|
| Konum RMSE, sabit R'ye göre ort. değişim | −13.8 % | **−70.8 %** |
| normal RMSE | 0.868 m | **0.211 m** |
| C ölçek RMSE (FDE'siz F7d: 1.45 m, ayar tohumları) | 0.896 m | **0.820 m** |
| HMI (AL = 10 m) | 0 | **0** |
| Alarm, normal senaryo | 0 % | 0.1 % |
| Medyan PL | 7.6 m | **5.7 m** |
| Kullanılabilirlik AL = 5 / 7.5 / 10 m | 0 / 30 / 68 % | **26 / 57 / 62 %** |

**Dürüst yorum:** küçük AL'lerde (5–7.5 m) kullanılabilirlik ciddi arttı; AL = 10 m'de biraz düştü, çünkü üç hipotezli
monitör arızaları daha sık **alarmla** bildiriyor (tüm senaryolar ort. alarm %23 → %37). Bu bir zafiyet değil,
daha hassas tespitin bedeli; ama raporda saklanmamalı. Bedeli: sistem artık C'nin sağlığına bağlı ve bunu FDE ile
yönetiyoruz; C arızası A arızasıyla aynı anda olursa (A drift + C ölçek) hâlâ zor (ayar tohumlarında ~1.8 m).

### Mülakat soruları
- *Bir sensörü füzyona eklemek neden risklidir?* → En doğru sensör tahmini kendine çeker; bozulursa tüm sistemi
  sürükler. Bu yüzden eklenen her sensör için bir arıza hipotezi ve tespit/dışlama mekanizması gerekir.
- *C'yi neden ana çözüme göre değil C'siz çözüme göre sınadın?* → Ana çözüm C'yi içerdiği için C'yi "doğrular"
  (kendini doğrulama). Bağımsız referans gerekir.
- *Neden hız yerine konum alanında test?* → Hız hatası konumda zamanla birikir; C'siz çözümün hız belirsizliği büyük
  olduğundan hız alanında küçük ölçek hataları görünmez.
- *Solution separation hangi varsayıma dayanır?* → Alt çözüm, ana çözümün bilgisinin alt kümesidir (nested);
  bozulursa `P_sub − P_0` PSD olmaz ve test anlamsızlaşır (bizde %21 yanlış alarm olarak göründü).

---

## F7e — Ağ tıkanıklığı mı, saat hatası mı? (zaman hipotez testi)

### Sorun (dürüst sınama)
F7c'nin zaman monitörü yalnız **gecikme imzasına** bakıyordu: gecikme olağan aralıktan çıkınca "saat hatası" deyip
zaman damgasını düzeltiyordu. Ama gecikme gerçekten de artabilir (**ağ tıkanıklığı**). Bu durumda değer de zaman damgası
da doğrudur; paket yalnız geç gelir ve OOSM bunu zaten doğru işler. "Düzeltme" burada hatayı **bozar**:
A tıkanıklık senaryosunda F7d 0.23 → 0.35 m, F7c 0.99 → 1.06 m.
Yeni arıza türü: `congestion` → `t_arrival ← t_arrival + d_ek + U[0, jitter]` (z ve t_meas değişmez).

### Fikir: değer, zamanı ele verir
İki hipotez:
- **H_saat:** ölçüm, düzeltilmiş zamanda `t̂ = t_meas + ê` alınmıştır.
- **H_ağ:** ölçüm, etiketteki `t_meas` zamanında alınmıştır.

Paket, bu sensörü **içermeyen** bir referans çözümle (F7d'de diğer sensör + C) her iki zamanda karşılaştırılır:
```
NIS_ağ   = ν(t_meas)ᵀ S⁻¹ ν(t_meas)        NIS_saat = ν(t̂)ᵀ S⁻¹ ν(t̂)
LLR      = Σ ½ (NIS_ağ − NIS_saat)          (Gauss log-olabilirlik oranı, son 40 paket)
LLR > 3  → saat hatası → onar;   aksi hâlde etiketi koru (OOSM halleder)
İmkânsız paket (t_meas > t_arrival) → kesin saat hatası (tıkanıklık bunu üretemez)
```
**Fizik:** iki hipotez arasındaki konum farkı ≈ hız × ê. Araç hareket ederken ayrım güçlüdür. Araç dururken ayrım
yapılamaz, ama o durumda zaman hatası da konumu bozmaz; yani zararsızdır.

### Neden yalnız F7d'de açık? (önemli sınır)
Referansın kendisi doğru olmalı. C'siz durumda referans yalnız B'nin izi (σ = 3 m) ve ayrım için çok gürültülü.
Ayar tohumlarında saat kayması senaryosunu 0.84 → 0.92 m'ye kötüleştirdi. Bu yüzden `timing_hyp_test=None`
(otomatik) seçildi: test yalnız `fuse_velocity` açıkken çalışır. **F7c'nin tıkanıklık zaafı devam ediyor**; raporda
açıkça yazılmalı.

### Sonuçlar (test tohumları 0–29, 12 senaryo; F7d)
| senaryo | ayrım yok (eski) | **ayrım var** |
|---|---|---|
| A tıkanıklık | 0.350 m | **0.234 m (−33 %)** |
| B tıkanıklık | 0.202 | 0.202 |
| A saat kayması | 0.247 | 0.265 (+7 %, kanıt birikene kadar onarım gecikiyor) |
| B saat ofseti | 0.206 | 0.207 |
| diğer 8 senaryo | aynı | aynı |

Bütünlük değişmedi: HMI tüm senaryolarda 0, normalde alarm %0.1, medyan PL 5.65 m. Kullanılabilirlik (12 senaryo
ortalaması) AL 5 / 7.5 / 10 m'de %27 / 63 / 68 oldu.

**Takas:** gerçek saat hatasında küçük bir gecikme (kanıt toplanırken), buna karşılık gerçek tıkanıklıkta büyük bir
kazanç. Hipotez testi koyduğun her yerde bu takası göreceksin: hız mı, yanlış alarm mı?

### Mülakat soruları
- *Gecikme arttı; saat mi bozuk ağ mı yavaş, nasıl anlarsın?* → Gecikme istatistiği ikisini ayıramaz. Ölçülen değeri
  bağımsız bir referansla iki zaman etiketinde karşılaştırırım; değer hangi zamanla tutarlıysa o hipotez kazanır
  (log-olabilirlik oranı). İmkânsız paket görürsem kesin saat hatasıdır.
- *Ne zaman ayırt edemezsin?* → Hareket yokken (hız × zaman hatası ≈ 0) ya da referans çok gürültülüyken. Birincisi
  zararsızdır. İkincisinde testi kapattım ve bunu sınır olarak raporladım.
- *Neden bu sensörü içermeyen referans?* → Sensörün kendi izi kendi zaman etiketlerine uymuştur; kendini doğrular.

---

## F7f — Dur-kalk yörüngesi: manevra ile arıza çakışınca ne oluyor?

### Yörünge (analitik, `generate_speed_profile_trajectory`)
0–4 s seyir 2 m/s → 4–6 s fren (−1 m/s²) → **6–9 s duruş** → 9–11 s kalkış (+1.5 m/s²) → 11–16 s dönüş 3 m/s →
16–19 s yavaşlama → 19–25 s yavaş seyir 1 m/s. Düzde `s(τ) = v0·τ + ½aτ²`; dönüşler sabit süratte (ivmeli
dönüşün konumu Fresnel integrali gerektirir, kapsam dışı). Arıza pencereleri standart senaryolarla aynı; yani
arızalar bilerek fren, duruş ve kalkışla çakışıyor.
Çalıştırma: `python -m experiments.run_integrity --traj dur-kalk`

### Ortaya çıkan 2 zaaf (ayar tohumları 100–105) ve düzeltmeleri
**1) Manevra–arıza belirsizliği → yanlış suçlama.** Fren sırasında gecikmeli A'nın izi de (sabit hız modeli + gecikme)
geçici olarak tutarsızlaşır. B'nin arızası tam o anda başlarsa iki sensörün kanıtı yakın çıkar (ör. A 3.16, B 2.64).
"En büyüğü suçla" kuralı sağlam A'yı suçladı; o koşuda hata 1.67 → 4.81 m.
→ **Suçlama payı:** suçlunun kanıtı ikincinin en az 1.3 katı değilse karar "belirsiz" sayılır, sistem sabit R gibi
davranır (güvenli varsayılan). Dur-kalk B bias 1.53 → 1.27 m; standart yörüngede sonuç değişmedi.

**2) Son çare eksikliği → kör tahmin.** Birleşik senaryoda A kesintideyken elde yalnız B kalıyor, ama B gürültü
arızası yüzünden şüpheli (c = 0.02 → R × 50) ve neredeyse yok sayılıyor. Filtre sabit hız varsayımıyla kör
yürüyor. Standart yörüngede araç zaten sabit hızda gittiği için bu **sorunu gizliyordu**; dur-kalkta araç tam o
sırada yavaşladığı için hata 3–5 m'ye çıktı.
→ **Son çare kuralı:** diğer tüm konum sensörleri 0.5 s'dir sustuysa şüpheli sensörün güveni en az c = 0.1 olur (R × 10).
Bu, gürültü arızasının büyüklüğüyle de uyumlu: (9² + 3²)/3² ≈ 10. Dur-kalk birleşik 2.50 → 2.12 m (sabit R 2.25),
standart birleşik 1.66 → 1.59 m.

### Ders
Sabit hızlı tek bir yörünge, sabit hız modelinin kör tahminini "yeterince iyi" gösterip zaafları saklayabilir.
**Test senaryosunun çeşitliliği, algoritmanın kendisi kadar önemli.** Bu iki kural, testi çeşitlendirince ortaya çıktı.

### Kalan sınırlar (dur-kalkta, C'siz modda)
- B saat ofsetinde onarım sabit R'den biraz kötü (1.11 / 1.07 m, ayar tohumları).
- A tıkanıklıkta F7c'nin onarımı zararlı (bilinen, F7e). F7d (C'li) bu iki durumda da sağlam.
- Duruş sırasında saat/ağ ayrımı yapılamıyor; beklenen ve zararsız.

### Mülakat soruları
- *Algoritman neden sabit hızlı testte iyi, manevrada kötü olabilir?* → Sabit hız modeli manevrada geçici
  tutarsızlık üretir; bu arıza kanıtıyla karışabilir. Ayrıca veri kesildiğinde model kör tahmine döner ve bu
  sadece sabit hızda doğru çıkar.
- *Belirsiz durumda ne yapmalı?* → Karar vermemek, güvenli varsayılana (sabit R) dönmek. Yanlış suçlama, hiç
  suçlamamaktan daha pahalı.
- *Şüpheli sensörü neden tamamen atmadın?* → Tek veri kaynağı oysa, atmak kör tahmin demektir. Belirsizliği
  artırarak kullanmak (R şişirme), sıfır bilgiden iyidir.

---

## F7g — Taban çizgisi ve ż·δ kuramı (test tohumları 0–29 ve 0–19)

### 1) Eksik taban çizgisi: "sabit R + C (katmansız)"
F7d'nin kazancının ne kadarının hız sensöründen, ne kadarının bizim katmanımızdan geldiğini ayırmak için aynı üç
sensör, hiçbir güvenilirlik/bütünlük katmanı olmadan (yalnız OOSM) koşuldu.

| (12 senaryo ort.) | sabit R | sabit R + C | F7d |
|---|---|---|---|
| RMSE değişimi, standart yörünge | 0 | −55.0 % | **−71.7 %** |
| RMSE değişimi, dur-kalk | 0 | −61.5 % | **−73.8 %** |
| HMI (kov. PL / SS), standart | %9.1 | **%33.5** | **0** |
| HMI, dur-kalk | %9.4 | **%33.1** | **0** |

**Okuma:**
- Arızasız durumda kazancın tamamı C'den gelir. Katman o durumda bir şey katmaz, hatta dur-kalkta biraz
  bozar (0.20 → 0.25 m).
- Arıza altında kazanç katmandan gelir (katmansız → F7d): A bias 1.57 → 0.42, B bias 0.44 → 0.22,
  birleşik 1.14 → 0.52, C ölçek 1.41 → 0.82 m.
- Ortalamada F7d, katmansız füzyondan %26 (standart) / %16 (dur-kalk) daha doğru.
- **En önemli bulgu:** katmansız füzyon hem doğru hem tehlikeli. Hassas sensör kovaryansı küçültür, filtre kendine
  çok güvenir ve arıza altında zamanın %33'ünde (birleşik senaryoda %82) yanıltır. Doğruluk, güvenilirlik değildir.
- **Bedel:** arızasız, kesinti ve tıkanıklık senaryolarında F7d katmansız füzyondan %4–38 kötü.

### 2) ż·δ kuramı (rsf/timing_theory.py, experiments/run_timing_theory.py)
**Temel denklem:** zaman damgası δ kadar yanlışsa ölçüm başka bir anın değeridir: **δz ≈ ż · δ**. Konum
ölçümünde ż = v, yani hata ≈ v·δ. Açı ölçümünde ż = açısal hız (HAVELSAN SUIT'e köprü). Çerçeve karıştıran
sistemde Dünya dönmesi × cos(enlem) da eklenir; GNSS'teki Sagnac etkisi buna bir örnek.

**K1 — Zaman uyumsuzluğu çözüm ayrımını İKİ yoldan bozar** (D1: 7 hız × 3 gecikme × 10 tohum, arızasız)
- *Ortalama yolu:* eski alt çözüm v·τ geride → test istatistiği merkezi olmayan χ²₂(λ),
  λ = (vτ)ᵀ ΔP⁻¹ (vτ). Kuram (bir κ ölçek düzeltmesiyle) ölçümü tutturuyor: 4 m/s'de %16.8 / %15.7,
  %75.5 / %79.8, %50.1 / %52.9 (kuram/ölçülen, gecikme 0.15 / 0.4 / 0.8 s).
  - κ ≈ 0.5: ΔP gerçek ayrım gürültüsünü yaklaşık iki kat abartıyor (ana ve alt çözümler tam iç içe değil).
    κ yalnız arızasız ve hizalı veriden kestirildi.
- *Kovaryans yolu (beklenmedik bulgu):* eski P, süreç gürültüsünün τ boyunca büyümesini içermez → ΔP pozitif
  tanımlı olmaktan çıkar. **Araç dururken bile** %95–100 alarm üretir. F7c'deki "%100 alarm" ablasyonunun asıl
  sebebi buydu, v·τ değil.
- **Hizalı çözüm ayrımı (bizim yöntem):** her hızda ve gecikmede alarm ≤ %0.1.
- **Ders:** zaman hizalaması hem ortalama hem kovaryans için gereklidir.

**K2 — Saat/ağ ayrımının kuramı** (D2: 5 hız × 2 arıza türü × 20 tohum × 2 eşik)
- Paket başına beklenen kanıt: E[ℓ] = ± b(b/2 ∓ ε)/s². Burada b = v·ê, ε referans çözümün kendi yavaş hatası.
  - ε ≈ b/2 ise test kör olur; referansın doğruluğu ayırt edilebilecek en küçük b'yi belirler.
- Pencere (W = 40) sınırı: karar ancak W·E[ℓ] > a ise verilir. ε = 0'da bu, **b > s√(2a/W) ≈ 0.41 m**
  demektir ve sınır hızdan bağımsız bir konum farkıdır.
- **Saat hatası tespiti:** olasılıksal kuram ile ölçüm uyumlu (a = 3, v = 4 / 2 / 1 / 0.5 m/s:
  %95/%95, %75/%65, %55/%32, %15/%8).
- **Ortalama ölçütü** kararı koşu başına %86 (a = 3) ve %92 (a = 6) isabetle öngörüyor.
- **Açık soru:** ağ tıkanıklığındaki yanlış "saat" kararı ölçülen %10–25, kuram %1–11. Kuram bu oranı düşük
  tahmin ediyor. Olası (doğrulanmamış) sebep: olay başında ê kestirimi henüz oturmamış olması.
- **Kuramdan gelen tasarım önerisi:** eşiği a = 3 → 6 yapmak yanlış kararı %10–25 → %5–10'a indiriyor; karar
  biraz geç geliyor (v = 4'te 1.6 → 2.1 s), orta hızlarda tespit biraz düşüyor (v = 2'de %75 → %60).
  Varsayılan a = 3'te kaldı; o değer ayar tohumlarında seçilmişti.

**K3 — Gizli kalan zaman hatası küçük zararlıdır** (D3: 5 hız × 4 ofset × 10 tohum)
- Tespit oranı da zarar da v ile δ'ya ayrı ayrı değil, **yalnız v·δ çarpımına** bağlı:
  - v·δ = 0.4 m'de (v = 1, δ = 0.4) ve (v = 2, δ = 0.2) → %60 tespit, 0.052 / 0.053 m zarar.
  - v·δ = 0.8 m'de (2, 0.4) ve (4, 0.2) → %90 tespit, 0.194 / 0.196 m zarar.
- Kuramın sınırının (0.41 m) altında: tespit ort. %11, **gizli zarar en fazla 0.054 m**. Üstünde: tespit %93.
- **İkinci kapı:** δ, zaman izleyicisinin tolerans payından (0.1 s) küçükse izleyici hiç tetiklenmez. Bu yüzden
  (v = 4, δ = 0.1) %0 tespit verdi; zararı da 0.054 m'de kaldı.

### Mülakat soruları
- *"Gecikmeyi yok sayan çözüm ayrımı neden yanlış alarm verir?"* → İki sebep: (1) eski alt çözüm v·τ geride
  kalır; (2) eski kovaryans zaman içindeki belirsizlik büyümesini içermez, ΔP negatifleşir. İkincisi araç
  dururken bile alarm üretir.
- *"Saat hatası ile ağ gecikmesini neyle ayırıyorsun, ne zaman ayıramazsın?"* → Değerin hangi zaman etiketiyle
  tutarlı olduğuna bakarak (LLR). Ayırt edilebilen en küçük konum farkı s√(2a/W). Araç yavaşsa ya da referansın
  kendi hatası bu farkın yarısına yaklaşıyorsa ayıramam; ama o durumda zaman hatasının konuma etkisi de küçüktür.
- *"Neden tespit edilemeyen zaman hatası zararsızdır?"* → Zarar da tespit edilebilirlik de aynı büyüklüğe, v·δ'ya
  bağlı. Tespit sınırının altında kalan v·δ küçük, dolayısıyla zarar da küçük (bizde ≤ 0.054 m).
- *"Hassas bir sensör ekleyince sistem neden daha tehlikeli olabilir?"* → Kovaryans küçülür, filtre kendine aşırı
  güvenir. Arızayı göremeyen bir koruma seviyesi bu durumda yanıltır (katmansız füzyonda HMI %33).

---

## F7h — Titizlik deneyleri (experiments/run_rigor.py)

**R1 — Arıza büyüklüğü taraması** (standart yörünge, tohum 0–9)

| arıza | tespit sınırı (F7d) | tespit gecikmesi | HMI katmansız → F7d |
|---|---|---|---|
| A bias | ~2 m (%50), 4 m'de %100 | 3.5 s (2 m) → 1.2 s (8 m) | %15–76 → **0** |
| A drift | ~0.4 m/s | 9.9 s (0.4) / 4.9 s (0.8) | %12–69 → **0** |
| C ölçek hatası | ~%10 (%80) | — | %5–77 → **0** |

- Tespit sınırının üstünde F7d katmansızdan çok daha doğru (A bias 8 m: 3.12 → 0.34 m).
- **Sınırın altında** biraz daha kötü (A bias 0.5 m: 0.27 → 0.30 m).
- **Bulunan zaaf:** küçük drift'te (0.2 m/s) F7d 0.70 → 0.92 m, belirgin şekilde kötü. Teşhis: C'nin FDE'si sağlam
  C'yi yanlışlıkla dışlıyor; FDE kapalıyken F7d katmansız sürümle eşit. Sebep gerçek bir belirsizlik: araç x yönünde
  giderken A'nın x yönünde yavaş kayması ile C'nin ölçek hatası, C'siz çözüm açısından aynı imzayı verir. Ayırıcı
  ipucu (A–B uzaklaşması), B gürültülü olduğu için geç görünür. **Açık problem**, kural eklenmedi.

**R2 — Ayarda hiç görülmemiş 50 rastgele senaryo** (tohum 500–549; rastgele dur-kalk/dönüşlü yörünge, 1–2
rastgele arıza: tür, sensör, başlangıç, süre, büyüklük, yön)

| yöntem | RMSE ort / medyan | HMI | alarm | kullanılabilirlik AL 10 / 5 m |
|---|---|---|---|---|
| sabit R | 1.09 / 0.92 m | %2.7 | 0 | %100 / %99 |
| sabit R + C (katmansız) | 0.53 / 0.27 m | **%24.0** | 0 | %100 / %100 |
| F7c (C'siz) | 0.95 / 0.91 m | **0** | %10 | %79 / %0 |
| **F7d** | **0.40 / 0.25 m** | **0 (50/50 senaryo)** | %18 | %81 / %36 |

- F7d, katmansıza göre %24 daha doğru ve hiçbir senaryoda yanıltmadı.
- **Bedel:** alarm ve kullanılabilirlik. Katmansız sistem hiç alarm vermez ama zamanın %24'ünde yanıltır.
- 50 senaryonun 6'sında F7d katmansızdan %5'ten fazla kötü; çoğu küçük farklar (0.19'a karşı 0.14 m gibi). En
  büyüğü A gürültüsü + C ölçek hatası birlikteyken: 1.22'ye karşı 0.99 m.

**R3 — Eşik duyarlılığı** (F7d, 9 eşik × {×0.5, ×1.5}, tohum 500–519)
- 9 eşikten 8'i ±%50 değişimde RMSE'yi en fazla ±%5 oynatıyor. HMI **hiçbir ayarda** 0'dan çıkmadı.
- **Tek kritik eşik t_self** (öz tutarlılık): yarıya inince RMSE +%30, kullanılabilirlik %74 → %40 (sağlam
  sensörler de şüpheli sayılmaya başlıyor). ×1.5'te etkisiz.
- Sonuç: "her senaryoya bir kural ve bir eşik" eleştirisine karşı veri. Sistem tek bir eşiğe duyarlı ve hangisi
  olduğunu biliyoruz.

**R4 — Çalışma süresi** (saf Python, tek çekirdek, bu makine): OOSM 11 ms, F7c 16 ms, F7d 46 ms hesap / 1 s
simülasyon. F7d gerçek zamandan 22 kat hızlı; 4 paralel filtre + OOSM yeniden işleme bu bütçeye sığıyor.

### Mülakat soruları
- *"Sisteminin tespit edemediği en küçük arıza ne?"* → A bias ~2 m, drift ~0.4 m/s, hız ölçek hatası ~%10.
  Altında kalan arızalarda bütünlük yine korunuyor (HMI 0) ama doğrulukta küçük bir bedel var.
- *"Eşikleri senaryolarına göre ayarlamadın mı?"* → Ayar 100–109 tohumlarında yapıldı. Hiç görülmemiş 50 rastgele
  senaryoda HMI 0 kaldı; 9 eşiğin 8'i ±%50 değişime duyarsız.
- *"Bilinen en büyük zaafın ne?"* → Yavaş bir konum drift'i ile hız sensörünün ölçek hatası belirli geometride
  ayırt edilemiyor. FDE o durumda sağlam hız sensörünü dışlayabiliyor.

---

## F7i — Kompakt mimari ve kullanım arayüzü (davranış değişmedi)

### Ne değişti?
- **reliability.py bölündü** (779 satır → 5 dosya). Metotlar satır satır aynen taşındı, sınıf üç "mixin"den
  miras alıyor:
  - `reliability.py`: döngü (receive), filtreler, toplu çalıştırma, hipotez alt çözümleri
  - `reliability_params.py`: tüm eşikler, grup rehberiyle
  - `reliability_trust.py`: güven ve suçlama
  - `reliability_arbiter.py`: hız sensörü (hakem + FDE)
  - `reliability_timing.py`: zaman izleme
- **Kanıt:** 7 senaryo × 2 yörünge × 2 tohum × 5 yapılandırma = 140 koşunun bütün çıktıları (x, P, güvenler, izler,
  alt çözümler, kararlar, istatistikler) düzenleme öncesiyle **bit bit aynı**.
- **Tek giriş noktası:** `rsf/fusion_api.py` → `ReliableFusion(profile="F7d")`
  - `receive(paket)`: paketler varış sırasıyla verilir.
  - `output(t)`: konum, hız, P, **çevrimiçi koruma seviyesi**, alarm, kullanılabilirlik, sensör güvenleri ve
    durumları, hız sensörünün dışlanıp dışlanmadığı, saat onarımındaki sensörler.
  - Profiller: "F7d" (önerilen), "F7c", "katmansız" (yalnız karşılaştırma için).
  - Canlı arayüzün PL'i, deneylerde toplu hesaplanan PL ile **bit bit aynı** (tests/test_fusion_api.py).
- **CSV girişi:** `read_measurements_csv` → sütunlar `sensor_id, t_meas, t_arrival, z1, z2, sigma, kind`.
- **Örnek:** `python -m examples.ornek_kullanim` (CSV üretir, okur, saniye saniye çıktı yazar).

### Örnekte görülen iki gözlem (sıradaki iyileştirme adayları)
1. A, 9 s'de doğru şekilde şüpheli ilan edildi; ama arıza 16 s'ye kadar sürerken 13 s'de "toparlanma"ya geçti ve
   hata 3 m'ye çıktı. Bütünlük korundu: alarm açıktı, PL hatanın üstündeydi. Olası sebep: dönüş sırasında
   A–B ayrışması (d) eşiğin altına iniyor. Doğrulanmadı.
2. Arıza bittikten sonra, 23 s'de A yeniden şüpheli sayıldı (geç yanlış şüphe).

### Mülakat soruları
- *"Kodu nasıl düzenledin, davranışın değişmediğini nasıl bildin?"* → Önce 140 koşunun bütün çıktılarını kaydettim.
  Düzenlemeden sonra aynı koşuları bit bit karşılaştırdım (karakterizasyon testi / golden master). Sadece "testler
  geçiyor" demek yetmez; testler her davranışı kapsamaz.
- *"Bu sistemi gerçek bir araçta nasıl kullanırsın?"* → Her paket gelince `receive`, kontrol döngüsü her
  istediğinde `output`. `alarm` ya da `available = False` ise kestirime güvenme ve güvenli moda geç. Gerçek
  sensörde önce R (σ) ve olağan gecikme aralıkları ölçülmeli; eşikler simülasyonda ayarlandı.

## F7j — Mutlak referans kapısı ve iç içe alt çözümler (davranış düzeltmesi)

### Sorun (F7i örneğinde görüldü)
1. A'da 4 m bias sürerken A 13 s'de "toparlandı" ve hata 3 m'ye çıktı.
2. Arıza bittikten sonra 23 s'de A yeniden şüpheli sayıldı.
3. Arıza sonrasında sürekli alarm oluştu: "B arızalı" alt çözümünün ΔP'si patladı.

### Kök nedenler
- **Hakem yalnız yer değiştirmeye bakar.** Pencerede A'nın konum *değişimi* C'nin hızıyla uyuşuyorsa A'yı aklar.
  Ama sabit bir bias değişimde görünmez: bias sürerken A "tutarlı" görünür.
- **Hız destekli alt çözümler iç içe (nested) değildi.** Bu alt çözümler konum sensörlerine tam güven veriyordu,
  ana çözüm ise şüpheli A'ya düşük güven. Yani alt çözüm "ana eksi bir sensör" değildi. Çözüm ayrımı testi iç içe
  olmayı varsayar; bu bozulunca ΔP anlamsızlaşır.

### Düzeltme (iki parametre, ikisi de varsayılan açık)
- `ref_gate` (**mutlak referans kapısı**): Bir sensörü suçlamak ya da aklamak için hakemin yer değiştirme kararı
  artık yetmez. Sensörün ölçüsü, *diğer konum sensörü + C* ile kurulan referans çözüme göre de değerlendirilir:
  - 10 ölçünün ortalama NIS'i 6.0'ın üstündeyse sensör "tutarsız" sayılır (suçlanabilir).
  - 3.0'ın altındaysa "tutarlı" sayılır (aklanabilir).
  - Arada kalırsa durum korunur. Bu bir histerezistir: kararın sürekli gidip gelmesini önler.
  - Bölüm (episode) sonundaki otomatik aklama da bu kapıdan geçer.
- `nested_trust`: Alt çözümler de ana çözümün güvenlerini kullanır; böylece gerçekten "ana eksi bir sensör" olur.
- **Hız füzyonu kapalıyken (F7c profili) davranış bit bit aynıdır** (test ile).

### Sonuç: ayar tohumları 100–109, F7d eski → yeni
| | RMSE | alarm | kullanılabilirlik (AL 10 m) |
|---|---|---|---|
| standart | 0.320 → 0.310 | %29.9 → %5.6 | %69.5 → %91.9 |
| dur-kalk | 0.363 → 0.350 | %31.0 → %7.0 | %68.2 → %90.5 |

HMI her yerde 0. Önceki "alarm bedeli" büyük ölçüde iç içe olmama hatasıymış.

### Titizlik (test tohumları, run_rigor)
- Görülmemiş 50 senaryo: RMSE 0.404 m, HMI 0/50, alarm %6.7 (önce %18.2), kullanılabilirlik AL10 %91.7 (önce %80.7).
- **Bedel 1:** 2 m bias'ı tespit oranı %50'den %30'a düştü. Kapı daha temkinli; 2 m sınırda bir büyüklük.
  4 m bias'ta ise RMSE 0.547'den 0.484'e iyileşti.
- **Bedel 2:** 506 numaralı senaryo kötüleşti (0.19 → 0.33 m; katmansız 0.14 m).
- Hassasiyet: yine yalnız t_self kritik. HMI tüm ayarlarda 0.
- Hız: 1 s'lik simülasyon için 40.9 ms (gerçek zamandan 24× hızlı).

### Mülakat soruları
- *"Sensörü geri kabul etmeye nasıl karar veriyorsun?"* → İki bağımsız kanıt istiyorum:
  1. Hız sensörüyle yer değiştirme uyumu (göreli kanıt).
  2. Diğer sensör + hız ile kurulan referansa göre NIS (mutlak kanıt).

  Yalnız göreli kanıt sabit bias'ı göremez. Eşikler arasında histerezis var.
- *"Çözüm ayrımında 'iç içe' neden önemli?"* → Test, ana çözümle alt çözüm farkının kovaryansını
  ΔP = P_alt − P_ana olarak kurar. Bu ancak alt çözüm, ana çözümün bilgisinin bir alt kümesini kullanırsa
  pozitif yarı-tanımlı olur. Alt çözüm şüpheli sensöre ana çözümden *fazla* güvenirse ΔP bozulur ve test sahte
  alarm verir. Bunu ölçerek bulduk: alarm oranı %30'dan %6'ya indi.

### Test tohumları 0–29 (F7j sonrası, run_integrity)
- Standart: F7d −%71.9 (katmansız −%55.0), HMI 0 (katmansız %33.5), alarm %7.7 (normal senaryoda %0.1),
  kullanılabilirlik AL10 %89.5.
- Dur-kalk: F7d −%74.6 (katmansız −%61.5), HMI 0 (katmansız %33.1), alarm %10.4, AL10 %86.9.

## F9 — Paketleme: "GitHub'dan çek, kur, çalıştır"

- **Paket:** `src/` klasörü `rsf/` oldu (gerçek bir Python paketi). `pyproject.toml` ile kurulur:
  `python -m pip install -e ".[test]"`. `-e` (editable) kodu kopyalamaz, klasöre bağlar; düzenlediğin kod hemen etkili olur.
- **Bağımlılıklar:** Çekirdek yalnız numpy ister. matplotlib yalnız deneyler ve testler için (`[experiments]`, `[test]`).
  Eski `requirements.txt` UTF-16 kodlu bir `pip freeze` çıktısıydı ve Windows'a özgü colorama içeriyordu;
  Linux/macOS'ta kurulumu bozardı. Yerine UTF-8 ve alt sınırlı sürümler kondu.
- **CI (GitHub Actions):** Her push'ta 3 işletim sistemi × 4 Python sürümünde (3.10–3.13) testler ve örnek çalışır.
  README'deki rozet yeşilse "başkasının makinesinde de çalışıyor" iddiası kanıtlı olur.
- **Tek komutla deneyler:** `python -m experiments.run_all` (13 deney + özet şekil) → `results/*.txt`, `results/summary.md`.
- **Temiz klon denemesi:** boş klasöre klonla → yeni venv → kur → başka klasörden `import rsf` → 141 test → örnek. Geçti.
- **Lisans:** MIT (herkes kullanabilir, telif satırı kalmak şartıyla).

### Mülakat soruları
- *"Projeni başkası nasıl kullanır?"* → `git clone`, `pip install -e .`, `from rsf import ReliableFusion`.
  CI üç işletim sisteminde her commit'i sınıyor.
- *"Neden requirements.txt'de kesin sürüm yok?"* → Bu bir kütüphane; kesin sürüm sabitlemek kullanıcının diğer
  paketleriyle çakışır. Alt sınır yeterli; tekrar üretilebilirlik CI ve sabit tohumlarla sağlanıyor.
