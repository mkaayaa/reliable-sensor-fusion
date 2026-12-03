# PROGRESS — Bağımsız Proje Kaydı

Son güncelleme: 3 Aralık 2026

## Genel durum
- Aktif proje: **SAYZEK — Gecikmeli ve Çelişkili Sensör Ölçümlerinde Güvenilirlik Tabanlı Konum ve Hız Kestirimi**
- Sıradaki proje: HAVELSAN SUIT — Güvenilirlik İzlemeli Yönelim Kestirimi (SAYZEK bittikten sonra)
- Aşama: **SAYZEK yayında: github.com/mkaayaa/reliable-sensor-fusion — v1.0.0 sürümü (3 Ara 2026), CI 12/12 yeşil (Linux/Windows/macOS × Python 3.10–3.13), 141 test. Kalan (opsiyonel): Türkçe teknik rapor, mülakat turu, LinkedIn; sonra HAVELSAN SUIT. Açık problemler: küçük drift'te C-FDE yanlış dışlama; tıkanıklıkta yanlış saat kararı; 2 m bias tespiti %30.**
- Tahmini ilerleme (SAYZEK): ~%98 (kod, deneyler, paket, README, GitHub, CI, sürüm tamam; teknik rapor kaldı)
- Projenin konumlandırması (kullanıcı hedefi: CV'de öne çıkacak, literatüre değer katan iş): "Gecikmeli ve arızalı sensörlerle konum kestiriminde, her tahminin ne kadar güvenilir olduğunu gerçek zamanlı söyleyen ve bunu ölçen sistem." "Literatürde ilk" İDDİA EDİLMEZ; "bildiğimiz kadarıyla" + sistematik tarama.
- Çalışma usulü (1 Ara): kullanıcı "önce projeyi hızlı çıkaralım, teknik derinliği sonra öğrenirim" dedi. Claude kodu yazar + test eder + dosyaları proje klasörüne koyar; kullanıcı kendi makinesinde test/grafik/commit yapar. Her modülün özeti ve mülakat soruları `docs/OGRENME_NOTLARI.md`'de birikir.

## Tamamlanan görevler
- [x] İki teknik devir dokümanının (8+8 sayfa) ayrıntılı analizi
- [x] Doküman denklemlerinin kontrolü (KF denklemleri, Joseph formu, χ²(2) eşikleri, Şekil 3 K=c/(c+1), Şekil 4 α(τ), 286 Hz → 3,5 ms)
- [x] Dış kaynak doğrulaması: VQF Python API ve manyetik reddetme parametreleri, BROAD makalesi (39 kayıt, 23 bozulmasız / 16 bozulmalı, 2000/7 Hz, alan adları ve birimler), FilterPy sürüm durumu
- [x] Git 2.56.1 kuruldu, global user.name / user.email ayarlandı
- [x] Proje klasörü: `C:\Users\Muhammed\Projects\reliable-sensor-fusion` (OneDrive dışında)
- [x] `.venv` sanal ortamı Python 3.11.9 (python.org) ile kuruldu, VS Code yorumlayıcısı seçildi
- [x] numpy 2.4.6, matplotlib 3.11.2, pytest 9.2.0 kuruldu ve import ile doğrulandı; `requirements.txt` üretildi
- [x] `.gitignore` (.venv/, __pycache__/, .pytest_cache/, .vscode/, results/) + `git init`; `git status` yalnızca .gitignore ve requirements.txt gösterdi

## Kesinleşen kararlar
| # | Karar | Gerekçe |
|---|-------|---------|
| K1 | Fiziksel donanım yok; tamamen Python simülasyonu ve açık veri | Kullanıcı kısıtı |
| K2 | SAYZEK önce, HAVELSAN sonra | KF/kovaryans altyapısı quaternion çalışmasına temel |
| K3 | Referans gerçeklik (ground truth) yalnızca değerlendirmede kullanılır, filtreye girmez | Veri sızıntısı önleme |
| K4 | Durum vektörü x = [px, py, vx, vy]ᵀ, ölçüm yalnızca konum | Doküman kapsamı |
| K5 | KF'yi kendimiz yazacağız; FilterPy yalnızca çapraz doğrulama referansı | Öğrenme hedefi; FilterPy 1.4.5 uzun süredir yeni sürüm almadı |
| K6 | Her modül test edilmeden sonraki adıma geçilmez | Çalışma kuralı 7 |
| K7 | Python 3.11.9 (python.org) kullanılır; varsayılan Microsoft Store 3.12 kullanılmaz | Store sürümünün sandbox yol yönlendirmeleri venv/paketlerde sorun çıkarabilir; doküman 3.11 öneriyor |
| K8 | Proje OneDrive senkronu dışında tutulur | .venv'deki binlerce dosya senkron/kilit sorunu yaratır |
| K9 | Bağımlılıklar ihtiyaç doğdukça eklenir (şimdilik numpy, matplotlib, pytest) | Gereksiz kapsam büyütmeme |
| K10 | Sensör B profili: A hassas ama gecikmeli, B gürültülü ama düşük gecikmeli | Gerçek bir trade-off; gecikme yönetiminin değerini ölçülebilir kılar |
| K11 | Gerçek yörünge analitik formüllerle üretilir (CV + sabit dönüş, parçalı), filtrenin CV+Q modeliyle değil | Ters suçtan (inverse crime) kaçınmak; manevrada model uyumsuzluğu oluşsun |
| K12 | Yörünge örnekleri adım adım toplanmaz, kapalı formülle hesaplanır | Kayan nokta hatası birikmez |
| K13 | Parçalı yörüngede sürat sabit; ivmeli (sürat değişen) bölüm şimdilik yok | Kapsamı küçük tutmak; gerekirse sonra eklenir |
| K14 | Sensör senaryosu: A 10 Hz σ=1 m gecikme U[0.3,1.0] s; B 10 Hz (+0.05 s kaydırma) σ=3 m gecikme U[0,0.1] s; ikisinde %10 kayıp | K10'un somut hâli; değerler deneylerde değişebilir |
| K15 | Ölçüm paketinde gerçek konum yok; yalnız z ve nominal R=σ²I | Veri sızıntısı önleme |
| K16 | Rastgelelik: ana tohum → SeedSequence.spawn ile sensör başına bağımsız üreteç; tüm rastgele sayılar kayıptan önce çekilir | Tekrar üretilebilirlik ve adil karşılaştırma |
| K17 | Paketler filtreye varış zamanına göre sıralı verilir | Gerçek sistem davranışı; OOSM problemini doğurur |
| K18 | KF kendimiz yazıldı: olay tabanlı Δt, Q = G diag(σa²) Gᵀ, K = solve(S, HP)ᵀ, Joseph formu, P simetrikleştirme | Öğrenme + sayısal kararlılık |
| K19 | Başlatma ilk ölçümle (konum=z, hız=0, hız std=5 m/s) | Gerçek başlangıç durumu kullanılmaz (sızıntı yok) |
| K20 | FilterPy bağımlılık değil; doğrulama bağımsız "ders kitabı" formülüyle ve NEES/NIS tutarlılık testiyle yapıldı | Ek bağımlılık yok; tutarlılık testi daha güçlü kanıt |
| K21 | σa henüz seçilmedi; tek tohumda 0.1 / 0.5 / 2.0 denendi | Seçim çok tohumlu deneyle (F9) ve test verisinden ayrı yapılacak |
| K22 | F4 "ideal" mod: ölçümler t_meas anında ulaşmış sayılır | F5 gecikme yöntemleri için üst sınır |
| K23 | Değerlendirme: 100 Hz çıkış ızgarası, t ≥ 1 s, 30 tohum (0–29), tüm yöntemlerde aynı tohumlar; RMSE + ANEES | Adil, tekrar üretilebilir karşılaştırma |
| K24 | Çıkış tahmini filtre durumunu değiştirmeden (predicted_at) üretilir; nedensellik testle korunur | Gelecek bilgisinin sızmaması |
| K25 | F5 değerlendirmesi gerçek zamanlı: t çıktısı yalnız t_arrival ≤ t paketlerle; OOSM'nin geriye dönük düzeltmeleri geçmiş çıktılara yazılmaz | Zamansal sızıntı önleme |
| K26 | OOSM = geri sar + yeniden oynat; zaman tabanlı tampon (varsayılan 1.5 s > en büyük gecikme 1.0 s); tampon dışı → reddet; tampon hiç budanmadıysa daha eski ölçüm gelince yeniden başlatma | Basit ve kesin; ideal ile birebir eşitlik testle kanıtlandı |
| K27 | Sonraki aşamalarda varsayılan σa = 2.0 (F4/F5'te tutarlı) | F9'da ayrı ayar tohumlarıyla yeniden değerlendirilecek |
| K28 | Arızalar paketlere sonradan uygulanır; nominal R değişmez; etiketler ayrı sözlükte | Sensör arızasını bilmez; etiket sızıntısı yok |
| K29 | 7 sabit senaryo (normal, A bias 4 m, B bias 8 m, A drift 0.4 m/s, B gürültü +9 m, A kesinti, birleşik); arızalar dönüşle çakışık; gürültü arızası tohumu 1000+seed | Manevra/arıza ayrımı sınansın; tekrar üretilebilirlik |
| K30 | Tüm güncellemeler DelayedFusion._apply üzerinden; kapı OOSM yeniden oynatmada da uygulanır; paket kararı = son karar | F7 adaptif R aynı noktaya eklenecek |
| K31 | Temel çizgiler: sabit R, NIS kapı %99 (9.210), %95 (5.991) — hepsi OOSM 1.5 s | F7'nin geçmesi gereken çıta |
| K32 | Kapsam genişletme (kullanıcı kararı): 3. sensör C = HIZ sensörü (odometri), sıcak yedek / hakem; baştan beri çalışır, normalde füzyona girmez | Farklı türde ölçüm → ortak mod arızası riski az; drift atamasını çözer; araç üstü → düşük gecikme |
| K33 | Kullanıcının "4. eleman" fikri = sensör değil, olay kaydedici + öğrenen hakem → F8 (ML) kapsamında; önce F7a/F7b | Kayıt yeni bilgi eklemez, bilginin kullanımını iyileştirir |
| K34 | F7a mimarisi: sensör başına iz filtresi + ana füzyon; R_adaptif = R0/max(c, ε); olay tabanlı tek seferlik suç ataması (birikimli öz-NIS kanıtı), gürültü kuralı, histerezisli toparlanma; şüpheli ilanında tampon yeniden işlenir | Tasarım 3 iterasyonla geldi (bkz. OGRENME_NOTLARI F7a) |
| K35 | Tohum ayrımı: ayar 100–109, sağlamlık 200–219, test 0–29 | Aşırı uyum / test sızıntısı önleme |
| K37 | F7b: C = hız sensörü (20 Hz, σ 0.1 m/s, 0–20 ms, %2 kayıp); Measurement'a `kind` alanı; C ana füzyona girmez | Hakemin katkısını ayrı ölçmek; hakem arızasının tahmini doğrudan bozmaması |
| K38 | Hakem özelliği: ölü hesap yer değiştirme karşılaştırması, W = 5 s, 1 s gecikme payı; kurallar: olay ataması (önce hakem), kayma kuralı (2 s ort. > 7, diğeri < 3), hakem sağlığı, serbest bırakma sonrası W+1 s bekleme | Ayar tohumlarında seçildi; bekleme süresi geri-sıçrama hatası nedeniyle eklendi |
| K39 | Yeni arıza türü: scale (ölçek hatası, odometri için) | Hakemin kendi arızasını sınamak |
| K40 | Ana katkı = 1+2 (kullanıcı kararı): gecikme farkındalıklı bütünlük izleme + zaman damgası arızaları | Literatür taramasında SS ve zaman hataları ayrı ayrı biliniyor; OOSM ile birleşimi akademik literatürde ilk taramada görülmedi |
| K41 | Bütünlük: Kalman çözüm ayrımı (alt çözüm = diğer sensörün izi), P_FA = P_MD = P_int = 1e-3, K = √(−2 ln α), PL = max(PL₀, PL_s); alt çözümler şimdiki ana ilerletilir | Bilinen yöntem + gecikme farkındalığı |
| K42 | Zaman alanı izleme: 3 s ısınmada gecikme aralığı/ortalama öğrenilir; imkânsız paket veya son 10 paketin ≥ %50'si aralık (±0.1 s) dışı → saat arızası; tepki = ONARIM (ê = ort. gecikme − μ), c = 0.5 | Dışlama ayar tohumlarında sonucu kötüleştirdi (değer doğru, yalnız zaman yanlış) |
| K43 | Uyarı sınırı AL uygulamaya bağlı; tek değer yerine kullanılabilirlik–AL eğrisi raporlanır | AL'yi sonucu güzel gösterecek şekilde seçmemek |
| K44 | F7d: C (hız) ana füzyona girer (`fuse_velocity`, varsayılan False — F7c davranışı korunur); 3 hipotezli SS: A→B+C, B→A+C, C→A+B | PL'yi küçültmek; F7c sonuçları değişmeden kalır |
| K45 | C için FDE: "C arızalı" çözüm ayrımı testi konum alanında, pencere 10, eşik 4.61/2.0, A–B uyumu d < 1.0 (ayar tohumları 100–109) | Hız-NIS testi ölçek hatasını görmedi; ana-tutarlılık kuralı A drift'te yanlış dışladı |
| K46 | Alt çözümler C'ye ana çözümle aynı güveni verir (iç içe yapı) | Aksi hâlde normal senaryoda %21 yanlış alarm |
| K47 | Yeni arıza türü `congestion` (yalnız t_arrival gecikir); senaryolar A tıkanıklık (+0.4 s + U[0,0.2], 8–18 s), B tıkanıklık (+0.5 s + U[0,0.3]) | Zaman onarımının dürüst sınaması |
| K48 | Saat/ağ ayrımı: bu sensörü içermeyen referansa karşı iki zaman etiketinde NIS; LLR = Σ½(NIS_etiket − NIS_düzeltilmiş), pencere 40, eşik 3; imkânsız paket → kesin saat | Ayar tohumları 100–109'da tarandı (eşik 3/6/10, pencere 20/40) |
| K50 | Dur-kalk yörüngesi (analitik, ivme yalnız düzde): seyir/fren/3 s duruş/kalkış/3 m/s dönüş/yavaşlama; `--traj dur-kalk` | Manevra çeşitliliği; arızaların manevrayla çakışması |
| K51 | Suçlama payı: kanıt_max ≥ 1.3 × kanıt_ikinci değilse belirsiz (t_blame_ratio) | Dur-kalkta fren + B bias çakışmasında sağlam A suçlandı (4.81 m) |
| K52 | Son çare: diğer konum sensörleri ≥ 0.5 s sessizse şüpheliye en az c = 0.1 | Tek kaynak yok sayılınca kör tahmin; yavaşlamada 3–5 m hata |
| K53 | Taban çizgisi "sabit R + C (katmansız)" tüm karşılaştırmalara eklendi | F7d kazancının C'den mi katmandan mı geldiğini ayırmak (literatür taraması sonrası eksik olarak belirlendi) |
| K54 | Kuramın genel biçimi δz ≈ ż·δ (konumda v·δ); enlem/Dünya dönmesi yalnız genelleme örneği, ayrı iş değil | Kapsamı büyütmeden kuramı genelleştirmek; HAVELSAN SUIT'e köprü (açısal hız × δ) |
| K55 | K1 kuramında tek ölçek düzeltmesi κ, yalnız arızasız + hizalı veriden kestirilir | Gecikmeyi yok sayan sonuçlara uydurma (sızıntı) yapmamak |
| K56 | LLR eşiği a = 3 korunur; a = 6 kuramın önerdiği seçenek olarak raporlanır | Varsayılan ayar tohumlarında seçildi; değiştirmek tüm sonuçları yeniden koşmayı gerektirir |
| K57 | Titizlik: görülmemiş senaryo ailesi tohum 500–549 (eşik seçiminde hiç kullanılmadı); duyarlılık ×0.5 / ×1.5 | Senaryo aşırı uyumu eleştirisine karşı |
| K59 | reliability.py mixin'lere bölündü (trust / arbiter / timing / params); metotlar aynen taşındı | Okunabilirlik ve anlatılabilirlik; davranış 140 koşuda bit bit aynı (karakterizasyon testi) |
| K60 | Kullanım arayüzü ReliableFusion (receive / output), çevrimiçi PL, profiller F7d / F7c / katmansız; ReliabilityParams düz bırakıldı (geriye uyumluluk), gruplar belgede | Sistemi kullanılabilir kılmak; mevcut deney ve test çağrılarını bozmamak |
| K61 | Şu an tam olarak 2 konum sensörü (hipotez başına tek alt çözüm); daha fazlası açık hata ile reddedilir | Sessizce yanlış alt çözüm kurmamak |
| K62 | Mutlak referans kapısı (ref_gate): hakem suçlama/aklaması için sensörün "diğer konum sensörü + C" referansına göre ort. NIS'i de > 6.0 (suçla) / < 3.0 (akla) olmalı, pencere 10; bölüm sonu aklaması da kapıdan geçer | Hakem yalnız yer değiştirmeye bakar, sabit bias'ı göremez (F7i örneği: 13 s erken toparlanma) |
| K63 | nested_trust: hız destekli alt çözümler konum sensörlerinde de ana çözümün güvenlerini kullanır | Çözüm ayrımı iç içe olmayı varsayar; bozulunca ΔP patlıyor ve sahte alarm (ayar tohumlarında alarm %30 → %6) |
| K64 | Paket adı src → rsf; pyproject (setuptools), `pip install -e ".[test]"`; tek bağımlılık numpy (matplotlib yalnız deneyler/test) | Başkası GitHub'dan çekip sorunsuz kurabilsin |
| K65 | requirements.txt UTF-16 pip freeze yerine UTF-8, sürüm alt sınırlı; MIT lisansı; GitHub Actions (Linux/Windows/macOS × Py 3.10–3.13) | Windows'a özgü colorama ve kesin sürümler başka makinede kurulumu bozuyordu |
| K58 | Küçük drift'te C-FDE yanlış dışlaması "bilinen sınır" olarak kaydedildi, kural eklenmedi | Gerçek bir belirsizlik (aynı imza); yeni kural aşırı uyum riski |
| K49 | Hipotez testi yalnız fuse_velocity açıkken (timing_hyp_test=None → otomatik) | C'siz referans (B izi) zayıf; F7c'de saat kaymasını 0.84 → 0.92 m'ye kötüleştirdi |
| K36 | F7a parametreleri: window 5, t_self 4.64, t_blame 3.0, t_cross 9.21, t_cross_low 3.0, t_persist 0.3 s, t_memory 1.0 s, t_recover 1.0 s, τ 1.0 s, c_min 0.02, gürültü 8 anomali / 2 s | Ayar tohumlarında seçildi; teorik χ² eşiklerinden başlandı |

## Henüz kesinleşmemiş kararlar (öneri durumunda)
- Simülasyon parametreleri (60 s, 0,01 s, A: 10 Hz/1 m, B: 5 Hz/3 m, gecikme 100–1000 ms, kayıp %10–30)
- Sensör B'nin profili (şu an A'dan her yönüyle kötü → füzyon katkısı zayıf kalabilir)
- Güven katsayısı c'nin özelliklerden nasıl hesaplanacağı (tanımsız)
- R_adaptif = R0 / max(c, ε) formülü
- Gecikme yönetimi: reddetme vs. yeniden oynatma (OOSM) tampon boyutu ve tampon dışı politika
- Config biçimi (YAML → ek bağımlılık; alternatif: TOML/tomllib veya dataclass)
- ML aşaması yapılacak mı

## Açık riskler / çözülmemiş problemler
- R'yi büyütmek bias'ı yok etmez, yalnızca etkisini yavaşlatır
- NIS artışı manevra (model hatası) ile sensör arızasını ayırt edemez
- Ters suç (inverse crime): gerçek yörünge filtre modeliyle aynı modelden üretilirse sonuçlar iyimser olur
- Gerçek zamanlı değerlendirme tanımı: OOSM sonrası geriye dönük düzeltilmiş tahminler gerçek zamanlı performans gibi raporlanmamalı
- NEES (filtre tutarlılığı) metriği planda yok → eklenmeli
- Bilimsel özgünlük doğrulanmadı; adaptif R (Mehra, Sage-Husa vb.), χ² testi ve OOSM (Bar-Shalom) literatürde yerleşik

## Öğrenilen konular
- Store Python vs python.org Python; `py` launcher ile sürüm seçimi (`py -3.11`)
- Sanal ortam (venv) mantığı; etkinleştirme terminal oturumuna özeldir
- `python -m pip` neden tercih edilir
- PATH ve yeni kurulan programdan sonra terminali yeniden açma
- Terminal istemi (`PS ...>`) komut değildir; `PS` = Get-Process alias'ı
- Komut çalıştırmadan önce terminal yolunu kontrol et
- `.gitignore` ve `git status` ile doğrulama
- Kaydedilmemiş dosya göstergesi (sekmedeki ●)

## Karşılaşılan problemler (çözüldü)
- `git` tanınmıyordu → Git kuruldu
- `code .` yanlış projeye (bitirme projesi) düştü → File → Open Folder ile doğru klasör açıldı
- Prompt metni komut olarak yapıştırıldı → zararsız hata
- İki komut tek satıra yapıştırıldı (`--versionpython`) → ayrı çalıştırıldı

## Oluşturulan dosyalar
- PROGRESS.md
- .gitignore, requirements.txt (proje deposunda)

## Başarılı testler
- Ortam doğrulama: `import numpy, matplotlib, pytest` → 2.4.6 3.11.2 9.2.0
- `tests/test_environment.py::test_identity_multiplication` PASSED (1 passed in 0.25s)

- F1: `generate_constant_velocity`, `generate_constant_turn`, `generate_piecewise_trajectory` — 12 test (Claude ortamında 12 passed; hata enjeksiyonuyla testlerin hatayı yakaladığı doğrulandı)

- F2: 12 test (örnekleme zamanları, gürültü istatistiği, R=σ²I, gecikme sınırları, kayıp oranı, kayıp-gürültü bağımsızlığı, varış sıralaması, sıra dışı varış, seed tekrar üretilebilirliği) — Claude ortamında 24 passed toplam; hata enjeksiyonu ile doğrulandı
- F2 örnek çalıştırma (seed=42): A 228, B 227 paket; 179 paket sıra dışı geldi

- F3: 13 test (F/Q/H boyut ve kapalı form, F(Δt) bileşimi, CV tahmini, geriye tahmin hatası, belirsizlik artışı/azalışı, ders kitabı formülüyle eşitlik, R uç değerleri, ölçümle başlatma, uyumlu durumda ANEES≈4 / ANIS≈2, düz yolda KF < ham ölçüm) — toplam 37 passed; hata enjeksiyonuyla doğrulandı
- F3 ilk deney (tek tohum): σa=0.1 → 1.87 m, 0.5 → 0.67 m, 2.0 → 0.51 m konum RMSE; ham 1.36 m. Küçük σa dönüşte geride kalıyor, NIS eşiği %30 aşılıyor.

- F4: 11 yeni test (predicted_at değiştirmez/eşdeğer, çıkış boyutu ve ilk ölçüm öncesi NaN, girdi sırasından bağımsızlık, nedensellik, tek sensörde F3 ile birebir eşitlik, iki sensörde daha küçük P, log, RMSE/NEES/ara değer ölçütleri) — toplam 48 passed
- F4 sonucu (30 tohum): σa=0.5 → A 0.640, B 1.684, A+B 0.727 m (ANEES 13.6); σa=2.0 → A 0.612, B 1.483, A+B 0.565 m (ANEES 2.6). Bulgu: düşük σa'da füzyon aşırı güven nedeniyle dönüşte A'dan kötü; düzde daha iyi.

- F5: 14 yeni test (gecikme yokken 3 yöntem = ideal, OOSM sonsuz/yeterli tamponda ideal son durumla birebir eşit, kısa tamponda red, yeniden başlatma, geçmiş sıralı ve sınırlı, reject/naive sayaçları, varışa göre nedensellik) — toplam 62 passed; hata enjeksiyonuyla doğrulandı
- F5 sonucu (30 tohum, σa=2.0, konum RMSE): ideal 0.565, yalnız B 1.531, naive 1.344 (ANEES 17), reject 1.531 (A'nın tamamına yakını reddedildi), OOSM 0.5 s 0.961 (%20 red), OOSM 1.5 s 0.866. OOSM süresi ~2.4×.

- F6: 13 yeni test (arızasız değişmezlik, bias pencere/sensör sınırı, drift doğrusallığı, gürültü std ve R değişmezliği, kesinti, pakette etiket yok, orijinal değişmez, geçersiz arıza, pencere maskesi, tespit ölçütleri, kapısız = hepsi kabul, büyük bias yakalanır, sonsuz eşik = kapısız) — toplam 75 passed. F5 sonuçları refactor sonrası birebir aynı.
- F6 sonucu (30 tohum, konum RMSE): normal 0.866/0.876/0.910; A bias 2.380/2.449/2.531; B bias 1.553/1.152/0.999; A drift 2.481/2.664/2.888; B gürültü 1.187/0.952/0.965; A kesinti 1.157/1.157/1.212; birleşik 2.155/1.931/1.972 (sabit R / kapı %99 / kapı %95). Bulgu: kapı B arızasında iyi, A arızasında kötü — filtre A'ya kilitlenip sağlam B'yi reddediyor (A bias, %95: 700 sağlam B paketi reddedildi). Drift'i hiç yakalamıyor.

- F7a: 11 yeni test (r_scale=1 → OOSM ile aynı, refresh değişmezliği, state_at geçmiş, arızasızda şüphe yok, arızasızda OOSM ile birebir, A bias A'ya atanır B'ye değil, arıza sonrası toparlanma, nedensellik, ayrı tohumlarda B bias'ta sabit R'den iyi, ablasyon anahtarı etkili, şüpheli R büyütülür) — toplam 86 passed. Testler ara sürümdeki yanlış suçlama hatasını yakaladı.
- F7a sonucu (test 0–29): sabit R'ye göre ort. −11.2 % (NIS kapı −4.3 %). A bias 2.380→1.629; B bias 1.553→1.340 (NIS kapı 0.999 daha iyi); A drift 2.481→2.559; B gürültü 1.187→0.921; birleşik 2.155→1.858; normal ve kesinti değişmedi (yanlış alarm 0). Ablasyon: öz yok +21.8 % (en kritik bileşen), çapraz yok −6.4, kilit yok −7.8, gürültü kuralı yok −8.9.
- Bilinen sınırlar: iki sensörle drift atanamıyor; üst üste binen arızalarda sağlam sensör uzun süre şüpheli kalabiliyor (birleşik senaryoda yanlış alarm %24); B bias'ta bazı koşularda belirsiz kalıyor.

- F7b: 10 yeni test (hız sensörü hızı ölçer, vel_truth zorunlu, ölçek arızası, hakem kapalı = F7a, C ana filtreye girmez, arızasızda alarm seyrek ve etkisiz, A drift A'ya atanır, ayrı tohumlarda drift'te F7a'dan ≥%15 iyi, bozuk hakem ortalamada ≤%10 zarar, nedensellik) — toplam 96 passed
- F7b sonucu (test 0–29, 9 senaryo, sabit R'ye göre ort.): NIS kapı −1.0 %, F7a −8.3 %, **F7b −15.8 %**. A drift 2.481 → 1.857; B bias 1.340 → 1.087; A bias 1.629 → 1.507; C ölçek (hakem bozuk) 0.866 → 0.896; normal 0.868 (yanlış alarm %0.8).
- Sağlamlık (200–219): F7b hiçbir senaryoda ortalamada sabit R'den kötü değil; birleşik 3/20, C ölçek 1/20 koşuda > %5 kötü (en kötü 1.67×).

- F7c: 11 yeni test (clock arızası yalnız zamanı değiştirir, pozitif ofset imkânsız paket üretir, arızasızda zaman izleme sessiz, iki saat arızası da tespit, onarım ayrı tohumlarda sabit R ve dışlamadan iyi, nedensellik, K katsayısı, PL bilinen durum, ölçüt bilinen değerler, A bias'ta SS HMI < %1 ve ≤ kov. PL, gecikmeyi yok sayan SS daha çok yanlış alarm) — toplam 107 passed
- F7c sonucu (test 0–29, 10 senaryo): konum F7c −13.8 % (F7b −12.0 %); A saat kayması 1.084 → 0.931. Bütünlük (HMI, AL 10 m): kov. PL sabit R 10.9 % (A bias 36.8 %, A drift 35.7 %), kov. PL F7c 2.8 %, SS gecikme-farkında **0 %** (normal alarm 0 %), SS gecikmeyi yok sayan 0 % ama **%100 alarm**. Bedel: medyan PL 7.6 m → kullanılabilirlik AL 10 m'de %68, AL 5 m'de %0.

- F7d: 6 yeni test (hız güncellemesi yalnız hızı düzeltir, hız paketi filtreyi başlatamaz, fuse_velocity varsayılan kapalı ve açıkken hata < yarı, alt çözümler kendi sensörünü dışlar, A bias'ta F7d SS HMI < %1, ölçek arızalı C FDE ile dışlanır ve hata ≥ %20 düşer) — toplam 113 passed
- F7d sonucu (test 0–29, 10 senaryo): konum sabit R'ye göre **−70.8 %** (F7c −13.8 %); normal 0.868 → 0.211 m; C ölçek 0.896 → 0.820 m (FDE'siz F7d 1.45 m, ayar). Bütünlük: HMI 0 (her senaryo), normal alarm %0.1, medyan PL 7.6 → 5.7 m; kullanılabilirlik AL 5 / 7.5 / 10 m: 0/30/68 % → 26/57/62 %. Bedel: arızalarda alarm oranı %23 → %37 (daha hassas tespit), C sağlığına bağımlılık (FDE ile yönetiliyor); A drift + C ölçek birlikte hâlâ zor.
- F7e: 3 yeni test (tıkanıklık yalnız varışı geciktirir, F7d'de tıkanıklık onarılmaz (hata < 0.8× eski, ≤1 yanlış saat kararı) ama saat ofseti yine yakalanır, C'siz modda test kapalı) — toplam 116 passed
- F7e sonucu (test 0–29, 12 senaryo): F7d A tıkanıklık 0.350 → **0.234 m**; A saat kayması 0.247 → 0.265 (bedel); diğerleri aynı; HMI 0; F7d ort. −71.7 % (sabit R'ye göre). F7c tıkanıklıkta hâlâ kötüleşiyor (A: 0.988 → 1.062) — bilinen sınır.
- F7f: 6 yeni test (dur-kalk kinematiği: duruşta hız 0 ve konum sabit, hız = konum türevi, 0–6 s yol 10 m; ivmeli dönüş reddedilir; suçlama payı anahtarı; dur-kalkta A bias / B bias / birleşik'te sabit R'den kötü değil; son çare açık < kapalı; son çare yalnız diğer sensör sessizken) — toplam 122 passed
- F7f ayar tohumu (100–105) sonucu: dur-kalk F7b B bias 1.53 → 1.27, birleşik 2.50 → 2.12 (sabit R 2.25); standart birleşik 1.66 → 1.59; F7d değişmedi; HMI her yerde 0.
- F7f TEST TOHUMU (0–29, 12 senaryo): standart — F7c −11.2 %, F7d −71.7 %, HMI 0; dur-kalk — F7c yalnız −1.1 % (birleşik 2.53 vs sabit R 2.32: C'siz mod manevrada kırılgan, test tohumlarında da), F7d **−73.8 %**, HMI 0.
- F7g: 8 yeni test (χ² kuyrukları kapalı form = tablo / Monte Carlo, kayma ile artış, hıza göre λ ölçeklemesi, LLR işareti ve referans hatası, tespit sınırının hızdan bağımsızlığı, eski kovaryansın v = 0'da bile alarm üretmesi) — toplam 130 passed
- F7g taban çizgisi (test 0–29): sabit R + C (katmansız) −55.0 % (standart) / −61.5 % (dur-kalk) ama HMI **%33.5 / %33.1** (birleşik %82, A bias %73). F7d katmansıza göre ort. −25.6 % / −15.8 %, HMI 0. Bedel: normal, kesinti, tıkanıklıkta +4…+38 %.
- F7g kuram: K1 — gecikmeyi yok sayan SS'yi bozan asıl etken eski KOVARYANS (v = 0'da bile %95–100 alarm); yalnız konum etkisi κ-düzeltmeli kuramla örtüşüyor (4 m/s: 16.8/15.7, 75.5/79.8, 50.1/52.9 %). K2 — saat/ağ kararı ortalama ölçütüyle koşu başına %86 (a=3) / %92 (a=6) isabetli; saat tespiti olasılıksal kuramla uyumlu; ağ tıkanıklığında yanlış karar ölçülen %10–25 > kuram %1–11 (açık soru). K3 — tespit ve zarar yalnız v·δ'ya bağlı (0.4 m: %60 / 0.052–0.053 m; 0.8 m: %90 / 0.194–0.196 m); sınır (0.41 m) altında gizli zarar ≤ 0.054 m.
- F7h titizlik: R1 tespit sınırları A bias ~2 m, drift ~0.4 m/s, C ölçek ~%10; HMI her büyüklükte 0 (katmansız %5–77); zaaf: drift 0.2 m/s'de F7d 0.92 vs katmansız 0.70 m (C-FDE yanlış dışlama, FDE kapalıyken eşit). R2 görülmemiş 50 senaryo: F7d RMSE 0.40 vs katmansız 0.53 m (−24 %), HMI 0/50 vs %24; kullanılabilirlik AL10 %81 vs %100. R3: 9 eşikten 8'i ±%50'de ≤ ±%5; kritik eşik t_self (×0.5 → +%30); HMI hep 0. R4: F7d 46 ms / 1 s simülasyon (22× gerçek zaman).
- F7i: 8 yeni test (canlı akış F7d çıktıları/PL/alarm toplu kodla bit bit aynı — normal, A bias, A saat ofseti; F7c ve katmansız profil de aynı; çıktı alanları ve arızanın görünürlüğü; giriş denetimleri; CSV gidiş-dönüş) — toplam 138 passed. Karakterizasyon: 140 koşu bit bit aynı.

- F7j (ayar tohumları, F7d eski→yeni): standart RMSE 0.320→0.310, alarm %29.9→%5.6, kullanılabilirlik AL10 %69.5→%91.9; dur-kalk 0.363→0.350, %31.0→%7.0, %68.2→%90.5; HMI 0. Küçük bedeller: birleşik 0.485→0.491.
- F7j test tohumları 0–29 (standart): F7d −71.9 % (önce −71.7 %), HMI 0, alarm %7.7 (normal %0.1), kullanılabilirlik AL10 %89.5. Titizlik: görülmemiş 50 senaryoda RMSE 0.404, HMI 0/50, alarm %6.7 (önce %18.2), AL10 %91.7 (önce %80.7). Bedel: 2 m bias tespiti %50→%30; tohum 506 0.33 vs katmansız 0.14 m. R4: 40.9 ms / 1 s.
- F7j testleri: 3 yeni (bias sürerken A şüpheli kalır ve sonra toparlanır; iç içe alt çözümler sahte alarmı kaldırır; hız füzyonu kapalıyken bit bit aynı) — toplam 141 passed. Temiz klon (git clone → venv → pip install -e . → başka klasörden import → 141 passed → örnek) geçti.

## Git geçmişi
- `b4e91e4` Set up project environment and first NumPy test
- `2f6c255` Add constant-velocity motion model, tests and trajectory plot
- `c204314` Add constant-turn and piecewise trajectory generation
- `fb56866` Add sensor simulator with noise, delay and packet loss
- `5947b7b` Add constant-velocity Kalman filter with consistency tests
- `ce6bd02` Add two-sensor fusion, metrics and ideal-timing experiment
- `1072a39` Add delay handling: naive, reject and OOSM rewind-replay

- `2f0529a` Add fault injection, NIS-gating baselines and reliability-based adaptive fusion (F6, F7a)

- `c89df52` Add velocity-sensor arbiter (F7b)

- `05da18d` Add delay-aware integrity monitoring and timestamp-fault repair (F7c) — kullanıcı makinesinde 107 passed, sonuçlar birebir aynı
- … F7d–F7h commit'leri (c483334 dahil)
- `dd97155` F7g-h: taban çizgisi, ż·δ kuramı ve doğrulaması, titizlik deneyleri
- `236f106` F7i: modüler mimari, ReliableFusion API, CSV girişi, kullanım örneği
- `f1e07e4` Add reference gate and nested subsolutions (F7j); package as rsf with pyproject, CI, MIT license and README — 141 passed
- `7975dc5` Set GitHub username in README links — GitHub'a ilk push; CI 12/12 yeşil (macOS iki iş GitHub kapasitesi yüzünden iptal → yeniden çalıştırılınca geçti)
- Etiket `v1.0.0` — GitHub release "v1.0.0 — first public release"; topics: kalman-filter, sensor-fusion, fault-detection, integrity-monitoring, out-of-sequence-measurements, python
- CI uyarısı (Node.js 20 deprecated) → actions/checkout@v7, actions/setup-python@v7

## Bir sonraki somut görev (kaldığımız yer) — yarın için adaylar (mevcut sistemi bozmadan)
Öneri sırası:
1. ~~Hız destekli alt çözümler~~ ✅ F7d (2 Ara) — commit bekliyor.
2. ✅ (F7e, 2 Ara — commit bekliyor) **Ağ tıkanıklığı senaryosu (dürüst sınama):** sensör gecikmesi gerçekten artar ama saat doğru → zaman onarımı bunu saat hatası sanıp bozar mı? Çözüm adayı: hakem (C) ile çapraz kontrol (saat hatası konumda hıza orantılı tutarsızlık yaratır, gerçek gecikme yaratmaz).
3. ✅ (F7f, 2 Ara) **Dur-kalk / değişken hızlı yörünge:** saat hatasının hıza orantılı olduğu fiziği ve manevra çeşitliliğini sınar.
4. Sonra F9: tek komutla tüm deneyler, mimari diyagram, İngilizce README, teknik rapor, doğrulanmış kaynakça, GitHub.
5. Opsiyonel: F8 öğrenen hakem; gerçek açık veri setiyle doğrulama (daha büyük iş).
6. ✅ (F7g, 3 Ara) Taban çizgisi + ż·δ kuramı ve doğrulaması.
7. ✅ (F7h, 3 Ara) Titizlik deneyleri.
8. Açık problem (opsiyonel): küçük konum drift'i ile hız ölçek hatası belirsizliği (C-FDE yanlış dışlama).
9. ✅ (F7i, 3 Ara) Kompakt mimari + ReliableFusion API + CSV girişi + örnek. Örnekte görülen iyileştirme adayları: arıza sürerken erken toparlanma (A bias, seed 0, 13 s), arıza sonrası geç yanlış şüphe (23 s).
Kural: her ekleme ayrı modül/parametre ile, varsayılan davranışı değiştirmeden; mevcut 138 test geçmeye devam etmeli; sonuçlar aynı test tohumlarıyla (0–29) raporlanır.
3. **F9:** tek komutla tüm deneyleri çalıştıran betik + sonuç tablolarını dosyaya yazma; sistem mimarisi blok diyagramı (güncel: izler + hakem + ana füzyon); İngilizce README; teknik rapor (Türkçe, Docs); akademik kaynakça (gerçek kaynaklar doğrulanarak: Kalman, NIS/NEES, adaptif R, OOSM — Bar-Shalom); GitHub'a yükleme (gh / web)
4. F8 (öğrenen hakem) — F9'dan sonra zaman kalırsa; kullanıcıyla karar
5. Not: Her yeni terminalde başta `(.venv)` olduğunu kontrol et.
