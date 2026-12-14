# Genel Plan

## Deney C — ne denedik, basitçe (kayıt: 23.11.2026)

**Soru:** Renklendirme modelini eğitirken loss'a "SAM'in gördüğü nesneler bozulmasın"
cezasını eklersek, çıktı gerçekten daha tutarlı olur mu, yoksa hiçbir şey değişmez mi?

**Yapılan:** Aynı U-Net iki kez eğitildi; her şey birebir aynı (veri, sıra, başlangıç
ağırlıkları, epoch), tek fark loss:
- **Baseline:** sadece renk hatası (MSE). Model yalnızca "doğru rengi tuttur" diye eğitildi.
- **+SC (semantic consistency):** aynı MSE, artı consistency cezası. Model çıktısı SAM'e
  verildi, SAM'in bulduğu maske giriş maskesiyle karşılaştırıldı, fark cezalandırıldı.

(Ayrıntı: 5000 COCO train görüntüsü, 256², ~7.8M parametreli U-Net (Y → CbCr), 5 epoch,
λ=0.05, Colab T4, 08–10.09.2026, `notebooks/08_colorization_ablation.ipynb`. +SC iki hedef
tanımıyla eğitildi: pseudo-GT hedefli `unet_consistency.pth` ve kapalı döngü
`unet_consistency_cl.pth`; ikisi ortalamada eşit.)

**Ölçülen:** Eğitim bitince ikisine de aynı val görüntüleri verildi, çıktılar SAM'den
geçirildi, SAM'in bulduğu bölgeler gerçek renkli görüntüden çıkarılan bölgelerle ne kadar
örtüşüyor diye bakıldı (mIoU). Ayrıca PSNR ve LPIPS.

**Sonuç:**

| Model | mIoU | PSNR | LPIPS |
|---|---|---|---|
| Gri giriş (referans) | 0.647 | 27.52 | 0.222 |
| GT-256 (tavan) | 0.720 | – | – |
| U-Net baseline (yalnız MSE) | 0.622 | 23.11 | 0.194 |
| U-Net + SC (pseudo-GT) | 0.663 | 22.91 | 0.216 |
| U-Net + SC (kapalı döngü) | 0.661 | ≈ | ≈ |

- Baseline'ın çıktısında SAM bölgeleri daha kötü buluyor (0.622), hatta gri görüntüden
  bile kötü (0.647). Yani sadece-MSE model renk katarken nesne sınırlarını bulandırıyor.
- +SC'de SAM bölgeleri daha iyi buluyor (0.663). PSNR neredeyse aynı (−0.2 dB).
  LPIPS +0.023 (hafif chroma benekleri, λ taraması planlı).

**Anlamı:** Ceza işe yarıyor; model sınırları bozmayan renkler üretmeyi öğreniyor ve bunun
için renk doğruluğundan ödün vermiyor. Kazanç tavan boşluğunun %42'si.

**Zayıf noktası:** "daha iyi" kararını veren hakem yine SAM. Model SAM'i memnun etmenin bir
hilesini bulmuş olabilir (meeting5 bulgusu: sınırda chroma kontrastı artınca SAM skoru
yükseliyor — bant kaydırma). Bu yüzden aynı çıktıları SAM olmayan bir segmentöre de gösterip
"o da daha iyi buluyor mu" diye bakmak gerekiyor → **bağımsız segmentör testi**.

## Bağımsız segmentör testi — üç ölçümün tablosu (23.11.2026)

Aynı 100 val görüntüsü, aynı 786 bölge ve prompt noktası; aynı beş çıktı. Yalnızca puanlayıcı
değişiyor. Değerler bölge IoU ortalaması; bağımsız sütunlar SAM'siz zincir (hedef maske de o
segmentörün GT-RGB çıktısından).

| model | SAM (Deney C metriği) | Mask2Former (nesne düzeyi) | FastSAM (parça düzeyi) |
|---|---|---|---|
| GT-RGB (tavan) | 0.811 | 1.000 | 1.000 |
| Gri giriş | 0.768 | 0.850 | 0.821 |
| Baseline (yalnız MSE) | 0.634 | 0.776 | 0.658 |
| + SC (pseudo-GT) | 0.675 | 0.782 | 0.639 |
| + SC (kapalı döngü) | 0.672 | 0.785 | 0.646 |
| **Δ(+SC − baseline), pseudo-GT** | **+0.038** [+0.023, +0.054] | +0.006 [−0.008, +0.019] | −0.019 [−0.040, +0.004] |
| **Δ(+SC − baseline), kapalı döngü** | **+0.037** [+0.025, +0.049] | +0.009 [−0.005, +0.022] | −0.010 [−0.033, +0.013] |
| Bölge başına ΔSAM ile korelasyon (Spearman) | – | ≈ 0 | ≈ 0 |

Okuma:
- **Sağlam:** baseline gri girişin altında, üç puanlayıcıda da. Yalnız-MSE renklendirme bölge
  yapısını bozuyor; bu SAM'e özgü değil.
- **Olumsuz:** +SC kazancı yalnızca SAM'de var. Bağımsız segmentörler kazanç görmüyor; bölge
  bazında ΔSAM ile ilişki sıfır. Model, eğitimde gradyan aldığı critic'e (orijinal SAM) uyum sağlamış.
- Mask2Former'da pseudo-GT bölgelerinin %88'i segmentlerle <0.5 örtüşüyor (bütün nesne vs parça);
  FastSAM'de medyan 0.40. Parça düzeyinde en uygun okuma FastSAM, o da kazanç göstermiyor.
- Ölçümde her zaman orijinal SAM (LoRA kapalı); LoRA'lı SAM yalnızca eğitimde gri dalda.

Olası hata kaynakları (hibrit critic'ten önce bakılacak):
1. **Yüksek frekanslı chroma deseni** (en güçlü şüphe): 256→1024 büyütme üzerinden gelen gradyan,
   SAM'in ViT'ini etkileyen benek dokusu öğretmiş olabilir; LPIPS +0.023 ve vaka incelemesindeki
   0.02→0.94 sıçramaları buna uyuyor. Test: +SC chroma'sına hafif Gaussian bulanıklık → SAM-IoU
   yeniden; kazanç kayboluyorsa desen. ~15 dk, eğitim yok.
2. Hedef ile metriğin özdeşliği (pseudo-GT varyantı totolojiye yakın).
3. Eğitim rejimi küçük (5 epoch, 5000 görüntü, λ=0.05): critic'i kandırmak en ucuz yol.
4. Kapalı döngü gri-dal checkpoint'i (ep2 / ep7) raporda doğrulanacak.

**Hata 1 testi sonucu (23.11.2026, `chroma_bulanik_sam_testi.py`, 100 görüntü / 786 bölge, 28 dk):**
Cb/Cr Gaussian bulanıklığı (Y aynen), orijinal SAM bölge IoU'su.

| model | σ=0 | σ=2 | σ=6 |
|---|---|---|---|
| Gri giriş | 0.768 | 0.768 | 0.768 |
| GT-RGB | 0.811 | 0.804 | 0.780 |
| Baseline | 0.634 | 0.638 | 0.640 |
| +SC pseudo-GT | 0.675 | 0.670 | 0.664 |
| +SC kapalı döngü | 0.672 | 0.667 | 0.666 |
| **Δ pseudo-GT** | +0.038 [+0.023, +0.054] | +0.031 [+0.019, +0.043] | +0.023 [+0.014, +0.032] |
| **Δ kapalı döngü** | +0.037 [+0.025, +0.050] | +0.028 [+0.018, +0.039] | +0.025 [+0.015, +0.034] |

Okuma: **desen hipotezi büyük ölçüde reddedildi.** σ=6'da (ince doku tamamen silinmiş; GT'nin
kendisi bile 0.03 kaybediyor) kazancın ~%60'ı duruyor ve GA sıfırı dışlıyor. Yüksek frekanslı
bileşen var ama küçük (~0.012; +SC bulanıklıkla düşerken baseline hafif yükseliyor). Kazancın
gövdesi **düşük frekanslı, yapısal bir renk düzenlemesi**: SAM'in gördüğü ama FastSAM/Mask2Former'ın
görmediği bir şey. En güçlü aday artık **sınırda chroma kontrastı** (meeting5 bant-kaydırma bulgusu:
sınır dışına sabit chroma ofseti SAM IoU'sunu yükseltiyordu, bIoU 0.69→0.74). Sıradaki test:
Deney C çıktılarında pseudo-GT sınırı boyunca iç/dış chroma farkı, baseline vs +SC (eğitim yok,
~15 dk). Kontrast artmışsa: loss, modele "sınırları renkle keskinleştir" öğretmiş; bu semantik
tutarlılık değil, SAM'e özgü bir sınır vurgusu. Artmamışsa açıklama başka yerde aranır.

**Sınır chroma kontrastı testi (23.11.2026, `sinir_kontrast_testi.py`, koşuyor):** aynı 786
bölge; her bölgede sınırın ±6 px iç/dış şeritlerinin ortalama Cb/Cr farkı (kontrast), bölge içi
chroma std'si (iç tutarlılık) ve şerit üzerindeki chroma gradyanı (yerel keskinlik); gri, GT,
baseline, +SC×2 için. SAM-IoU (σ=0) aynı bölgelerden alınıp Δkontrast–ΔSAM Spearman'ı hesaplanır;
kontrastın GT'ye oranı da raporlanır. Okuma: +SC kontrastı baseline'dan yüksek ve ΔSAM ile
ilişkiliyse mekanizma "sınırda renk vurgusu"; GT'yi aşıyorsa yapay, GT'ye yaklaşıyorsa gerçek
renk ayrımı öğreniliyor.

**Sonuç (23.11.2026, 786 bölge, W=6):** hipotez **ters yönde reddedildi**.

| model | sınır kontrastı | iç std | şerit gradyanı | SAM-IoU |
|---|---|---|---|---|
| GT-RGB | 10.40 | 4.80 | 3.37 | 0.811 |
| Baseline | 2.23 | 1.63 | 0.61 | 0.634 |
| +SC pseudo-GT | 0.71 | 1.69 | 1.40 | 0.675 |
| +SC kapalı döngü | 0.87 | 1.28 | 1.02 | 0.672 |

+SC sınırda rengi vurgulamıyor, tam tersine sınır kontrastını baseline'ın üçte birine indiriyor
(GT'nin %10'u; Δ −1.5 [−1.7, −1.4]). Şerit gradyanı artıyor (+0.8): sınır çevresinde ince, yönsüz
chroma dalgalanması (benek) var ama net iç–dış farkı yok. Δkontrast–ΔSAM korelasyonu ≈0.
Okuma: +SC "emin olmadığı yerde nötr kalıyor" (Deney C nitel notu) — sınır çevresinde renksizleşiyor.
Gri girişin SAM-IoU'su (0.768) baseline'dan (0.634) çok yüksek olduğu için, **renksizleşmek SAM'de
tek başına puan kazandırır.** Yeni hipotez: +SC'nin SAM kazancı, baseline'ın SAM'i bozan "sıcak
yıkama"sını (global/sınır-yakını chroma) azaltmasından, yani griye yaklaşmasından geliyor; FastSAM /
Mask2Former bu yaklaşmayı ödüllendirmiyor (ya da farklı ölçekte). Doğrudan test: baseline çıktısının
chroma'sını α∈{0.75, 0.5, 0.25} ile ölçekleyip (yeni bilgi yok, sadece desatürasyon) SAM-IoU ve
FastSAM ölçmek. Baseline×α +SC'nin kazancını veriyorsa, SC loss'un öğrettiği şey "daha az renk".
Global chroma ölçümü (100 görüntü): doygunluk GT 16.0 · baseline 9.8 · +SC 8.3 / 8.3; Cr (sıcaklık)
ofseti GT +3.1 · baseline +5.5 · +SC +4.7 / +3.4; GT'ye chroma uzaklığı üçünde ≈16 (değişmiyor).
→ +SC %15 daha az doygun, daha az sıcak yıkama; GT'ye yaklaşmıyor.

**Desatürasyon testi (`desaturasyon_testi.py`, hazır, koşu bekliyor):** baseline×α
(α∈{1, 0.85, 0.7, 0.5, 0.25, 0}; sadece Cb/Cr ölçekleme, bilgi eklenmez) ve +SC×β (β = görüntü
başına sat(baseline)/sat(+SC), +SC baseline doygunluğuna çıkarılır) için SAM-IoU (istenirse FastSAM).
Okuma: baseline×0.85 ≈ +SC'nin kazancını veriyorsa ve +SC×β kazancı kaybediyorsa, SC loss'un
öğrettiği şey desatürasyon; SAM gri girişi sevdiği için puan artıyor, bağımsız segmentörler artmıyor.
2 görüntülük kuru test çalıştı.

**Sonuç (23.11.2026, 100 görüntü / 786 bölge, 20 dk):** desatürasyon hipotezi **reddedildi**.

| varyant | SAM-IoU | Δ vs baseline |
|---|---|---|
| baseline×1 | 0.634 | 0 |
| baseline×0.85 (+SC doygunluğu) | 0.639 | +0.004 |
| baseline×0.5 | 0.650 | +0.016 |
| baseline×0 (tam gri, 256→1024) | 0.665 | +0.030 |
| +SC pseudo-GT ×1 | 0.675 | +0.038 |
| +SC pseudo-GT ×β (baseline doygunluğuna) | 0.674 | +0.038 |
| +SC kapalı döngü ×1 / ×β | 0.672 / 0.674 | +0.037 / +0.039 |

+SC'nin doygunluğuna inen baseline yalnızca +0.004 kazanıyor; rengi tamamen silmek bile (+0.030)
+SC'ye yetişmiyor; +SC rengi baseline seviyesine çıkarılınca kazanç aynen kalıyor. **Kazanç
doygunluktan bağımsız, yapısal bir chroma düzenlemesi.** Elenen hipotezler: yüksek frekanslı
desen, sınır kontrastı, desatürasyon, LoRA. Kalanlar: bölge içi homojenlik; SAM'in kendi
pseudo-GT bölümlemesine özgü tercih (hedefi COCO insan anotasyonuna çevirip SAM ile ölçmek).

**Yan bulgu, çözünürlük karışıklığı (önemli):** baseline×0 tam gri olduğu halde 0.665 aldı, oysa
"gri giriş" referansı 0.768. Fark çözünürlük: U-Net çıktılarının Y'si 256→1024 büyütülmüş,
gri referans ise 1024 tam çözünürlük. Deney C'de doğru referans (Gri-256 = 0.647) kullanılmıştı;
ama **bağımsız segmentör tablolarındaki "gri giriş" satırı 1024 tam çözünürlüklü** → oradaki
"baseline gri altında" farkının bir kısmı çözünürlükten. SAM'de baseline (0.634) gri-256'nın
(0.665) hâlâ altında ama fark 0.13 değil 0.03. Mask2Former / FastSAM için gri-256 referansı
yeniden ölçülmeli (eğitimsiz, ~5 dk/segmentör); "yalnız-MSE bölge yapısını bozar" iddiası bu
ölçümle ya kalır ya küçülür.

**Gri-256 referansı sonucu (23.11.2026, `gri256_referans.py`, 100 görüntü):**

| metrik | gri-1024 (eski) | **gri-256** | baseline | +SC pGT | +SC kd | baseline − gri-256 |
|---|---|---|---|---|---|---|
| SAM-IoU | 0.768 | **0.664** | 0.634 | 0.675 | 0.672 | −0.030 |
| M2F (SAM'siz zincir) | 0.850 | **0.797** | 0.776 | 0.782 | 0.785 | −0.021 |
| FastSAM nokta (pseudo-GT) | 0.396 | **0.354** | 0.328 | 0.325 | 0.335 | −0.026 |
| FastSAM nokta (SAM'siz zincir) | 0.821 | **0.660** | 0.658 | 0.639 | 0.646 | −0.003 |
| FastSAM en-iyi-örtüşen | 0.597 | **0.534** | 0.505 | 0.491 | 0.504 | −0.028 |

Okuma: "yalnız-MSE baseline gri referansın altında" bulgusu doğru referansla **küçülerek kalıyor**
(−0.02…−0.03; beş sütundan dördünde), FastSAM'in SAM'siz zincirinde ≈0. Eski 0.08–0.16'lık
farklar büyük ölçüde çözünürlük yapaylığıydı; bağımsız segmentör tablolarındaki gri satırı bu
değerlerle değiştirilecek. İkinci gözlem: SAM'de +SC (0.675) gri-256'nın (0.664) **üstüne** çıkıyor;
bağımsız segmentörlerde +SC gri-256'ya ulaşamıyor (M2F 0.782<0.797, FastSAM 0.646<0.660).
Yani SAM'in "+SC renk ekleyip yapıyı korudu, hatta iyileştirdi" dediği yerde bağımsız segmentörler
"+SC hâlâ gri'den kötü" diyor. Tutarlılık kontrolü: desatürasyon testinde baseline×0 = 0.665 ≈
gri-256 0.664 ✓.

**Zhang ECCV16 çıktılarında problem kanıtı (23.11.2026, `zhang_segmentor_testi.py`, 100 görüntü / 786 bölge):**
Zhang'ın Y'si tam çözünürlük → adil referans gri-1024.

| metrik | GT | gri-1024 | Zhang | Zhang − gri-1024 [%95 GA] |
|---|---|---|---|---|
| SAM-IoU | 0.811 | 0.768 | 0.731 | −0.038 [−0.051, −0.026] |
| Mask2Former SAM'siz zincir | 1.000 | 0.850 | 0.818 | −0.032 [−0.052, −0.013] |
| FastSAM SAM'siz zincir | 1.000 | 0.821 | 0.757 | −0.063 [−0.089, −0.037] |
| FastSAM en-iyi-örtüşen | 0.637 | 0.597 | 0.551 | −0.046 [−0.064, −0.027] |

(pseudo-GT hedefli iki bilgisiz sütun: −0.003 / −0.011, anlamsız.) **Güçlü, yayınlanmış bir
renklendirici gri girişin altına düşüyor; üç segmentörde, bağımsız zincirlerde, anlamlı.**
Problem tanımı artık bizim zayıf U-Net'e değil gerçek bir modele dayanıyor ve SAM'e özgü değil.
Motivasyon bulgusu yeniden sağlam: "otomatik renklendirme nesne yapısını bozar, segmentörler bunu
görür". Makaledeki yeri: giriş + problem analizi bölümü (Zhang + U-Net baseline, üç segmentör).
Sonraki doğal adım: DDColor gibi güncel bir modelde aynı ölçüm (plug-in çalışması zaten planda).

Dosyalar: `experiments/06_independent_segmentors/` (script'ler, JSON'lar, `*_ozet.md`, README'de kriterler).

## Deney C v2 — tek Colab koşusu (notebook hazır 24.11.2026; plan `TODO.md`'de güncellendi: (e) hibrit sona indi, (g+f) ana aday, notebook yenilenecek)

`notebooks/09_colorization_v2.ipynb`: aynı veri (5000 train), aynı U-Net, aynı seed, 5 epoch; iki yeni varyant:
- **(d) region:** maske-güdümlü bölge loss'u. SAM maskesi yalnızca yapı; loss chroma üzerinde
  (bölge ortalaması GT'ye, bölge içi varyans GT'yi aşmasın, sınırda yumuşatılmış chroma farkı GT'ye). Critic yok.
- **(e) hybrid:** SAM consistency + Mask2Former-tiny critic (en çok örtüşen sorgu, BCE+Dice). İki farklı critic.
Kontroller: Deney C'nin `unet_baseline` / `unet_consistency` (aynı seed, yeniden eğitilmez).
**Ölçüm (lokal):** `bagimsiz_segmentor_olcum.py` + `_fastsam.py` + `_istatistik.py` yeni checkpoint'leri
otomatik alır. **Hakem: FastSAM** (eğitimde yok); M2F-Swin-B ikincil (tiny ile aynı aile).
**Kriter (koşudan önce):** FastSAM SAM'siz zincirde Δ(varyant − baseline) GA sıfırın üstünde → geçer.
(d) geçerse makale "maske-güdümlü tutarlılık düzenlileştirmesi"; (e) geçerse "çoklu dondurulmuş critic";
ikisi de geçmezse analiz makalesi. Süre: T4'te (d) ≈ baseline hızı (~1 saat), (e) ≈ 2 critic (~4–5 saat).
Colab'da ilk hücrede `!pip install segment-anything transformers`, `BASE_DIR` Drive yolu.

## Tam tasarım — Colab koşusu ve üç segmentörle 2×2 tablo (25.11.2026)

`notebooks/10_full_design_v1.ipynb`, T4, 5000 train, 5 epoch, batch 8, LR 2e-4, λ=0.05; giriş [Y, gri-SAM (LoRA ep7)
8×8 ızgara sınır haritası]; loss = MSE + λ·(BCE+Dice) SAM low-res 256 uzayında. İki model: `full_mse`
(kontrol) ve `full_sc`. Checkpoint'ler `checkpoints/full_design/`. Ölçüm: aynı 100 val / 786 bölge,
Deney C modelleriyle birlikte (`experiments/06_independent_segmentors/*_ozet.md`).

**Eğitim eğrileri:** MSE 0.0031→0.0027 (full_mse), 0.0033→0.0031 (full_sc); semantik loss 0.51→0.50, neredeyse
düşmedi. **Taban testi** (`loss_tabani_testi.py`, 40 val): aynı loss GT-RGB'de 0.456, gri girişte 0.441,
baseline'da 0.569, full_sc'de 0.519. Yani loss'un ~%80'i indirilemez taban (LoRA gri dal ile orijinal SAM
GT'de bile aynı maskeyi vermiyor); oynanabilir aralık 0.57→0.46, model yarısını almış. "Loss düşmedi" ≠
"öğrenmedi"; ama sinyal zayıf: bu taban, loss tasarımının bir sonraki düzeltme hedefi (iki uçta aynı SAM).

**Bölge ortalamaları (100 val, 786 bölge):**

| model | SAM-IoU | M2F SAM'siz | FastSAM SAM'siz | FastSAM en-iyi | PSNR | LPIPS | doygunluk (40 val) |
|---|---|---|---|---|---|---|---|
| Gri giriş | 0.768 | 0.850 | 0.821 | 0.597 | 24.67 | 0.212 | 0.000 |
| GT-RGB | 0.811 | 1.000 | 1.000 | 0.637 | – | – | 0.272 |
| Deney C baseline (yalnız MSE) | 0.634 | 0.776 | 0.658 | 0.505 | 23.39 | 0.178 | 0.228 |
| Deney C + SC (pseudo-GT) | 0.675 | 0.782 | 0.639 | 0.491 | 23.24 | 0.200 | 0.265 |
| Tam tasarım, yalnız MSE | 0.638 | 0.780 | 0.632 | 0.502 | 23.72 | 0.182 | 0.177 |
| Tam tasarım + SC | 0.663 | 0.786 | 0.641 | 0.507 | 23.88 | 0.206 | 0.179 |

**Eşleşmiş farklar (görüntü düzeyi, bootstrap %95 GA, Wilcoxon):**

| karşılaştırma | SAM-IoU | M2F SAM'siz | FastSAM SAM'siz | FastSAM en-iyi |
|---|---|---|---|---|
| loss etkisi: full_sc − full_mse | **+0.025 [+0.015, +0.034]** p=1e-6 | +0.006 [−0.006, +0.018] p=0.11 (64% görüntüde >0) | +0.008 [−0.015, +0.036] p=0.65 | +0.004 [−0.011, +0.019] |
| maske girişi etkisi: full_mse − Deney C baseline | +0.004 (ns) | +0.004 (ns) | **−0.024 [−0.049, −0.002]** p=0.03 | −0.003 (ns) |
| full_sc − Deney C baseline | +0.028 (anlamlı) | +0.009 [−0.005, +0.023] p=0.06 | −0.015 (ns) | +0.002 (ns) |
| full_sc − Deney C +SC | −0.010 (ns) | +0.004 (ns) | +0.003 (ns) | **+0.018 [+0.004, +0.032]** p=0.02 |

PSNR: full_sc − full_mse +0.17 dB (SC loss PSNR'ı düşürmedi); LPIPS +0.024 (kötüleşti). Doygunluk: tam
tasarım iki modelde de 0.18 (GT 0.27, Deney C baseline 0.23): **maske girişi** çıktıyı soluklaştırdı, loss değil
(full_sc ≈ full_mse).

**Sonuç — kriter karşılanmadı.** Loss etkisi SAM'de yine anlamlı (+0.025), SAM dışı segmentörlerde yön
pozitif ama GA sıfırı içeriyor (M2F p=0.11 en yakını). Deney C'nin tablosu tekrarlandı: kazanç SAM'e özgü.
Maske girişi tek başına yapı tutarlılığına katkı vermedi (FastSAM'de hafif negatif) ve doygunluğu düşürdü.
Olumlu yan: full_sc, Deney C'nin +SC'sinden FastSAM en-iyi-örtüşende anlamlı daha iyi (+0.018) ve PSNR'ı
daha yüksek; yani tam tasarım eski kapalı döngüden daha az "SAM'e özgü" bozulma yapıyor, ama dışarıya
anlamlı kazanç taşımıyor.

**Taban seçenekleri (25.11, `loss_tabani_secenekler.py`, 30 val) — loss'un yapısal kusuru:**

| hedef / ölçen | GT-RGB | gri giriş |
|---|---|---|
| v1: LoRA@gri / orijinal, yumuşak | 0.460 | 0.449 |
| iki uçta LoRA, yumuşak | 0.289 | 0.201 |
| iki uçta LoRA, sert | 0.227 | 0.134 |
| iki uçta orijinal, yumuşak | 0.543 | 0.481 |
| **hedef orijinal@GT-RGB (pseudo-GT), yumuşak** | ≈ entropi tabanı (~0.2–0.3) | 0.525 |
| hedef orijinal@GT-RGB, sert | ~0.13 | 0.381 |

Her "hedef gri görüntüden" seçeneğinde loss **gri girişte GT-RGB'den düşük**: loss'un en iyi çözümü
renklendirmemek. Aynı SAM'i iki uca koymak bunu düzeltmiyor (iki uçta LoRA: gri 0.20 < GT 0.29). README'deki
`CE(mask1, mask2)` tasarımı bu yüzden "SAM'e gri görün" kısayolunu ödüllendiriyor; +SC modellerinin
soluklaşması ve kazancın SAM'e özgü kalması bununla tutarlı. Düzeltme: eğitimde hedef = orijinal SAM @
GT-RGB (pseudo-GT; GT eğitimde var, inference'ta loss yok) → GT'de taban, gri'de 0.53: yön doğru.
Yumuşak hedefin entropi tabanı sabit; gradyan p − t özdeş maskede sıfır, zararsız.

**v2 koşusu (`notebooks/11_full_design_v2.ipynb`, hazır 25.11, kuru test geçti):** tek varyant `full_pgt`: giriş aynı
[Y, LoRA gri-SAM sınır haritası]; loss hedefi orijinal SAM @ GT-RGB (256→1024, çıktıyla aynı yol), 8×8 ızgara,
yumuşak, λ=0.05 (tek değişken: hedef). Kontrol: v1'in `full_mse` (aynı seed; yeniden eğitilmez).
Notebook'taki `loss_floor_check`: GT 0.46 < gri 0.57 (8 val). Ölçüm: aynı üç segmentör scriptleri (+
`tam_tasarim_istatistik.py` 2×2 farklar). Kriter aynı: FastSAM/M2F SAM'siz zincirde Δ(full_pgt − full_mse) GA > 0.
Deney C'nin "+ Consistency (pseudo-GT)" varyantından farkı: maske girişi, ızgara (rastgele 8 nokta değil),
low-res uzayda loss (büyütme yok), hedef de çıktı da aynı 256→1024 yolundan.

**Teşhis:** (1) loss tabanı yüksek: hedef (LoRA gri SAM) ile ölçen (orijinal SAM) farklı modeller; GT'de bile
0.46. Loss'un oynak kısmı küçük, gradyan sinyali zayıf. (2) U-Net 5 epoch'ta zaten GT'nin altında değil,
üstünde loss üretiyor (0.52 vs 0.46): kalan fark SAM'e göre küçük yapısal hatalar; FastSAM/M2F bunları görmüyor.
Sıradaki (TODO C6): v2 koşusu (hedef GT'den); geçmezse ağırlık Zhang fine-tune'a (E1).

## Tam tasarım v2 (hedef GT'den) — sonuç (26.11.2026)

`notebooks/11_full_design_v2.ipynb` → `checkpoints/full_design/unet_full_pgt.pth` (Colab, 5 epoch, λ=0.05). Eğitim: MSE
0.0033→0.0030; consistency 0.58→0.56 (GT tabanı 0.46, gri 0.57). Ölçüm aynı 100 val / 786 bölge
(`tam_tasarim_ozet.md`, `loss_tabani_ozet.md`).

| model | SAM-IoU | M2F SAM'siz | FastSAM SAM'siz | FastSAM en-iyi | PSNR | LPIPS | doygunluk |
|---|---|---|---|---|---|---|---|
| Tam tasarım, yalnız MSE (kontrol) | 0.638 | 0.780 | 0.629 | 0.501 | 23.72 | 0.182 | 0.177 |
| Tam tasarım + SC v1 (hedef gri) | 0.663 | 0.786 | 0.638 | 0.505 | 23.88 | 0.206 | 0.179 |
| **Tam tasarım + SC v2 (hedef GT)** | 0.655 | 0.792 | 0.655 | 0.490 | 23.56 | 0.200 | 0.232 |

**Loss etkisi v2 − kontrol (eşleşmiş, bootstrap %95 GA, Wilcoxon):**

| metrik | Δ | %95 GA | p | Δ>0 % |
|---|---|---|---|---|
| SAM-IoU | +0.017 | [+0.007, +0.027] | 4e-4 | 67 |
| M2F SAM'siz zincir | +0.012 | [−0.004, +0.029] | 0.11 | 66 |
| **FastSAM SAM'siz zincir** | **+0.025** | **[+0.003, +0.052]** | 0.07 | 57 |
| FastSAM nokta / en-iyi | −0.014 / −0.010 | GA sıfırı içerir | ns | 50 / 55 |
| PSNR / LPIPS | −0.16 dB / +0.019 | | | |

v2 − Deney C +SC: SAM −0.018 (anlamlı), FastSAM SAM'siz +0.021 [+0.005, +0.038] (anlamlı), PSNR +0.32 dB.

**Yorum — sınırda olumlu, henüz iddia değil.** İlk kez SAM dışı bir zincirde (FastSAM SAM'siz) GA sıfırın
üstünde; M2F aynı yönde (p=0.11, görüntülerin %66'sında >0). SAM kazancı küçüldü (+0.025→+0.017): kazanç daha
az SAM'e özgü. Doygunluk 0.18→0.23 (Deney C baseline düzeyi): gri-hedef kısayolu kapandı, soluklaşma
gitti. Zayıf yanlar: FastSAM nokta/en-iyi negatif (ns), Wilcoxon p=0.07, yalnız 100 görüntü, tek seed;
PSNR −0.16 dB. Kriter ("SAM dışı zincirde GA > 0") **teknik olarak karşılandı ama kanıt gücü düşük**;
3 seed + daha fazla val görüntüsü (300) olmadan makaleye yazılmaz.

## Tam tasarım v2 — 3 seed tekrarı (04.12.2026)

Aynı reçete (`notebooks/11_full_design_v2.ipynb`, λ=0.05, soft hedef, 5 epoch), seed 42 / 1 / 2; her seed'de hem kontrol
(`unet_full_mse_s*.pth`) hem v2 (`unet_full_pgt_s*.pth`) yeniden eğitildi. Ölçüm: ilk 100 val, K=8, üç segmentör;
her seed kendi kontrolüyle eşleştirildi. Script `experiments/06_independent_segmentors/tam_tasarim_seed_ozet.py`,
çıktı `tam_tasarim_seed_ozet.md`. Eğitim günlükleri üç seed'de tutarlı (SC loss 0.58–0.61 → 0.56–0.59).

| metrik (v2 − kontrol) | seed 42 | seed 1 | seed 2 | ort ± std | havuz Δ [%95 GA] (n=300) | Δ>0 % |
|---|---|---|---|---|---|---|
| SAM-IoU | +0.017 | +0.003 | +0.022 | +0.014 ± 0.009 | **+0.014 [+0.008, +0.020]** p=1e-6 | 64 |
| M2F SAM'siz zincir | +0.012 | +0.001 | +0.015 | +0.009 ± 0.007 | **+0.009 [+0.001, +0.019]** p=0.015 | 59 |
| M2F pseudo-GT | +0.000 | +0.001 | −0.002 | −0.000 ± 0.001 | −0.000 [−0.004, +0.003] | 49 |
| FastSAM SAM'siz zincir | +0.025 | −0.020 | +0.017 | +0.008 ± 0.024 | +0.008 [−0.007, +0.021] p=0.21 | 55 |
| FastSAM nokta pGT | −0.014 | −0.012 | −0.017 | −0.014 ± 0.003 | **−0.014 [−0.025, −0.004]** | 51 |
| FastSAM en-iyi | −0.010 | −0.018 | −0.004 | −0.011 ± 0.007 | **−0.011 [−0.020, −0.001]** | 47 |
| ΔPSNR (dB) | −0.16 | +0.02 | −0.05 | −0.07 ± 0.09 | | |
| ΔLPIPS | +0.019 | +0.015 | +0.014 | +0.016 ± 0.002 | | |
| doygunluk kontrol → v2 | 0.18→0.23 | 0.14→0.18 | 0.16→0.25 | 0.16→0.22 | | |

**Ne öğrendik.**
- SAM kazancı üç seed'de de pozitif ve havuzda net (+0.014); kısayol kapandı, doygunluk her seed'de arttı.
- SAM dışı kanıt **M2F SAM'siz zincire** kaydı: üç seed'de pozitif, havuz GA sıfırın üstünde (alt sınır +0.001, zayıf
  ama ilk kez seed'e dayanıklı). Tek seed sonucundaki FastSAM "GA > 0" bulgusu **seed'e dayanıklı değil**: seed 1'de
  −0.020. FastSAM SAM'siz zincirinde yalnız-MSE kontrollerin kendi aralığı bile 0.629–0.654 (±0.012); 100 görüntüyle
  bu metrik ±0.024 seed gürültüsü taşıyor, etkiyi (~+0.01) çözemiyor.
- FastSAM nokta/en-iyi havuzda küçük ama tutarlı negatif (−0.01): 8×8 ızgara noktalarının SAM-özgü prompt
  konumlarına uyum, FastSAM'in nokta promptuna taşınmıyor.
- Piksel kalite: PSNR fark ≈ 0, LPIPS +0.016 tutarlı küçük bozulma (v1'de +0.024'tü).

**Karar.** Kriter ("SAM dışı zincirde GA > 0") havuzlanmış 3 seed'de M2F için karşılanıyor, FastSAM için değil.
Makale için ifade: "SAM-IoU ve Mask2Former zincirinde küçük ama tutarlı kazanç; FastSAM'de nötr." C7 (300 görüntü)
FastSAM gürültüsünü ~√3 düşürür; o zaman da sıfırı içerirse FastSAM sonucu "nötr" olarak yazılır.

## Tam tasarım v2 — 3 seed × 300 val görüntüsü (C7, 05.12.2026)

Aynı modeller (seed 42 / 1 / 2, kontrol + v2), ölçüm 100 → 300 val görüntüsüne çıkarıldı (K=8, bölge 2348; ilk 100
görüntünün kaydı değişmedi, 100–299 eklendi). Hazırlık: val sınır haritası önbelleği (`dataset/val/sam_gray_edges/`)
yalnız ilk 100 için vardı; notebook hücreleriyle lokalde 300'e tamamlandı (var olan haritayla piksel farkı 0).
Ölçüm scriptleri artık kayıtlı görüntüde yalnız eksik modelleri hesaplıyor (nomask modelleri gelince tam geçiş gerekmez).
ultralytics 8.1.0 FastSAM son-işlem kusuru (tüm-görüntü kutusuna 2+ eş kutu → skaler atama hatası, val #119)
scriptte yamalandı: yalnız ilk kutu alınır; tek-kutu yolu değişmedi. Özet `tam_tasarim_seed_ozet.md`
(100'lük eski özet `tam_tasarim_seed_ozet_100val.md`).

| metrik (v2 − kontrol) | seed 42 | seed 1 | seed 2 | ort ± std | havuz Δ [%95 GA] (n=900) | Δ>0 % |
|---|---|---|---|---|---|---|
| SAM-IoU | +0.022 | +0.010 | +0.022 | +0.018 ± 0.007 | **+0.018 [+0.014, +0.022]** p=9e-23 | 66 |
| M2F SAM'siz zincir | +0.019 | +0.011 | +0.017 | +0.015 ± 0.004 | **+0.015 [+0.010, +0.021]** p=1e-9 | 59 |
| M2F pseudo-GT | +0.003 | +0.003 | −0.001 | +0.002 ± 0.002 | +0.002 [−0.000, +0.004] p=0.22 | 51 |
| FastSAM SAM'siz zincir | +0.007 | −0.019 | +0.015 | +0.001 ± 0.018 | +0.001 [−0.007, +0.008] p=0.26 | 53 |
| FastSAM nokta pGT | −0.010 | −0.015 | −0.012 | −0.013 ± 0.002 | **−0.013 [−0.018, −0.007]** | 48 |
| FastSAM en-iyi | −0.009 | −0.024 | −0.005 | −0.013 ± 0.010 | **−0.013 [−0.018, −0.007]** | 46 |
| ΔPSNR (dB) | −0.27 | −0.09 | −0.18 | −0.18 ± 0.09 | | |
| ΔLPIPS | +0.021 | +0.016 | +0.017 | +0.018 ± 0.003 | | |

Seviyeler (300 val): SAM-IoU kontrol 0.630–0.633 → v2 0.640–0.656; M2F SAM'siz kontrol 0.769–0.776 → v2 0.784–0.794;
FastSAM SAM'siz kontrol 0.609–0.614 → v2 0.595 / 0.617 / 0.624.

**Ne öğrendik.**
- **M2F SAM'siz kazanç 300 görüntüde güçlendi:** 100'de alt sınır +0.001 idi, şimdi +0.010; üç seed'de +0.011…+0.019.
  "SAM dışı zincirde GA > 0" kriteri artık rahat karşılanıyor. SAM-IoU kazancı da büyüdü (+0.014 → +0.018).
- **FastSAM SAM'siz zinciri gürültü değil, seed'e bağlı:** seed 1 300 görüntüde de −0.019 (100'de −0.020); seed 42/2
  pozitif. Havuz +0.001 [−0.007, +0.008]. Karar: FastSAM sonucu "nötr (seed'e bağlı)" olarak yazılır; nokta/en-iyi
  küçük tutarlı negatif (−0.013) sürüyor.
- Piksel kalite bedeli 300'de biraz daha görünür: ΔPSNR −0.18 dB (100'de −0.07), ΔLPIPS +0.018. Küçük ama üç seed'de aynı yönde.

**Karar.** Makale cümlesi: "SAM-IoU (+0.018) ve Mask2Former SAM'siz zincirinde (+0.015) üç seed'de tutarlı kazanç;
FastSAM'de nötr ve seed'e bağlı; PSNR −0.2 dB, LPIPS +0.018 küçük bedel." Sıradaki: maskesiz ablasyon (Colab), λ taraması.

## Luminans katmanlama: metrik yumuşak taşmayı "luminans sınırlı" bölgelerde mi görmüyor? (06.12.2026)

Şüphe: doz merdivenindeki bölgeler SAM'in RGB'de iyi segmente ettiği, çoğu güçlü luminans kenarlı nesneler;
taşma asıl eş-luminanslı sınırlarda (iki bölgeyi yalnız rengin ayırdığı) zarar verir ve orada metrik tepki
verebilir. Test: merdiven kaydındaki her bölge için sınır bandında luminans kontrastı |Y_iç−Y_dış| ve chroma
kontrastı hesaplandı (7×7 yerel ortalama, kenar pikselleri), bölgeler katmanlandı, **mevcut** skorlar katman
içinde okundu (SAM yok, yeniden üretim yok). Script `experiments/07_dose_ladder/luminans_katman.py`,
özet `luminans_katman_ozet.md`. Luminans kontrastı medyan 0.133 (çeyrekler 0.082 / 0.189); chroma/luminans oranı medyan 0.43.

**(a) 34 dB tek doz, n=458, çeyrekler.** SC (bölge IoU) hiçbir taşma üretecinde hiçbir çeyrekte düşmüyor; en düşük
luminans kontrastı çeyreğinde (Q1) bile Δ +0.014 / +0.014 / +0.016 (GA sıfırı içeriyor). bIoU'da Q1: diffusion −0.008,
alt-örn. −0.014, A′ +0.019; hepsi ns. Bölge düzeyi Spearman(Δ, luminans kontrastı) |ρ| ≤ 0.15, Spearman(Δ, chroma/lum oranı)
|ρ| ≤ 0.11. Chroma/lum oranı çeyreklerinde de taşma düşüşü yok (Q4 = sınırı rengin tanımladığı bölgeler: SC +0.011 / +0.006 / +0.012).
**Bant kaydırma şişmesi Q1'de 5 kat büyük:** bIoU +0.099 [+0.071, +0.128] (Q4'te +0.019). Yani SAM zayıf luminans
kenarında chroma'yı kullanıyor; eklenen chroma kontrastı orada en çok yardım ediyor.

**(b) 5 doz, n=50, medyan bölmesi.** Düşük luminans yarısında (n=25) SC yine düşmüyor (26 dB'de diffusion +0.021,
alt-örn. −0.015, A′ −0.002; kesin-monoton %8–28). bIoU'da tek sinyal: alt-örnekleme 0.611 → 0.520, Δ26 −0.091
[−0.168, −0.021]; diffusion −0.042 ns, A′ −0.023 ns; monotonluk yok (%16). Yüksek luminans yarısında hiçbir düşüş yok,
26 dB'de skorlar artıyor.

**Ne öğrendik.** Bölge seçimi yanlılığı açıklama değil: eş-luminanslı sınırlarda da bölge IoU'su yumuşak taşmaya tepki
vermiyor. Metriğin chroma'ya duyarlı olduğu yer zayıf luminans kenarları (bant kaydırma orada 5× şişiyor), ama yumuşak
yayılım chroma kenarını silmiyor, bulandırıyor; SAM maskesi bulanık chroma kenarını hâlâ buluyor. Tek zayıf istisna
bIoU + alt-örnekleme + en sert doz + düşük luminans (n=25, tek üreteç, monoton değil): makalede dipnot, iddia değil.
"Segmente edilebilirlik metriği" çerçevesi duruyor. Test 2 (doz eksenini sınır chroma kontrast kaybı yapmak) henüz yapılmadı.

## G3 — Model kıyasında Boundary-IoU (07.12.2026)

Soru: v2 kazancı sınırda mı, bölge içinde mi? 300 val, 3 seed, aynı prompt'larla SAM maskeleri yeniden üretildi
(`experiments/06_independent_segmentors/biou_olcum.py`; yeniden hesaplanan bölge IoU eski kayıtla birebir, uyuşmazlık 0),
sınır şeridi IoU'su (d = 0.02·hypot(h,w), doz merdiveniyle aynı) kayda eklendi. İstatistik `biou_istatistik.py` → `biou_ozet.md`.

| v2 − kontrol (havuz n=900) | seed 42 / 1 / 2 | havuz Δ [%95 GA] |
|---|---|---|
| bölge IoU | +0.022 / +0.010 / +0.022 | **+0.018 [+0.014, +0.022]** |
| Boundary-IoU | +0.023 / +0.009 / +0.022 | **+0.018 [+0.014, +0.022]** |

Seviyeler: gri 0.769 / 0.736, GT 0.825 / 0.796, kontrol ≈0.631 / 0.591, v2 ≈0.650 / 0.610 (bölge / sınır).
Bölge düzeyinde Spearman(Δbölge IoU, ΔbIoU) = **+0.95** (n=7044).

**Ne öğrendik.** İki metrik bu veride neredeyse aynı şeyi ölçüyor: SAM'in nokta-prompt maskesindeki hata, sınırın
birkaç piksel kayması değil, maskenin bütünüyle komşuya atlaması ya da bölgeyi kaybetmesi. Böyle olunca "kazanç
sınırda mı içte mi" sorusu ayrışmıyor; maske doğruysa ikisi de doğru. Yorum: v2 kazancı **bölge düzeyinde maske
doğruluğu** (daha az "yanlış nesne"), daha keskin sınır değil. Makalede "sınırları keskinleştiriyor" denmez;
"nesne maskesini koruyor" denir. bIoU ana tabloya eklenmez (bilgi eklemiyor), yöntem bölümünde bir cümle.

## Maskesiz ablasyon — giriş kılavuzu gerekli mi? (nomask, 07.12.2026)

**Soru.** v2 kazancı loss'tan mı, girişteki LoRA-gri-SAM sınır haritasından mı? Tez başlığındaki "frozen foundation
model" hem critic'i hem giriş kılavuzunu kapsıyordu; kılavuzun katkısı hiç ayrı ölçülmemişti.

**Yöntem.** `notebooks/12_full_design_v2_nomask.ipynb` (Colab T4, seed 42, 5 epoch, 5000 görüntü): giriş yalnız Y (1 kanal),
mimari/loss/veri sırası v2 ile aynı. `unet_nomask_mse.pth` (kontrol) ve `unet_nomask_pgt.pth` (+SC v2, hedef orijinal
SAM @ GT-RGB, λ=0.05). Ölçüm: 300 val, K=8, SAM / M2F / FastSAM, kısmi mod (yalnız iki yeni model hesaplandı, ~1 sa).
`tam_tasarim_istatistik.py` iki yeni karşılaştırma üretiyor: "loss etkisi (maskesiz)" ve "maske girişi etkisi" (MSE
altında ve SC altında). Doygunluk: `loss_tabani_testi.py` (n=40).

**Sonuç (300 val, seed 42).**

| karşılaştırma | SAM-IoU | M2F SAM'siz | FastSAM SAM'siz | FastSAM en-iyi | ΔPSNR / ΔLPIPS |
|---|---|---|---|---|---|
| loss etkisi, maskesiz: nomask+SC − nomask MSE | **+0.025** [+0.020, +0.030] | **+0.014** [+0.006, +0.022] | +0.004 [−0.010, +0.018] | −0.011 [−0.021, −0.001] | −0.12 dB / +0.025 |
| maske etkisi, SC altında: full_pgt − nomask_pgt | −0.002 [−0.005, +0.001] | −0.001 [−0.006, +0.005] | +0.000 [−0.009, +0.010] | −0.002 | −0.08 dB / −0.003 |
| maske etkisi, yalnız MSE: full_mse − nomask_mse | +0.001 [−0.005, +0.007] | −0.006 [−0.015, +0.004] | −0.002 [−0.015, +0.011] | −0.004 | +0.06 dB / +0.002 |

Karşılaştırma için v2 seed 42 loss etkisi (maskeli): SAM +0.022, M2F +0.019, FastSAM SAM'siz +0.007; havuz (3 seed):
SAM +0.018, M2F +0.015. Doygunluk (HSV S, n=40): nomask MSE 0.216, nomask+SC 0.215 (GT 0.272; maskeli kontrol 0.177,
v2 0.232).

**Ne öğrendik.**
- Kazancın tamamı loss'tan geliyor. Maskesiz model + SC v2, maskeli tam tasarımla aynı kazancı veriyor (M2F'de hatta
  aynı seed'de +0.014 vs +0.019, GA'lar iç içe). Maske girişinin etkisi her metrikte sıfırı kapsıyor, hem MSE hem SC altında.
- Giriş kılavuzu olarak LoRA-gri-SAM gereksiz. Yöntem sadeleşiyor: **giriş yalnız Y, loss dondurulmuş SAM critic'i**
  (orijinal SAM, hedef GT-RGB). Aşama 0 LoRA, yöntemin parçası olmaktan çıkıp "modalite açığı analizi" bölümünde kalır;
  tez başlığındaki "frozen foundation model" yalnız critic'i anlatır.
- Yan gözlem: maskesiz kontrolün doygunluğu maskeli kontrolden yüksek (0.216 vs 0.177); sınır haritası girişi
  MSE modelini daha soluk yapıyordu. SC altında ikisi eşitleniyor (0.215 / 0.232).
- FastSAM "en-iyi" sütununda küçük negatif (−0.011) maskeli v2'yle aynı desen (havuz −0.011); "SC kazancı FastSAM'e
  taşınmıyor" bulgusu maskesizde de aynı.
- Sonraki: v3 (SC tam batch'e) bu sadeleşmiş mimariyle de koşulabilir; H serisi girişe bağlı değil.

## I6 + I7 — Çözünürlük referansları ve COCO insan-maskesi hedefli ölçüm (08.12.2026)

**I6 — 256→1024 referansları (pseudo-GT protokolü, 300 val, 3 segmentör).** Ölçüm scriptlerine iki girdi eklendi:
gri ve GT 256'ya indirilip 1024'e büyütülmüş ("Gri giriş 256→1024", "GT-RGB 256→1024"); 256 çıkışlı modellerin taban ve tavanı.

| girdi | SAM-IoU | M2F SAM'siz | FastSAM SAM'siz |
|---|---|---|---|
| gri 1024 / gri 256→1024 | 0.769 / 0.661 | 0.841 / 0.797 | 0.804 / 0.628 |
| GT 1024 / GT 256→1024 | 0.825 / 0.736 | 1.000 / 0.876 | 1.000 / 0.780 |
| kontrol (full_mse) / v2 | 0.632 / 0.653 | 0.776 / 0.794 | 0.610 / 0.617 |

Yalnız çözünürlük GT'ye SAM'de 0.089 kaybettiriyor; 256 modellerinin tavanı 0.736, gri tabanı 0.661. v2 (0.653) hâlâ gri-256'nın
altında (corrections §gri300 ile uyumlu). Eski tablolardaki "gri 1024" satırı modellerle kıyas için çözünürlük karışıklığı taşıyor;
makalede referans gri-256 / GT-256 olmalı.

**I7 — dairesellik: hedef COCO insan maskesi (`coco_bolge_olcum.py`, `coco_bolge_istatistik.py` → `coco_bolge_ozet.md`).**
Bölgeler SAM pseudo-GT'den değil `instances_val2017` polygon'larından (iscrowd=0, alan ≥ 32²; K≤8; prompt instance içinden
rastgele piksel; hedef COCO maskesi); 289 görüntü, 1086 instance; 16 girdi, orijinal SAM nokta maskesi IoU. Tek nokta prompt'u
parça/bütün belirsizliği taşıyor: SAM GT-RGB'de instance'ların yalnız %41'inde IoU ≥ 0.5. İki katman: tümü ve "SAM'in GT'de
çözebildiği" (GT-RGB IoU ≥ 0.5, 218 görüntü).

| karşılaştırma (görüntü düzeyi Δ) | tüm instance'lar | GT-IoU ≥ 0.5 | aynı Δ, hedef pseudo-GT |
|---|---|---|---|
| Deney C +SC (hedef pGT) − baseline | **−0.057** [−0.068, −0.045] | **−0.036** [−0.055, −0.018] | +0.049 |
| Deney C +SC (kapalı döngü) − baseline | **−0.048** | **−0.030** | +0.038 |
| v1 tam tasarım +SC (gri hedef) − kontrol | **−0.025** | −0.014 [−0.028, −0.001] | +0.030 |
| v2 seed 42 / 1 / 2 − kontrol | −0.011 / +0.000 / −0.001 | +0.005 / +0.009 / **+0.015** | +0.022 / +0.010 / +0.022 |
| v2 havuz 3 seed − kontrol | −0.004 [−0.009, +0.001] | **+0.010** [+0.003, +0.017], p_Holm 0.001 | +0.018 |
| maskesiz +SC v2 − maskesiz MSE | **−0.013** | +0.006 [−0.004, +0.016] | +0.025 |
| baseline − gri-256 | **+0.020** [+0.011, +0.029] | +0.010 [−0.001, +0.021] | **−0.029** |
| GT − gri | +0.014 | **+0.060** | +0.055 |

Görüntü düzeyinde iki protokolün korelasyonu her girdi için ρ ≈ 0 (−0.02…+0.09): **farklı şeyler ölçüyorlar.**

**Ne öğrendik.**
1. **Gri/pGT hedefli SC loss insan nesnesine zarar veriyor.** Deney C ve v1 modelleri pseudo-GT protokolünde +0.03…+0.05 kazanırken
   COCO maskesinde −0.03…−0.06 kaybediyor; her katmanda, Holm sonrası anlamlı. "SAM'e özgü uyum" teşhisi insan etiketiyle
   doğrulandı ve sertleşti: SAM'in kendi cevabına benzeme, insanın nesne sınırından uzaklaşma pahasına oluyor.
2. **v2 (GT hedefli) kazancı insan maskesinde küçük ama var:** çözülebilir instance'larda 3 seed havuzu +0.010 (GA > 0); tüm
   instance'larda sıfır (parça/bütün gürültüsü baskın). pGT protokolündeki +0.018'in yaklaşık yarısı. Yön doğru, etki küçük.
3. **"MSE renklendirme gri girişin altına düşer" bulgusu insan maskesinde tekrar etmiyor.** Baseline − gri-256 COCO hedefinde
   +0.020 (tümü) / +0.010 (çözülebilir); pGT hedefinde −0.029. Problem analizi (Bölüm 4, Zhang dahil) pseudo-GT protokolüne
   bağlı; pGT bölgeleri SAM'in GT'deki kendi cevabı olduğu için "GT'ye SAM gözüyle benzerlik" ölçüyor. Zhang'ın düşüşü de
   bu protokolle ölçüldü → insan maskesiyle yeniden ölçülmeli (I9).
4. **Makale için metrik kararı:** birincil metrik insan anotasyonu hedefli olmalı (COCO instance, SAM'in çözebildiği katman
   önceden ilan edilerek; ya da kutu prompt'u ile belirsizlik azaltılarak). pGT protokolü ve M2F/FastSAM zincirleri ikincil.
   "Nesne tutarlılığı" iddiası COCO'da +0.010'a iner; v3'ün büyütmesi gereken sayı bu.
5. Parça/bütün belirsizliği için iyileştirme adayı (I7b): instance kutusu prompt'u ya da 3-maske çıktısından en iyi; SAM'in
   GT'de çözebildiği oran %41'den yükselir, güç artar. Mevcut JSON ile değil, yeniden ölçümle (~1.5 sa).

## I7d — Model çıktılarında CDR, SAM'den bağımsız taşma metriği (08.12.2026)

**Soru.** v2 kazancı SAM'siz, literatürde yayınlanmış bir taşma metriğinde (CDR, Kim vd. 2021: GT'nin Lab a*b* SLIC
süperpiksel sınırlarında çıktıda farklı kümelere düşen komşu oranı; yüksek iyi) de görünüyor mu? `cdr_model_olcum.py`
(300 val, 16 girdi, 1024 çözünürlük = Bölüm 4 protokolü; 256 çıktılar bilinear büyütülür) → `cdr_model_ozet.md`.

| karşılaştırma | Δ CDR [%95 GA] | Δ>0 % |
|---|---|---|
| GT − baseline (tavan farkı) | +0.0238 [+0.0225, +0.0251] | 99 |
| v2 havuz (3 seed, görüntü-küme) − kontrol | **+0.0023** [+0.0017, +0.0029] | 71 |
| v2 seed 42 / 1 / 2 − kontrol | +0.0026 / +0.0017 / +0.0028, üçü GA>0 | 65 / 60 / 65 |
| maskesiz v2 − maskesiz MSE | **+0.0017** [+0.0008, +0.0026] | 57 |
| Deney C pGT / kapalı döngü − baseline | +0.0012 [+0.0002, +0.0022] / −0.0000 | 52 / 52 |
| v1 (gri hedef) − kontrol | +0.0002 [−0.0007, +0.0011] | 54 |
| maske etkisi (MSE / SC) | −0.0003 / +0.0005, sıfırı kapsıyor | |

Düzeyler: GT 1.000, GT-256 0.993, baseline ≈ 0.976, v2 ≈ 0.978. Gri girişin CDR'ı (0.98) anlamsız: chroma yok, SLIC
uzamsal ızgaraya düşüyor; gri referansı bu metrikte kullanılmaz.

**Ne öğrendik.**
- SAM'den bağımsız, taşmaya özel bir metrik de v2'yi kontrolün üstüne koyuyor; üç seed'de ayrı ayrı ve havuzda GA > 0,
  görüntülerin %71'inde artış. Maskesiz çiftte de var (doygunluk eşit) → doygunluk artefaktı değil.
- Büyüklük küçük: GT − baseline açığının ~%10'u. Yön tutarlı, etki mütevazı; COCO insan maskesiyle (+0.010 ≈ açığın
  %7'si) aynı ölçekte.
- Eski reçeteler (Deney C, v1) CDR'da hiçbir şey yapmıyor; v2 ile ayrışma burada da var. "SAM'i kandırma" itirazına
  üçüncü bağımsız cevap: bağımsız segmentör (M2F), insan maskesi (COCO), rakip metrik (CDR) üçü de v2'de küçük kazanç,
  eski reçetelerde yok ya da zarar.
- Makalede: ana tabloya CDR sütunu eklenebilir (ucuz, SAM'siz, yayınlanmış). Sınır: CDR gerçek A/B vakalarını ayıramamıştı
  (Bölüm 4), kaba bir metrik; destek kanıtı, ana kanıt değil.

## Seri J — kapalı döngüsüz lokal tarama, kontrol mantığıyla (09.12.2026, gece zinciri)

Soru: SAM'i döngüye sokmadan, aynı U-Net / veri / seed 42 / 5 epoch / 5000 görüntü ile nesne tutarlılığı artırılabilir mi?
Ön-kayıtlı ölçüt: COCO insan-maskesi SAM-IoU Δ ≥ +0.02 ve GA sıfırı dışlasın, CDR ve M2F aynı yönde, PSNR ≤0.3 dB / LPIPS ≤0.02 maliyet.
Kontrol: `unet` varyantları → `Maskesiz, yalnız MSE`; `region` varyantları → `region_mse` (aynı mimari, yalnız MSE).
Kod: `experiments/08_local_series/train_unet.py`, `experiments/08_local_series/region_unet.py`, `experiments/08_local_series/run_series_j.sh`; özet `experiments/08_local_series/summary.md`; checkpoint/cfg/hist `checkpoints/seri/`.
Varyantlar: (a) bölge-içi chroma varyans menteşe loss'u (pGT bölgeleri, λ=0.3/1/3), (b) VGG algısal loss (λ=0.02, hakem kontrolü),
(c) bölge-ortalaması enjeksiyonlu U-Net (`RegionUNet`, decoder 64/128 px'te 1×1 sıfır-init, bölge haritası pGT = oracle),
(d) (c) + bölge loss'u λ=1.

Sonuç (Δ kontrole göre, görüntü düzeyi bootstrap %95 GA, n=289 görüntü / 218 çözülebilir):

| varyant | COCO tümü | COCO çözülebilir | CDR | pGT SAM-IoU | M2F | ΔPSNR / ΔLPIPS |
|---|---|---|---|---|---|---|
| bölge loss λ=0.3 | −0.0003 (GA 0 içerir) | +0.0020 (0 içerir) | +0.0011 ✓ | +0.0048 ✓ | +0.0063 (0 içerir) | −0.03 / −0.001 |
| bölge loss λ=1 | −0.0024 | +0.0004 | +0.0009 ✓ | +0.0102 ✓ | +0.0056 | +0.03 / +0.004 |
| bölge loss λ=3 | −0.0010 | +0.0027 | +0.0008 ✓ | +0.0087 ✓ | +0.0058 | −0.02 / +0.008 |
| VGG λ=0.02 | +0.0076 | −0.0068 | +0.0020 ✓ | **−0.0153** ✓ | +0.0018 | +0.11 / −0.004 |
| region_mse (vs maskesiz MSE) | **+0.0066** ✓ [+0.0013,+0.0121] | **+0.0100** ✓ [+0.0012,+0.0193] | +0.0007 | +0.0162 ✓ | +0.0044 | −0.11 / −0.003 |
| region + bölge λ=1 (vs region_mse) | +0.0021 | +0.0089 (p=0.004, GA [−0.0008,+0.0181]) | +0.0005 | +0.0255 ✓ | +0.0067 | +0.01 / +0.002 |
| region + bölge λ=1 (vs maskesiz MSE) | **+0.0087** ✓ [+0.0011,+0.0162] | **+0.0189** ✓ [+0.0081,+0.0300] | — | — | — | −0.10 / −0.001 |

Okuma:
- **Bölge loss'u tek başına yetmiyor.** Üç λ'da COCO Δ ≈ 0; yalnızca pGT SAM-IoU ve CDR'de küçük pozitif. pGT bölgelerini
  hedef aldığı için pGT ölçeğinde kazanç beklenen; insan maskesinde görünmüyor. Ölçütü geçmiyor.
- **VGG hakem kontrolü iyi çalıştı:** PSNR/CDR'yi iyileştiriyor ama SAM-IoU'yu düşürüyor (−0.015); "iyi görünen her loss
  nesne tutarlılığını artırmaz" argümanının somut örneği. COCO'da karışık (tümü +, çözülebilir −).
- **Mimari (bölge enjeksiyonu) tek başına COCO'da GA>0 kazanç veriyor** (+0.0066 / +0.0100), PSNR/LPIPS maliyetsiz (hatta iyileşme).
  Bu, loss değil **giriş/mimari** yolu; eski "maske girişi işe yaramıyor" bulgusuyla çelişmiyor: oradaki giriş kenar kanalıydı,
  burada bölge-ortalaması özellik enjeksiyonu (MT-Color tarzı). Ancak bölge haritası pGT (GT-RGB'den AMG) = **oracle**;
  inference'ta gri-SAM (LoRA) maskesiyle tekrarlanmadan yöntem sayılmaz.
- **region + bölge loss, maskesiz MSE'ye göre çözülebilirde +0.019 [+0.008,+0.030]:** ön-kayıtlı eşiğe (+0.02) GA içinde değiyor
  ama nokta tahmini altında; mimariye göre ek katkı (+0.009) GA'da sıfırı içeriyor. Yani kazancın çoğu mimariden.
- CDR hepsinde ≈ +0.001; doygun metrik, ayırt etmiyor. M2F hepsinde +0.004…+0.007, GA sıfırı içeriyor (n=299, tek seed).
- Karşılaştırma: v2 (SAM kapalı döngü, hedef GT) maskesiz kontrole göre COCO tümü **−0.013**, çözülebilir +0.006 (GA 0 içerir);
  region_mse tek seed'de v2'den daha iyi ve SAM'siz.

Karar adayları (kullanıcıyla konuşulacak): (1) region mimarisini gri-SAM/LoRA bölge haritasıyla (oracle değil) tekrar — Colab,
maske önbelleği ~25 dk; (2) 3 seed; (3) held-out val 300–999'da doğrulama; (4) bölge loss'u düşür, mimariye odaklan.

## v3 — SC loss tam batch'e (H1 ızgara / H2 bölge prompt), Colab eğitimi, lokal ölçüm (09.12.2026)

Soru: v2'nin küçük kazancı critic sinyalinin zayıflığından mı (SC her batch'te 1/8 görüntü)? v3: SC batch'in tamamına,
λ=0.05, hedef aynı (orijinal SAM @ GT-RGB, yumuşak); prompt ızgara (8×8) veya pGT bölge (K=8). Kontrol `full_mse` (seed 42).
Checkpoint'ler `checkpoints/full_design/unet_full_v3{grid,region}.pth` (Colab, 07–08.12); ölçüm `experiments/08_local_series/run_v3_eval.sh` 09.12 18:42–19:22.

| model − kontrol (300 val, GA %95) | SAM-IoU pGT | M2F SAM'siz | CDR | COCO tümü | COCO çözülebilir | PSNR / LPIPS |
|---|---|---|---|---|---|---|
| v2 (hedef GT, 1/8 batch) | +0.022 ✓ | +0.019 ✓ | +0.0026 ✓ | **−0.011** ✓ | +0.005 (0 içerir) | −0.27 dB / +0.021 |
| v3 ızgara (tam batch) | +0.024 ✓ | +0.010 ✓ | +0.0025 ✓ | **−0.016** ✓ | +0.007 (0 içerir) | −0.02 dB / +0.012 |
| v3 bölge (tam batch) | +0.036 ✓ | +0.012 ✓ | +0.0025 ✓ | **−0.030** ✓ | −0.006 (0 içerir) | −0.17 dB / +0.018 |

Okuma:
- Sinyali 8× büyütmek SAM'in kendi puanını büyüttü (ızgara +0.024, bölge +0.036) ama **bağımsız hakemlerde büyütmedi**:
  M2F v2'den küçük (+0.010/+0.012 vs +0.019), CDR aynı (+0.0025), COCO insan maskesinde **daha kötü** (−0.016 / −0.030, GA 0 dışlıyor).
- Bölge prompt'u en çok SAM'i memnun ediyor, insan maskesinde en çok zarar veriyor: "SAM için griye benze" kestirmesinin güçlenmesi.
- Sonuç: loss yolunun en güçlü halinde bile kazanç SAM'e özgü; H1/H2 kapandı, H3 λ taraması ve H8 3 seed gereksiz.
  Seri J ile birlikte okuma: ceza (loss) yolu doymuş, rehber (mimari) yolu açık; J5 bunun oracle'sız testi.

## J5 — RegionUNet oracle'sız haritayla (10.12.2026, 00:44–11:04, `experiments/08_local_series/run_j5.sh`)

Harita: LoRA gri-SAM ep7 + kanonik AMG (16×16, pred_iou 0.88, stab 0.95, min_area 100) gri görüntüde → `dataset/{train,val}/masks_gray_lora/`
(val 300 ~16 dk, train 5000 ~8 s, uyku kesintili). Aynı iki model (RegionUNet MSE, RegionUNet+bölge λ=1), seed 42, 5 epoch, ~23 dk/eğitim.

| model − kontrol (300 val, GA %95) | COCO tümü | COCO çözülebilir | CDR | SAM-IoU pGT | M2F SAM'siz | PSNR / LPIPS |
|---|---|---|---|---|---|---|
| RegionUNet MSE, pGT harita (oracle, J3) − maskesiz MSE | **+0.0066** ✓ | **+0.0100** ✓ | +0.0007 | **+0.0162** ✓ | +0.0044 | −0.11 / −0.003 |
| RegionUNet MSE, gri-SAM harita (J5) − maskesiz MSE | **+0.0075** ✓ | +0.0089 (GA −0.0009'a değiyor) | **+0.0010** ✓ | **+0.0082** ✓ | +0.0034 | −0.11 / −0.003 |
| RegionUNet+bölge, gri harita − RegionUNet MSE gri | +0.0006 | +0.0061 | −0.0003 | **+0.0127** ✓ | +0.0046 | −0.04 / +0.003 |

Okuma:
- Oracle'sız haritayla kazanç **aynı düzeyde kaldı** (COCO +0.0075 vs +0.0066); harita kalitesi darboğaz değil, LoRA gri-SAM yeterli.
  Mimari yol gerçek kullanım koşulunda da açık; Aşama 0 (LoRA) yöntemin doğal parçası.
- Bölge loss'unun gri haritada ek payı yine yalnız pGT SAM-IoU'da (+0.0127); bağımsız hakemlerde ≈0. Loss yolu kapalı kalıyor.
- Mutlak kazanç küçük (+0.008, ön-kayıtlı eşik +0.02'nin altında) ve PSNR −0.11 dB. Sepya MSE tabanında taşacak renk az;
  gerçek test renk basan tabanda (Zhang, K1), aynı haritalarla.

## J6 / K5 — 3 seed, test-zamanı baseline (10–11.12.2026, `experiments/08_local_series/run_j6.sh`; held-out ve K4 lokalde iptal)

J6: `train_unet.py --seed`; nomask_mse_s1/s2 (kontrol) + region_mse_gri_s1/s2, her seed kendi kontrolüyle eşleşir. K5: eğitim yok —
maskesiz MSE çıktısının CbCr'si gri-SAM LoRA haritası bölgesi içinde medyanla değiştirilir (tam / ½ karışım), `bagimsiz_segmentor_olcum.py` "post/" modeli.

| model − kontrol (300 val, GA %95) | COCO tümü | COCO çözülebilir | CDR | SAM-IoU pGT | M2F SAM'siz | PSNR / LPIPS |
|---|---|---|---|---|---|---|
| RegionUNet gri harita, seed 42 (J5) | **+0.0075** ✓ | +0.0089 | **+0.0010** ✓ | **+0.0082** ✓ | +0.0034 | −0.11 / −0.003 |
| seed 1 | +0.0032 | +0.0047 | +0.0000 | **+0.0064** ✓ | −0.0048 | −0.07 / −0.001 |
| seed 2 | **+0.0061** ✓ | **+0.0139** ✓ | −0.0001 | **+0.0145** ✓ | +0.0017 | +0.15 / −0.002 |
| **3 seed havuzu** (n=867) | **+0.0056** [+0.0022,+0.0095] | **+0.0092** [+0.0041,+0.0141] | +0.0003 | **+0.0097** ✓ | +0.0001 | −0.01 / −0.002 |
| K5 bölge medyanı (eğitimsiz) | +0.0047 | **+0.0254** [+0.0121,+0.0405] | **−0.0010** ✓ | **+0.0448** ✓ | **+0.0086** ✓ | +0.05 / +0.002 |
| K5 medyan ½ | +0.0005 | **+0.0106** ✓ | +0.0002 | **+0.0255** ✓ | **+0.0075** ✓ | +0.06 / +0.001 |

Okuma:
- Enjeksiyon kazancı seed'e dayanıklı (havuz GA sıfırı dışlıyor) ama küçük; CDR ve M2F havuzda sıfır → yalnız SAM'in gördüğü yerde.
- **Eğitimsiz medyan baseline eğitilmiş enjeksiyonu geçiyor** (çözülebilir +0.025, M2F +0.009, PSNR düşmeden). Bu tabanda enjeksiyonun
  öğrendiği şey "bölge içini düzleştir"den fazlası değil.
- Sonuç: sepya MSE tabanında tavan; held-out (COCO 528/700'de durduruldu, `*_heldout.json` kısmi) ve K4 LoRA'sız harita lokalde iptal.
  Tek test Zhang tabanında (K1): kontrol / SAM rehber / SAM hakem (v2) / medyan baseline, aynı tablo. Rapor §6 Seri J "Okuma ve karar (13.12)".

## K1 — Zhang ECCV16 tabanında dört satır (13–14.12.2026, RunPod RTX 4090, `experiments/09_zhang_k1/run_k1.sh`)

Reçete: Zhang önceden eğitilmiş ağırlıktan fine-tune, 5000 train, 5 epoch, batch 8, seed 42, lr 1e-5 (tüm parametreler), BN donuk, Zhang 313-kutu
loss + yeniden dengeleme. Satırlar: kontrol / rehber (bölge enjeksiyonu, gri-SAM LoRA haritası) / hakem (v2 SC loss, λ=1 ve 5, n_sc=4) / eğitimsiz
bölge medyanı (kontrol çıktısı). Süre: kontrol 14 dk, rehber 12 dk, hakem 94 dk ×2, ölçüm 300 val 37 dk. Özet `experiments/09_zhang_k1/summary_zhang.md`.

| model − kontrol (300 val, GA %95) | COCO tümü | COCO çözülebilir | M2F SAM'siz | CDR | SAM-IoU pGT | PSNR / LPIPS | renklilik Δ |
|---|---|---|---|---|---|---|---|
| kontrol − Zhang orijinal (fine-tune etkisi) | +0.0006 | +0.0100 | +0.0084 | +0.0001 | **+0.0082** ✓ | +0.70 dB / −0.009 | −3.0 |
| rehber (enjeksiyon) | +0.0003 | +0.0022 | −0.0016 | −0.0001 | +0.0016 | +0.00 / −0.000 | 0.0 |
| hakem λ=1 | −0.0015 | +0.0048 | +0.0001 | −0.0003 | **+0.0099** ✓ | +0.15 / −0.001 | −2.0 |
| hakem λ=5 | **−0.0078** ✓ | +0.0055 | +0.0046 | +0.0005 | **+0.0146** ✓ | +0.45 / −0.002 | −4.3 |
| medyan (eğitimsiz) | +0.0107 | **+0.0364** ✓ | −0.0002 | **−0.0079** ✓ | **+0.0566** ✓ | +0.07 / +0.001 | – |
| medyan ½ | **+0.0104** ✓ | **+0.0281** ✓ | +0.0012 | +0.0002 | **+0.0363** ✓ | +0.11 / −0.001 | – |

Düzeyler: Zhang kontrol COCO 0.441 / çözülebilir 0.648 / M2F 0.774 / PSNR 22.6 / renklilik 37 (maskesiz MSE U-Net: 0.440 / 0.651 / 0.781 / 23.6 / ~16).

Okuma:
- **Hakem (SC loss) yolu Zhang'da da SAM'e özgü:** SAM-IoU pGT ↑ (+0.010/+0.015), insan maskesi ve M2F sıfır; λ=5'te insan maskesinde zarar (−0.008 ✓).
  U-Net'teki v1/v2/v3 bulgusu gerçek bir renklendiricide tekrarlandı.
- **Rehber satırı test edilemedi:** enjeksiyon ağırlıkları eğitim sonunda hâlâ ~0 (norm 0.18, maks |w| 0.004; omurga conv ~0.23). lr 1e-5 ile 3125
  adımda sıfır-init modül hareket edemedi; kontrolle çıktı birebir aynı (PSNR/LPIPS/renklilik özdeş). Bu bir null sonuç değil, protokol hatası:
  yeni modüle ayrı lr gerekir (U-Net'te 2e-4 ile çalışmıştı). → K1b: param grubu (inj lr 1e-3, omurga 1e-5), tek koşu ~12 dk.
- **Medyan baseline Zhang'da da SAM-ölçümlü metrikleri yükseltiyor** (insan maskesi +0.036, pGT +0.057) ama M2F sıfır ve CDR düşüyor (−0.008 ✓):
  düzleştirme SAM'in maske çıkarmasını kolaylaştırıyor, SAM'siz hakem ve kenar metriği bunu kazanç saymıyor. "İnsan maskesi" metriği de SAM'i ölçüm
  aracı olarak kullandığından bu etkiye açık; makalede M2F ve CDR ile birlikte okunmalı.
- Fine-tune'un kendisi: PSNR +0.7, renklilik −3 (COCO'ya uyum, hafif solma), SAM +0.008.
- Ön-kayıtlı kriter (rehber ≥ +0.02 çözülebilir, medyanı geçsin): bu koşuda sağlanmadı; rehber K1b'de yeniden ölçülecek, kriter aynı.

## K1b — rehber satırı, enjeksiyon lr düzeltmesi (14.12.2026, RunPod 4090, 22 dk, `experiments/09_zhang_k1/run_k1b.sh`)

Tek fark: enjeksiyon modülü lr 1e-3 (param grubu), omurga 1e-5. Modül bu sefer öğrendi: |W| 6.79, maks 0.23 (K1: 0.18 / 0.004).

| model − Zhang kontrol (300 val, GA %95) | COCO tümü | COCO çözülebilir | M2F SAM'siz | CDR | SAM-IoU pGT | PSNR / LPIPS | renklilik Δ |
|---|---|---|---|---|---|---|---|
| rehber, inj lr 1e-3 (K1b) | **+0.0067** ✓ | **+0.0113** ✓ | −0.0067 (0 içerir) | **−0.0011** ✓ | **+0.0133** ✓ | +0.09 / −0.002 | −1.1 |
| medyan (eğitimsiz, K1) | +0.0107 | **+0.0364** ✓ | −0.0002 | **−0.0079** ✓ | **+0.0566** ✓ | +0.07 / +0.001 | – |
| hakem λ=1 (K1) | −0.0015 | +0.0048 | +0.0001 | −0.0003 | **+0.0099** ✓ | +0.15 / −0.001 | −2.0 |

Ön-kayıtlı kriter: çözülebilir ≥ +0.02 ✗ (+0.011); M2F aynı yönde ✗ (−0.007); medyanı geçsin ✗ (0.011 < 0.036); renklilik ≥ %90 ✓; PSNR ✓. **Sağlanmadı.**

Okuma:
- Enjeksiyon öğrenince imza medyan ve hakemle aynı: SAM'in ölçtüğü her şey artıyor (pGT +0.013, insan maskesi +0.011), SAM'siz hakem (M2F) düşüyor,
  kenar metriği (CDR) düşüyor. Yani mekanizma "SAM bölgesi içinde rengi düzleştir"i öğreniyor; bu, bağımsız ölçülerde nesne tutarlılığı değil.
  SAM döngüde değilken bile harita SAM'den geldiği için kazanç SAM'e özgü kalıyor.
- Eğitimsiz medyan hâlâ eğitilmiş enjeksiyonun 3 katı; öğrenilen şey basit düzleştirmeden az.
- Sonuç: Zhang tabanında da SAM'i rehber olarak vermek bağımsız hakemlerde kazanç vermiyor. Üç kullanım biçimi (hakem, rehber, test-zamanı medyan)
  aynı tabloda; hepsi SAM-ölçümlü metrikleri yükseltip SAM'siz metrikleri yükseltmiyor. Yöntem makalesi iddiası düşüyor; analiz makalesi çerçevesi.

## Oracle renk testi (14.12.2026, lokal, eğitim yok, 43 dk)

Soru: bağımsız hakem (Mask2Former) için kaldıraç "hangi renk" mi, "yapı/taşma" mı? Zhang kontrol çıktısında her gri-SAM bölgesinin ab
ortalaması GT'nin bölge ortalamasına kaydırıldı; (a) bölge içi yapı korunarak (ab + Δmean), (b) düz (bölge = GT ortalaması). `post/zhang_oracle*`.

| model − Zhang kontrol (300 val) | COCO tümü | COCO çözülebilir | M2F SAM'siz | CDR | SAM-IoU pGT | PSNR / LPIPS |
|---|---|---|---|---|---|---|
| oracle bölge rengi, yapı korunur | +0.005 | **+0.026** ✓ | +0.009 (0 içerir) | +0.000 | **+0.088** ✓ | +2.95 dB / −0.049 |
| oracle bölge rengi, düz | +0.007 | **+0.028** ✓ | **+0.014** ✓ | **−0.008** ✓ | **+0.094** ✓ | +3.43 dB / −0.053 |
| (kıyas) medyan, eğitimsiz | +0.011 | **+0.036** ✓ | −0.000 | **−0.008** ✓ | **+0.057** ✓ | +0.07 / +0.001 |

Düzeyler M2F: gri 256→1024 0.797, Zhang kontrol 0.774, oracle 0.783/0.788, GT 0.876.

Okuma:
- Bölge düzeyinde **doğru** renk bile M2F açığının (0.10) yalnız ~%10'unu kapatıyor (+0.009/+0.014); PSNR +3 dB ve SAM-metrikleri (+0.09) ise fırlıyor.
  Yani "yanlış bölge rengi" teşhisi SAM/PSNR için doğru, bağımsız segmentör için yetersiz.
- Gri giriş (renk yok) M2F'te her renklendirilmiş çıktıdan iyi (0.797): renklendirme M2F'i bozuyor ve bozulma bölge ortalamalarından değil,
  bölge altı ölçekte (küçük nesneler, doku içi renk lekeleri, ince yapılar; SAM 16×16 haritası ~50 bölge, bunları çözmüyor).
- Dolayısıyla SAM-bölgesi paradigması (hakem/rehber/medyan/oracle) M2F'in gördüğü hatayı adresleyemiyor; M2F'in gördüğü şey bölge
  ortalamasından daha ince. Bu, yöntem değil ölçek sorunu: bölge-düzeyi bilgi (SAM) ile segmentörün ihtiyacı (piksel/doku düzeyi doğruluk) örtüşmüyor.
- CDR: yapı korunduğunda 0, düzleştirildiğinde −0.008 → CDR gerçekten kenarları ölçüyor, renk ortalamasına duyarsız; medyan ve düz oracle aynı CDR cezası.

## Yapılacaklar

Güncel iş listesi ve takibi `TODO.md` dosyasında. Bu dosya yalnızca denemelerin kayıt ve sonuçlarını tutar.

## Makalede iddia nasıl kurulacak

- Ana iddia: dondurulmuş segmentasyon modeli, renklendirmede semantik tutarlılık critic'i
  olarak kullanılabilir; piksel/algısal kaliteyi bozmadan nesne düzeyinde tutarlılığı artırır.
- SC metriği "bleeding metriği" değil, "segmente edilebilirlik metriği": yapısal renk
  hatalarına (komşuyla kaynaşma, düz renk taşması) tepki verir (Deney B), yumuşak krom
  bulanıklığına vermez (meeting5). İki sonuç yan yana, metriğin çalışma bölgesi olarak.
- Limitasyonlar açıkça: gerçek taşmada otomatik etiketleme başarısız (Zhang), insan
  çalışması yok, metrik sınır kontrastıyla şişirilebilir, tek critic ailesi.
