# Segmentör critic'li renklendirme — literatür notu (09.12.2026)

Soru: mimaride mi sıkıntı var; kapalı döngü (GT'siz) doğru loss'la çözülebilir mi; literatür ne yapıyor?

## En yakın öncül: Hicsonmez, Akbaş, Duygulu — ASL (ICIP 2021) / ASC (Pattern Recognition Letters 2023)
- Eskiz renklendirme. **Dondurulmuş** panoptik segmentör (COCO-Stuff, 135 sınıf; "binary" ön/arka plan varyantı da var).
- Loss: Seg(gerçek renkli y) ile Seg(G(x)) **ayrımcıyla** (adversarial) karşılaştırılır; piksel loss'u değil. Giriş eskiz segmente edilmez.
  L_B = Σ log D_B(Seg_B(y)) + Σ log(1 − D_B(Seg_B(G(x)))); toplam L = L_G + L_B + L_M, ağırlıklar 1 (ablasyonla).
- **GT eşleşmesi gerekmiyor:** y hedef alandan herhangi bir gerçek renkli görüntü (CycleGAN varyantı eşleşmesiz). Segmentasyon etiketi gerekmiyor.
- Segmentasyon generatöre yalnız loss'tan girer; giriş/attention yok. Çıkarımda yalnız generatör.
- Kazanç FID'de: eşleşmesiz −4…−35, eşleşmeli −4…−6; mIoU kazançları küçük ve karışık; seed/varyans yok. Ağırlık 1 iyi, 0.1 ≈ baseline, 5 kötü.
- **Bizim için:** (a) atıf zorunlu, doğrudan emsal; (b) farkımız: SAM sınıf-bağımsız + promptable, eşleşmiş yumuşak maske loss'u,
  bağımsız segmentör/insan maskesi/CDR ile değerlendirme (onlar FID); (c) **kapalı döngünün literatürdeki karşılığı eşleşmesiz
  adversarial seg-tutarlılığı**: hedef "girişin maskesi" değil, "gerçek görüntülerin maske dağılımı". GT'siz çalışır, kandırma yolu
  "gri görün" değil (Seg(gri) dağılımı Seg(gerçek renkli) dağılımından farklı, ayrımcı yakalar).

## Sınıf-eğitimli segmentör loss'ları (eski)
- Zhao ve ark., BMVC 2018 / IJCV 2020 "Pixelated semantic colorization": segmentasyon loss'u + renklendirme loss'u **birlikte** eğitilir
  (dondurulmuş değil), piksel-düzeyi sınıf etiketi gerekir; VOC/COCO-Stuff. Sınıfa bağımlı.
- Kim ve ark., ICCV 2021 "Deep edge-aware interactive colorization against color-bleeding" (CDR'ın kaynağı): sınıf-eğitimli segmentörlerin
  **sınıfsız nesnelerde taşmayı önleyemediğini** söyler → sınıf-bağımsız critic (SAM) için doğrudan motivasyon. Atıf.
- Su ve ark., CVPR 2020 "Instance-aware image colorization": nesne kutuları girişte/füzyonda; loss'ta segmentör yok.

## Maske mimariye nasıl giriyor (güncel)
- MT-Color (2025, diffusion): piksel düzeyi **maske-attention**; farklı instance'ların pikselleri bilgi alışverişi yapamaz → taşma azalır.
- Cao ve ark., CGF 2021 (line art): tak-çıkar segmentasyon füzyon modülü.
- L-CAD (NeurIPS 2023): referring segmentation ile nesne konturu, instance-aware örnekleme (SAM değil).
- **Bizim için:** maskeyi 1 kanal sınır haritası olarak girişe eklemek literatürdeki en zayıf biçim; güncel işler bölge-kısıtlı attention
  kullanıyor. "Maske girişi katkı vermedi" bulgusu biçime bağlı olabilir (J serisi, bölge havuzlama / maske-attention varyantı).

## Tutarlılık düzenlemesi, genel
- Ko ve ark., CVPR 2022 "Self-supervised dense consistency regularization for I2I": tutarlılık ayrımcıya uygulanır, dondurulmuş model yok.
- TCR (Mustafa & Mantiuk 2020): dönüşüm tutarlılığı, yarı denetimli I2I.
- Xiao & Jiang, "Semantic-aware automatic colorization via unpaired cycle-consistent self-supervised network": "yüksek düzey semantik
  tutarlılık loss'u" + döngü tutarlılığı, eşleşmesiz; ayrıntı alınamadı (sayfa 403). Kontrol edilecek.
- Uyarı (yarı denetimli seg. literatürü): tutarlılık loss'u, bağlamı yok sayan piksel-başına kestirmeyle minimize edilebilir → bizim
  "SAM'e gri görün" kısayolunun genel hali.

## Sonuç: üç soruya cevap
1. **Mimari:** evet, iki yerde literatürden sapıyoruz. (i) Maske girişi sınır haritası olarak; literatür attention/füzyon kullanıyor.
   (ii) Hedef "girişin maskesi"; literatürde böyle bir hedef yok; hedef ya GT'nin maskesi (eşleşmiş) ya da gerçek görüntülerin maske
   dağılımı (adversarial, eşleşmesiz).
2. **Kapalı döngü doğru loss'la çözülür mü:** "girişin maskesi hedef" biçimiyle hayır (taban testi + insan maskesi). GT'siz istiyorsak
   literatürün yolu adversarial seg-tutarlılığı (Hicsonmez): SAM maskelerinin dağılımı üzerinde ayrımcı. SAM'de prompt bağımlılığı
   bunu zorlaştırır; AMG tam bölümleme ya da sabit ızgara logit haritası üzerinde ayrımcı düşünülebilir. Yeni fikir, ucuz değil.
3. **Yenilik konumu:** "dondurulmuş segmentör critic" fikri Hicsonmez'de var (sınıf-eğitimli, adversarial, FID ile ölçülmüş). Bizim
   katkı: sınıf-bağımsız promptable critic + eşleşmiş yumuşak maske loss'u + critic'ten bağımsız değerlendirme protokolü + critic'i
   kandırma bulgusu. "Yeni olan #2" (7.6) buna göre daraltılmalı; Hicsonmez'e karşı kıyas (aynı reçetede M2F adversarial) güçlü olur.

## Kaynaklar
- https://arxiv.org/abs/2102.06192 · https://arxiv.org/abs/2301.08590 (Hicsonmez)
- https://arxiv.org/pdf/1808.01597 · https://pure.uva.nl/ws/files/58951992/Zhao2020_Article_PixelatedSemanticColorization.pdf (Zhao)
- https://arxiv.org/pdf/2107.01619 (Kim, CDR) · https://arxiv.org/html/2505.08705 (MT-Color) · https://onlinelibrary.wiley.com/doi/10.1111/cgf.14396 (Cao)
- https://arxiv.org/abs/2305.15217 (L-CAD) · https://arxiv.org/pdf/2410.02288 (survey)
- https://openaccess.thecvf.com/content/CVPR2022/papers/Ko_Self-Supervised_Dense_Consistency_Regularization_for_Image-to-Image_Translation_CVPR_2022_paper.pdf
- https://www.semanticscholar.org/paper/bfecb3fe740a0f41b1870a4d5c32bb6291b30d6f (Xiao & Jiang, erişilemedi)
