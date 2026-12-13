# Grayscale SAM'i gerçekten ne kadar bozuyor? — Metrikler

Soru 1a'nın cevabı üç katmanlı:

1. **Ne kadar bozuyor (sayı):** 1000 val görüntüsü (7.861 bölge), 4 metrik —
   mIoU 0.818 → 0.762 (hata payı %18 → %24, göreli %29 artış), mDice 0.866 → 0.822
   (~%5), Boundary mIoU 0.790 → 0.730 (~%8), AP@[.50:.95] 0.689 → 0.588 (~%15).
   Yani "biraz bozuyor" değil: metrik sertleştikçe kayıp büyüyor; AP'nin en çok
   düşmesi, maskeyle birlikte SAM'in güven skorlarının da bozulduğunu gösteriyor.
2. **Nerede bozuyor (dağılım):** kayıp ortalamaya yayılmıyor — tipik görüntüde
   RGB ≈ gri; hasar kuyrukta, azınlık bölgedeki çöküşlerden geliyor
   (görsel kanıtlar `soru1b_gorseller/`).
3. **Ne tipte bozuyor (nitel):** renk ipucu olmadan ayrışmayan bölgeler
   (gri koyun, çit gibi). "SAM gride bozuluyor" iddiası böylece mekanizmasıyla
   açıklanıyor.

LoRA (ep7) bu açığın **%70-75'ini dört metrikte de** kapatıyor; ep20 sadece
+0.002 önde (gürültü) → resmî checkpoint ep7.

Protokol: SAM makalesinin 1-click mIoU ölçümünün uyarlaması — görüntü başına K=8
bölge, bölge içinden sabit seed'li 1 nokta prompt'u; üç konfigürasyonda (RGB / gri /
gri+LoRA) birebir aynı bölge/nokta çiftleri.

## Görseller

**Modalite açığı grafiği** (`modalite_acigi_grafigi.png`): 4 metrikte RGB / gri /
gri+LoRA barları yan yana — kırmızı etiket grinin verdiği kaybı (%5 → %15, metrik
sertleştikçe büyür), mavi etiket LoRA'nın geri kazanımını (%70-75) gösterir.
Sorunun tek bakışlık cevabı: bozulma ne kadar, ne kadarı geri alınıyor.

**Çok-metrik epoch eğrileri** (`coklu_metrik_epoch_egrileri.png`): 2×2 panelde her
metriğin LoRA eğitimi boyunca (ep1–20) seyri; RGB ve gri referansları yatay çizgi.
Dört metrikte de eğri ep5–7'de platoya oturuyor, sonrası gürültü → "eğitim yeterli
mi, devam etmeli mi" sorusunun cevabı: ep7 yeterli, daha uzun eğitim gereksiz.
he