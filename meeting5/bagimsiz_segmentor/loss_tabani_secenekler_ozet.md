# Loss tabanı seçenekleri — n=30 val, 8×8 ızgara, BCE+Dice low-res

GT-RGB sütunu = mükemmel renklendirmede loss (taban). gri = hiç renklendirmeme. İdeal: GT'de ≈0, gri'de yüksek.

| seçenek | görüntü | loss |
|---|---|---|
| A  yumuşak hedef, kendisiyle (entropi tabanı) | LoRA@gri vs LoRA@gri | 0.2011 |
| A' sert hedef, kendisiyle | LoRA@gri vs LoRA@gri | 0.1343 |
| B  mevcut: yumuşak | hedef LoRA@gri, ölçen orijinal | GT-RGB | 0.4602 |
| B  mevcut: yumuşak | hedef LoRA@gri, ölçen orijinal | gri | 0.4491 |
| B' mevcut, sert hedef | GT-RGB | 0.4300 |
| B' mevcut, sert hedef | gri | 0.4244 |
| C  iki uçta LoRA, yumuşak | GT-RGB | 0.2892 |
| C  iki uçta LoRA, yumuşak | gri | 0.2011 |
| C' iki uçta LoRA, sert hedef | GT-RGB | 0.2271 |
| C' iki uçta LoRA, sert hedef | gri | 0.1343 |
| D  iki uçta orijinal, yumuşak | GT-RGB | 0.5430 |
| D  iki uçta orijinal, yumuşak | gri | 0.4806 |
| D' iki uçta orijinal, sert hedef | GT-RGB | 0.3726 |
| D' iki uçta orijinal, sert hedef | gri | 0.3213 |
| E  hedef orijinal@GT-RGB (pseudo-GT), yumuşak | gri | 0.5254 |
| E' hedef orijinal@GT-RGB (pseudo-GT), sert | gri | 0.3814 |
