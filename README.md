# 🌡️ U-Net ile Uydu Görüntülerinden Kentsel Isı Adası Tahmini — Ankara

Uydu indekslerinden (**NDVI · NDBI · Albedo**) yüzey sıcaklığı (**LST, °C**) haritası üreten hafif bir
**U-Net** modeli ve sınıfta canlı gösterilebilen bir **Streamlit** arayüzü. Arayüzde "yeşil alan
artırılırsa Kızılay kaç derece serinler?" sorusu da canlı olarak cevaplanabiliyor.

| Model (test seti, 93 yama) | MAE (°C) | RMSE (°C) | R² | Sıcak bölge IoU |
|---|---:|---:|---:|---:|
| **U-Net (uzamsal bağlam)** | **0.471** | **0.623** | **0.965** | **0.865** |
| Doğrusal regresyon (piksel bazlı) | 0.813 | 1.086 | 0.894 | 0.767 |

Tek bir 128×128 yamanın tahmini CPU'da ~10–15 ms sürüyor (arayüz bunu açılışta ölçüp medyanını her sayfada aynı
şekilde gösterir); eğitim CPU'da ~6.5 dakika (40 epoch) sürüyor.
Model ~1.9 M parametreli. Sıcak bölge eşiği, eğitim setindeki en sıcak %10'luk dilim (≥ 40.8 °C).
Test kümesi arayüzdeki 12 Ankara yerinin tamamını (yoğun kent merkezi dahil) kapsar; yani bu
metrikler en zor bölgeler üzerinde ölçülmüştür.

> ⚠️ Bu sonuçlar **sentetik** Ankara verisi üzerindedir (aşağıya bakın). Gerçek Landsat verisinde
> bulut, atmosfer ve topoğrafya etkileri nedeniyle hatanın daha yüksek olması beklenir.

---

## 🚀 Hızlı başlangıç

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python data/generate_ankara_data.py   # 1) veri (~10 sn)  -> data/ankara_uhi_dataset.npz
python model/train.py                 # 2) eğitim (~6-7 dk CPU)  -> model/ + outputs/
streamlit run app.py                  # 3) arayüz -> http://localhost:8501
```

Eğitilmiş model (`model/unet_ankara_uhi.pt`) depoda hazır olduğundan doğrudan 3. adıma da
geçebilirsiniz. Veri dosyası yoksa uygulama onu ilk açılışta kendisi üretir.

NVIDIA GPU ile eğitmek için CUDA'lı PyTorch'u kurmanız yeterli. `train.py` GPU'yu otomatik kullanır:
`pip install torch --index-url https://download.pytorch.org/whl/cu128`

## 📁 Proje yapısı

```
├── app.py                        Streamlit canlı demo arayüzü
├── data/
│   ├── ankara_places.py          Çevrimdışı yer sözlüğü: 12 yer, ilçe/mahalle, simge yapılar, yollar
│   ├── generate_ankara_data.py   Sentetik Ankara uydu verisi üreticisi (gerçek koordinatlarla)
│   ├── dataset.py                Ortak veri yükleme katmanı (.npz) + PyTorch Dataset
│   └── real_data.py              GeoTIFF -> .npz dönüştürücü (gerçek veri için)
├── ui/
│   └── maps.py                   Sunum haritaları: uydu görünümü + şehir katmanı, ısı haritası
├── model/
│   ├── unet.py                   Hafif U-Net mimarisi
│   ├── train.py                  Eğitim + test değerlendirmesi + grafikler
│   ├── metrics.py                MAE, RMSE, R², IoU
│   ├── predict.py                Model yükleme/tahmin (eğitim ve arayüz ortak kullanır)
│   └── unet_ankara_uhi.pt        Eğitilmiş model
├── outputs/
│   ├── metrics.json              Test metrikleri
│   ├── training_curves.png       Kayıp ve MAE eğrileri
│   ├── sample_prediction.png     Kızılay / AOÇ / Çankaya örnek tahminleri
│   └── pred_vs_true.png          Gerçek-tahmin yoğunluk grafiği
├── .streamlit/config.toml        Arayüz teması
└── requirements.txt
```

## 🖥️ Arayüz (app.py)

Sol menüde 6 sayfa vardır:

| Sayfa | İçerik |
|---|---|
| 🏠 **Ana Sayfa** (açılış) | Proje tanıtımı, 5 metrik kartı (MAE, RMSE, R², IoU, canlı ölçülen tahmin süresi), 12 yerin numaralı olarak işaretli olduğu Ankara sıcaklık haritası, U-Net ve doğrusal model karşılaştırması, "Nasıl çalışır?" |
| 🏙️ **Yoğun Yapılaşma** | Kızılay · Ulus · Bahçelievler / Beşevler · OSTİM / İvedik OSB |
| 🌳 **Yeşil Alan** | AOÇ (Atatürk Orman Çiftliği) · ODTÜ Ormanı · Eymir Gölü · Beytepe Kampüsü |
| 🏘️ **Karma Bölge** | Çankaya (GOP) · Ümitköy / Çayyolu · Batıkent · Eryaman |
| 🎲 **Rastgele Bölge** | ~46 simge yapı çevresinden rastgele bir yama; başlık "İlçe, Mahalle — simge yapı yakını" biçiminde |
| 📤 **Kendi Yamanı Test Et** | `.npy` (3 veya 4 kanal) ya da `.png/.jpg` yükleme; örnek dosyalar arayüzden indirilebilir |

Kategori sayfalarında yer, sol menüdeki alt listeden seçilir. Harita, yol ve yer adları ile tahmin
seçilen yere göre güncellenir. 3 uydu geçiş tarihi (Haziran / Temmuz / Ağustos) seçilebilir. 12 yerin
tamamı **test** karolarındadır, yani model bunları eğitimde hiç görmedi. Rastgele bölgelerde
eğitimde kullanılmayan alanın payı bir rozetle gösterilir. Yer adları API gerektirmeyen, çevrimdışı bir
sözlükten (`data/ankara_places.py`) gelir.

Her bölge sayfası (yüklenen veri dahil) iki sekmeden oluşur:

- **🔍 Bölge Analizi:** iki büyük harita bulunur. Solda yol ağı, bina blokları, park sınırları ve
  yer adlarıyla uydu benzeri bölge görünümü; sağda en sıcak ve en serin noktası otomatik işaretli
  U-Net ısı haritası yer alır. Renk ölçeği sabittir (mavi = serin, kırmızı = sıcak, orta =
  Ankara ortalaması), böylece bölgeler birbiriyle karşılaştırılabilir. Altındaki "Tek Bakışta
  Özet" kartı sonucu sade Türkçe ile anlatır. NDVI, NDBI, gerçek LST ve hata haritası
  "🔬 Teknik Detaylar" bölümündedir. Haritalarda fareyle her pikselin °C değeri okunabilir.
- **🌳 Yeşil Alan Simülasyonu:** kaydırıcı ile yeşil alan %0–50 artırılır. Girdi değiştirilip U-Net'e
  **canlı olarak yeniden verilir**. Büyük "Ortalama −X °C serinleme" vurgusu, yan yana ÖNCE ve
  SONRA ısı haritaları ve doz-yanıt eğrisi gösterilir. Fark haritası teknik detaylardadır. İki strateji karşılaştırılabilir: *homojen* yeşillendirme ve aynı
  bütçenin *en sıcak noktalara öncelikli* dağıtılması.

Yüklenen `.npy` dosyasında 4. kanal (gerçek LST) varsa hata haritası ve metrikler de hesaplanır.
RGB fotoğrafta NDVI/NDBI/Albedo yaklaşık olarak türetilir; sonuç yalnızca gösterim amaçlıdır.

## 🧠 Teknik özet (sunumda anlatmak için)

**1. Problem.** Şehirlerde beton/asfalt güneş ışığını emip ısıyı depolar; bitki örtüsü ise terleme
(evapotranspirasyon) ve gölge ile serinletir. Bu yüzden kent merkezleri çevresinden daha sıcaktır:
**kentsel ısı adası**. Amaç, uydu indekslerinden piksel düzeyinde yüzey sıcaklığı haritası tahmin etmek.

**2. Girdiler (3 kanal, 128×128 yama = 3.84 × 3.84 km, 30 m/piksel).**
- `NDVI = (NIR − Kırmızı) / (NIR + Kırmızı)`: bitki örtüsü yoğunluğu
- `NDBI = (SWIR − NIR) / (SWIR + NIR)`: yapılaşma / geçirimsiz yüzey
- `Albedo`: yüzey yansıtıcılığı (parlak çatı az ısınır, asfalt çok ısınır)

**3. Neden U-Net?** Bir pikselin sıcaklığı yalnızca kendi örtüsüne bağlı değildir; komşuluğu da
etkiler. Örneğin büyük bir parkın kenarındaki sokak daha serindir, yoğun dokunun ortası ise daha
sıcaktır (yanal ısı difüzyonu). U-Net bu bağlamı şöyle öğrenir:
- **Kodlayıcı (encoder):** 4 seviyede çözünürlüğü yarıya indirir (128→8); ~1.5 km ölçekli bağlamı görür.
- **Kod çözücü (decoder):** çözünürlüğü geri büyütür.
- **Skip bağlantıları:** ince ayrıntıyı (yol, park sınırı) doğrudan çıktıya taşır.
Bunun sonucunda U-Net, her pikseli tek başına değerlendiren doğrusal regresyona göre hatayı
**~%42 azaltıyor** (MAE 0.813 → 0.471 °C).

**4. Eğitim.** MSE kaybı, AdamW + OneCycle öğrenme oranı, 40 epoch, batch 16. Veri artırımı olarak
8 yönlü döndürme/çevirme kullanılıyor (ısı fiziği yönden bağımsız olduğu için geçerli). Bölme
**uzamsaldır**: aynı konumun farklı tarihleri aynı kümeye düşer, bu da test sızıntısını önler.
Bölme oranları yaklaşık %63 / %15 / %22 (273 / 66 / 93 yama). Test payı %15'ten büyüktür, çünkü arayüzdeki
12 yerin tamamı zorunlu olarak test kümesindedir.

**5. Metrikler.** MAE/RMSE (°C), R² (açıklanan varyans) ve **IoU**. IoU, ısı adası maskesinin
(LST ≥ 40.8 °C) gerçek ve tahmin arasındaki örtüşmesini ölçer.

**6. Simülasyon.** Bir pikselin `w` oranı yeşil alana dönüştürüldüğünde indeksler doğrusal karışım
ile güncellenir: `NDVI' = NDVI + w·(0.78 − NDVI)`, `NDBI' = NDBI + w·(−0.32 − NDBI)`. Yeni girdi
U-Net'e verilip sıcaklık farkı ölçülür. Bir 30 m pikselin en fazla %60'ı yeşile dönüştürülebilir.
Su yüzeylerine müdahale edilmez.

## 🛰️ Sentetik Ankara verisi nasıl üretiliyor?

`data/generate_ankara_data.py`, 46 × 46 km'lik (1536² piksel, 30 m) bir Ankara sahnesi üretir.
Tüm yerleşimler, parklar, göller ve yollar `data/ankara_places.py` içindeki **gerçek enlem/boylam**
değerlerinden Kızılay merkezli km koordinatlarına çevrilerek yerleştirilir. Sahnede şunlar bulunur:
- ilçe merkezleri: Kızılay, Ulus, Keçiören, Yenimahalle, Batıkent, Etimesgut, Eryaman, Mamak,
  Çankaya, Dikmen, Ümitköy, Oran vb.
- bahçeli konut dokusu: Batıkent, Ümitköy/Çayyolu, Gaziosmanpaşa, Eryaman gibi semtlerde konut alanının
  %20–25'i site bahçesi / avlu ağacıdır (`GARDENS`); yoğun merkezde bu pay ~%5'tir
- yeşil alanlar: AOÇ, ODTÜ Ormanı, Beytepe Kampüsü, Gençlik Parkı, AKM Millet Bahçesi, Güvenpark,
  Anıtkabir, Botanik Parkı, Dikmen Vadisi, Göksu Parkı, Harikalar Diyarı vb.
- Eymir ve Mogan gölleri
- OSTİM, İvedik OSB ve Siteler sanayi bölgeleri (parlak metal çatılar)
- Atatürk Bulvarı, Eskişehir Yolu ve İstanbul Yolu gibi ana arterler ile çevre yolu

- **Doğrusal spektral karışım:** her piksel bitki, beton/asfalt, çıplak bozkır toprağı ve su
  bileşenlerinin karışımıdır. İndeksler bu bileşenlerin ağırlıklı ortalamasıdır.
- **LST** şu bileşenlerden oluşur:
  - bileşen sıcaklıkları (bitki 31, beton 46, toprak 41, su 24 °C)
  - albedo düzeltmesi
  - yanal ısı difüzyonu (Gauss bulanıklaştırma)
  - ~1.5 km ölçekli kentsel ısı birikimi
  - sensör gürültüsü
- **3 tarih:** Haziran, Temmuz ve Ağustos. Tarım alanları ve bozkır yaz boyunca kurur; sulanan
  parklar yeşil kalır.
- Dosya, 3 tarihlik tam haritaları (`maps`, 3×4×1536×1536) ve karo bölmesini (`tile_split`) içerir.
  Yamalar bu haritalardan kesilir: 12×12 karo × 3 tarih = **432 yama**. Arayüzdeki 12 yerin
  kesitine değen tüm karolar zorunlu olarak testtedir (91 eğitim / 22 doğrulama / 31 test karosu).

## 🌍 Gerçek veri bağlama (Google Earth Engine + Landsat-8)

1. [code.earthengine.google.com](https://code.earthengine.google.com) adresinde şu betiği çalıştırın.
   Betik 4 GeoTIFF'i Google Drive'a aktarır:

```javascript
var aoi = ee.Geometry.Rectangle([32.55, 39.80, 33.05, 40.05]);   // Ankara merkez
var img = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
  .filterBounds(aoi).filterDate('2024-06-01', '2024-08-31')
  .filter(ee.Filter.lt('CLOUD_COVER', 10))
  .map(function (im) {                                            // bulut/gölge maskesi + ölçekleme
    var qa = im.select('QA_PIXEL');
    var m = qa.bitwiseAnd(1 << 3).eq(0).and(qa.bitwiseAnd(1 << 4).eq(0));
    var sr = im.select('SR_B.').multiply(0.0000275).add(-0.2);
    var lst = im.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).rename('LST');
    return sr.addBands(lst).updateMask(m);
  }).median().clip(aoi);
var ndvi = img.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI');
var ndbi = img.normalizedDifference(['SR_B6', 'SR_B5']).rename('NDBI');
var albedo = img.expression('0.356*B2 + 0.130*B4 + 0.373*B5 + 0.085*B6 + 0.072*B7 - 0.0018', {
  B2: img.select('SR_B2'), B4: img.select('SR_B4'), B5: img.select('SR_B5'),
  B6: img.select('SR_B6'), B7: img.select('SR_B7')}).rename('Albedo');   // Liang (2001)
[['ndvi', ndvi], ['ndbi', ndbi], ['albedo', albedo], ['lst', img.select('LST')]].forEach(function (p) {
  Export.image.toDrive({image: p[1].toFloat(), description: p[0], region: aoi,
                        scale: 30, crs: 'EPSG:32636', maxPixels: 1e9});
});
```

2. İndirdiğiniz dosyaları dönüştürüp eğitin:

```bash
pip install rasterio
python data/real_data.py --ndvi ndvi.tif --ndbi ndbi.tif --albedo albedo.tif --lst lst.tif --out data/ankara_real.npz
python model/train.py --data data/ankara_real.npz --epochs 40
```

Gerçek veriyle eğitilen modelin dosyası (`model/unet_ankara_uhi.pt`) arayüzde doğrudan kullanılır.
Arayüzün harita sayfaları (Ana Sayfa, 12 yer, Rastgele Bölge) sentetik sahnenin tam haritasına
(`maps`) dayandığı için gerçek GeoTIFF'lerle en kolay yol, kendi kestiğiniz yamaları
**📤 Kendi Yamanı Test Et** sayfasına `.npy` olarak yüklemektir.

## ☁️ Canlıya alma

**Streamlit Community Cloud (önerilen, ücretsiz):**
1. Projeyi GitHub'a gönderin. `data/*.npz` git'e girmez; model dosyası (~8 MB) girer.
2. [share.streamlit.io](https://share.streamlit.io) → **Create app** → depoyu seçin, *Main file path*:
   `app.py`. *Advanced settings* altında Python 3.12 seçin.
3. **Deploy.** İlk açılış birkaç dakika sürer (paket kurulumu + ~10 sn veri üretimi). Sonunda
   `https://<ad>.streamlit.app` adresinde tek bir link elde edersiniz.

**Render:**
1. New → **Web Service** → GitHub deposunu bağlayın.
2. Build command: `pip install -r requirements.txt`
3. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Ücretsiz katmanda RAM 512 MB'tır ve torch ile sınırda kalabilir; sorun yaşarsanız *Starter*
   planını seçin.
