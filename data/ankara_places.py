"""
Ankara çevrimdışı konum sözlüğü (API / internet gerektirmez).

Tüm konumlar gerçek enlem/boylam (WGS84, yaklaşık) olarak tutulur ve Kızılay merkezli
yerel km koordinatına çevrilir:  x = doğu (km),  y = kuzey (km).

İçerik:
  PLACES      : arayüzdeki 12 hazır yer (3 kategori x 4)
  MAHALLELER  : ters konum bulma (ilçe + mahalle) için ~55 mahalle merkezi
  POIS        : en yakın referans nokta (AVM, üniversite, hastane, meydan, park ...)
  + sentetik şehir geometrisi: ilçe yoğunluk merkezleri, parklar, göller, sanayi, yollar
"""
from __future__ import annotations

import math

REF_LATLON = (39.9208, 32.8541)          # Kızılay Meydanı
KM_PER_DEG_LAT = 111.0
KM_PER_DEG_LON = 111.32 * math.cos(math.radians(REF_LATLON[0]))   # ≈ 85.3


def ll2km(lat: float, lon: float) -> tuple[float, float]:
    return ((lon - REF_LATLON[1]) * KM_PER_DEG_LON, (lat - REF_LATLON[0]) * KM_PER_DEG_LAT)


def km2ll(x: float, y: float) -> tuple[float, float]:
    return (REF_LATLON[0] + y / KM_PER_DEG_LAT, REF_LATLON[1] + x / KM_PER_DEG_LON)


# --------------------------------------------------------------------------- #
# 12 hazır yer
# --------------------------------------------------------------------------- #
CATEGORIES = {
    "dense": "🏙️ Yoğun Yapılaşma",
    "green": "🌳 Yeşil Alan",
    "mixed": "🏘️ Karma Bölge",
}
_PLACES = [  # (anahtar, kategori, ad, kesit merkezi enlem, boylam, kısa açıklama)
    # Kesit merkezleri, komşu yerlerin 3.84 km'lik kesitleri birbirini en az örtecek şekilde seçildi.
    ("kizilay", "dense", "Kızılay", 39.9180, 32.8541, "Kent merkezi; beton, asfalt ve yoğun trafik"),
    ("ulus", "dense", "Ulus", 39.9460, 32.8560, "Tarihi çarşı ve eski kent dokusu"),
    ("bahcelievler", "dense", "Bahçelievler / Beşevler", 39.9265, 32.8150, "Yoğun konut ve 7. Cadde ticaret aksı"),
    ("ostim", "dense", "OSTİM / İvedik OSB", 39.9810, 32.7560, "Organize sanayi: geniş metal çatılı fabrikalar"),
    ("aoc", "green", "AOÇ (Atatürk Orman Çiftliği)", 39.9480, 32.7780, "Kentin batısındaki dev yeşil alan ve tarlalar"),
    ("odtu", "green", "ODTÜ Ormanı", 39.8620, 32.8000, "ODTÜ'nün ağaçlandırma ile oluşturduğu geniş orman kuşağı"),
    ("eymir", "green", "Eymir Gölü", 39.8290, 32.8330, "Gölbaşı'ndaki doğal göl ve kıyı şeridi; su en serin yüzeydir"),
    ("beytepe", "green", "Beytepe Kampüsü", 39.8660, 32.7350, "Hacettepe Üniversitesi'nin ağaçlık kampüsü ve açık alanları"),
    ("cankaya", "mixed", "Çankaya (GOP)", 39.8880, 32.8700, "Gaziosmanpaşa – Çankaya: bahçeli konutlar, elçilikler, parklar"),
    ("umitkoy", "mixed", "Ümitköy / Çayyolu", 39.8850, 32.6930, "Site içi bahçeli toplu konutlar ve geniş yeşil aralıklar"),
    ("batikent", "mixed", "Batıkent", 39.9640, 32.7120, "Planlı toplu konut ve site içi yeşil alanlar"),
    ("eryaman", "mixed", "Eryaman", 39.9760, 32.6400, "Etimesgut'ta yeni konut alanları, Göksu Parkı ve Harikalar Diyarı"),
]
# Yere özel sunum notu (arayüzde bilgi kutusu olarak gösterilir)
NOTES = {
    "ulus": "🌳 <b>Gençlik Parkı</b> bu haritada belirgin bir serin leke olarak görünür; ancak çevresi beton olduğu "
            "için bölge ortalaması neredeyse değişmez. Küçük kent parklarının serinletici etkisi yerel kalır — "
            "ısı adasını bölge ölçeğinde azaltmak için yeşil alanın büyük ve bağlantılı olması gerekir.",
}
# Yerin kendi haritasında mutlaka etiketlenecek adlar (mahalle / park / referans nokta adlarıyla aynı yazım)
MUST_LABELS = {
    "kizilay": ["Kızılay"], "ulus": ["Ulus", "Gençlik Parkı"], "bahcelievler": ["Bahçelievler", "Beşevler"],
    "ostim": ["OSTİM OSB", "İvedik OSB"], "aoc": ["AOÇ"], "odtu": ["ODTÜ Ormanı"], "eymir": ["Eymir Gölü"],
    "beytepe": ["Beytepe Kampüsü"], "cankaya": ["Gaziosmanpaşa", "Çankaya Köşkü"], "umitkoy": ["Ümitköy", "Çayyolu"],
    "batikent": ["Batıkent"], "eryaman": ["Eryaman", "Göksu Parkı"],
}
# Kesit boyutu (piksel, 30 m): varsayılan 128 = 3.84 km.
_SIZE: dict[str, int] = {}
PLACES = [dict(key=k, category=cat, name=n, lat=la, lon=lo, desc=d, xy=ll2km(la, lo), size=_SIZE.get(k, 128),
               note=NOTES.get(k, ""), must=MUST_LABELS.get(k, []))
          for k, cat, n, la, lo, d in _PLACES]

# --------------------------------------------------------------------------- #
# Ters konum: mahalleler (ilçe, mahalle, enlem, boylam)
# --------------------------------------------------------------------------- #
_MAHALLELER = [
    ("Çankaya", "Kızılay", 39.9208, 32.8541), ("Çankaya", "Kavaklıdere", 39.9050, 32.8620),
    ("Çankaya", "Bahçelievler", 39.9220, 32.8230), ("Çankaya", "Emek", 39.9130, 32.8150),
    ("Çankaya", "Balgat", 39.9000, 32.8220), ("Çankaya", "Söğütözü", 39.9100, 32.8060),
    ("Çankaya", "Çukurambar", 39.9030, 32.8120), ("Çankaya", "Dikmen", 39.8800, 32.8400),
    ("Çankaya", "Ayrancı", 39.8980, 32.8520), ("Çankaya", "Gaziosmanpaşa", 39.8920, 32.8720),
    ("Çankaya", "Esat", 39.9080, 32.8720), ("Çankaya", "Oran", 39.8570, 32.8480),
    ("Çankaya", "Ümitköy", 39.8920, 32.6980), ("Çankaya", "Çayyolu", 39.8780, 32.6830),
    ("Çankaya", "Yaşamkent", 39.8600, 32.6600), ("Çankaya", "Mustafa Kemal", 39.9050, 32.7650),
    ("Çankaya", "Üniversiteler (ODTÜ)", 39.8930, 32.7820), ("Çankaya", "Bilkent", 39.8680, 32.7480),
    ("Çankaya", "Beytepe", 39.8660, 32.7350), ("Çankaya", "ODTÜ Ormanı", 39.8620, 32.8000), ("Çankaya", "Maltepe", 39.9280, 32.8380),
    ("Çankaya", "Sıhhiye", 39.9320, 32.8560), ("Çankaya", "Cebeci", 39.9300, 32.8780),
    ("Çankaya", "Yıldızevler", 39.8750, 32.8580), ("Çankaya", "Beşevler", 39.9300, 32.8230),
    ("Altındağ", "Ulus", 39.9410, 32.8550), ("Altındağ", "Hamamönü", 39.9350, 32.8660),
    ("Altındağ", "Siteler", 39.9550, 32.9050), ("Altındağ", "Aydınlıkevler", 39.9550, 32.8800),
    ("Altındağ", "Solfasol", 39.9500, 32.8650),
    ("Yenimahalle", "Beştepe", 39.9320, 32.8020), ("Yenimahalle", "Demetevler", 39.9650, 32.7900),
    ("Yenimahalle", "Batıkent", 39.9680, 32.7280), ("Yenimahalle", "Ostim", 39.9720, 32.7550),
    ("Yenimahalle", "İvedik", 39.9900, 32.7400), ("Yenimahalle", "Şentepe", 39.9880, 32.8000),
    ("Yenimahalle", "Yenimahalle Merkez", 39.9680, 32.8120), ("Yenimahalle", "Gazi", 39.9400, 32.8150),
    ("Yenimahalle", "Karşıyaka", 39.9560, 32.8400), ("Yenimahalle", "AOÇ", 39.9480, 32.7830),
    ("Keçiören", "Etlik", 39.9620, 32.8380), ("Keçiören", "Keçiören Merkez", 39.9820, 32.8650),
    ("Keçiören", "Kalaba", 39.9720, 32.8600), ("Keçiören", "Bağlum", 40.0200, 32.8800),
    ("Mamak", "Abidinpaşa", 39.9270, 32.9050), ("Mamak", "Mamak Merkez", 39.9300, 32.9250),
    ("Mamak", "Tuzluçayır", 39.9450, 32.9200), ("Mamak", "Kayaş", 39.9150, 32.9650),
    ("Etimesgut", "Etimesgut Merkez", 39.9480, 32.6720), ("Etimesgut", "Eryaman", 39.9760, 32.6400),
    ("Etimesgut", "Elvankent", 39.9550, 32.6100), ("Etimesgut", "Bağlıca", 39.9100, 32.6250),
    ("Sincan", "Sincan Merkez", 39.9680, 32.5800),
    ("Gölbaşı", "Gölbaşı Merkez", 39.7900, 32.8050), ("Gölbaşı", "İncek", 39.8300, 32.7300),
    ("Gölbaşı", "Eymir", 39.8300, 32.8300), ("Pursaklar", "Pursaklar Merkez", 40.0350, 32.9000),
]
MAHALLELER = [dict(ilce=i, mahalle=m, xy=ll2km(la, lo)) for i, m, la, lo in _MAHALLELER]

# --------------------------------------------------------------------------- #
# Referans noktalar (POI)
# --------------------------------------------------------------------------- #
_POIS = [
    ("Armada AVM", 39.9113, 32.8105), ("Kızılay Meydanı", 39.9208, 32.8541), ("Güvenpark", 39.9197, 32.8518),
    ("TBMM", 39.9115, 32.8510), ("Anıtkabir", 39.9251, 32.8369),
    ("Cumhurbaşkanlığı Külliyesi", 39.9310, 32.7990), ("Ulus Meydanı", 39.9410, 32.8545),
    ("Ankara Kalesi", 39.9410, 32.8645), ("Ankara Garı", 39.9365, 32.8440), ("Gençlik Parkı", 39.9378, 32.8505),
    ("AKM Millet Bahçesi", 39.9470, 32.8400),
    ("Gazi Üniversitesi", 39.9370, 32.8220), ("Hacettepe Üniversitesi (Sıhhiye)", 39.9325, 32.8640),
    ("Kocatepe Camii", 39.9165, 32.8600), ("Kuğulu Park", 39.9030, 32.8610), ("Atakule", 39.8865, 32.8560),
    ("Botanik Parkı", 39.8930, 32.8570), ("ODTÜ", 39.8920, 32.7845), ("Bilkent Üniversitesi", 39.8690, 32.7485),
    ("Ankara Bilkent Şehir Hastanesi", 39.9130, 32.7650), ("Ankamall AVM", 39.9510, 32.8320),
    ("Etlik Şehir Hastanesi", 39.9750, 32.8330), ("Estergon Kalesi", 39.9790, 32.8680),
    ("AOÇ", 39.9480, 32.7830), ("OSTİM OSB", 39.9720, 32.7550), ("İvedik OSB", 39.9900, 32.7400),
    ("Batıkent Metro İstasyonu", 39.9680, 32.7280), ("Göksu Parkı", 39.9780, 32.6450),
    ("Harikalar Diyarı", 39.9650, 32.6300), ("Etimesgut Belediyesi", 39.9480, 32.6720),
    ("Sincan Belediyesi", 39.9680, 32.5800), ("Gordion AVM", 39.8960, 32.6900),
    ("Panora AVM", 39.8505, 32.8320), ("Eymir Gölü", 39.8280, 32.8320), ("Mogan Gölü", 39.7750, 32.7900),
    ("Mamak Belediyesi", 39.9300, 32.9250), ("Kurtuluş Parkı", 39.9270, 32.8730),
    ("Dikmen Vadisi", 39.8850, 32.8450), ("Seğmenler Parkı", 39.8890, 32.8620),
    ("7. Cadde (Bahçelievler)", 39.9230, 32.8210), ("Gölbaşı Belediyesi", 39.7900, 32.8050),
    ("Hamamönü", 39.9350, 32.8660), ("CerModern", 39.9330, 32.8480), ("Kentpark AVM", 39.9070, 32.7600),
    ("Siteler Mobilya Sanayi", 39.9550, 32.9050), ("Beytepe Kampüsü (Hacettepe)", 39.8660, 32.7350),
    ("ODTÜ Ormanı", 39.8620, 32.8000), ("Söğütözü", 39.9100, 32.8060), ("Çukurambar", 39.9030, 32.8120),
    ("Çankaya Köşkü", 39.8880, 32.8700),
]
POIS = [dict(name=n, xy=ll2km(la, lo)) for n, la, lo in _POIS]


def reverse_geocode(x: float, y: float, poi_radius_km: float = 2.5) -> dict:
    """km koordinatı -> ilçe, mahalle, en yakın referans nokta."""
    d = lambda p: math.hypot(p["xy"][0] - x, p["xy"][1] - y)
    mh = min(MAHALLELER, key=d)
    poi = min(POIS, key=d)
    out = {"ilce": mh["ilce"], "mahalle": mh["mahalle"], "mahalle_km": d(mh),
           "poi": poi["name"] if d(poi) <= poi_radius_km else None, "poi_km": d(poi)}
    return out


def describe_location(x: float, y: float) -> str:
    """'Çankaya, Söğütözü — Armada AVM yakını' biçiminde okunur konum."""
    g = reverse_geocode(x, y)
    if g["mahalle_km"] > 3.5:
        head = f"{g['ilce']} — kırsal / açık alan"
    else:
        head = f"{g['ilce']}, {g['mahalle']}"
    return f"{head} — {g['poi']} yakını" if g["poi"] else head


# --------------------------------------------------------------------------- #
# Sentetik şehir geometrisi (enlem/boylam)
# --------------------------------------------------------------------------- #
# Yapılaşma yoğunluğu merkezleri: (ad, enlem, boylam, ağırlık, yayılım km)
URBAN_CENTERS = [
    ("Kızılay", 39.9208, 32.8541, 1.00, 2.6), ("Ulus", 39.9410, 32.8545, 0.95, 1.9),
    ("Sıhhiye-Cebeci", 39.9300, 32.8750, 0.90, 1.9), ("Bahçelievler", 39.9220, 32.8230, 0.92, 1.8),
    ("Emek-Beşevler", 39.9200, 32.8100, 0.80, 1.8), ("Kavaklıdere-GOP", 39.8980, 32.8650, 0.80, 2.0),
    ("Balgat-Çukurambar", 39.9020, 32.8130, 0.82, 1.9), ("Söğütözü", 39.9100, 32.8040, 0.75, 1.4),
    ("Dikmen", 39.8780, 32.8320, 0.60, 2.0), ("Keçiören", 39.9800, 32.8650, 0.90, 3.0),
    ("Etlik", 39.9620, 32.8380, 0.85, 1.9), ("Altındağ", 39.9450, 32.8850, 0.80, 2.0),
    ("Mamak", 39.9300, 32.9200, 0.80, 2.8), ("Demetevler", 39.9650, 32.7950, 0.85, 2.3),
    ("Şentepe", 39.9850, 32.8000, 0.70, 1.9), ("Batıkent", 39.9680, 32.7280, 0.82, 2.6),
    ("Etimesgut", 39.9480, 32.6720, 0.75, 2.8), ("Eryaman", 39.9750, 32.6380, 0.78, 2.3),
    ("Sincan", 39.9680, 32.5800, 0.75, 2.8), ("Ümitköy-Çayyolu", 39.8850, 32.6930, 0.60, 2.8),
    ("Gölbaşı", 39.7900, 32.8050, 0.50, 2.0), ("Oran", 39.8540, 32.8420, 0.65, 1.3), ("Pursaklar", 40.0350, 32.9000, 0.60, 2.0),
]
# Sanayi bölgeleri (parlak metal çatılar): (ad, enlem, boylam, sx, sy)
INDUSTRY = [("OSTİM", 39.9720, 32.7550, 1.3, 0.8), ("İvedik OSB", 39.9900, 32.7400, 1.4, 0.9),
            ("Siteler", 39.9550, 32.9050, 0.8, 0.6)]
# Yeşil alanlar: (ad, enlem, boylam, sx km, sy km, açı°, şiddet)
PARKS = [
    ("Gençlik Parkı", 39.9378, 32.8505, 0.36, 0.25, 0, 0.95),
    ("Güvenpark", 39.9197, 32.8518, 0.17, 0.12, 0, 0.85),
    ("AKM Millet Bahçesi", 39.9470, 32.8400, 0.70, 0.33, 20, 0.85),
    ("Anıtkabir", 39.9251, 32.8369, 0.42, 0.36, 20, 0.80),
    ("AOÇ", 39.9480, 32.7830, 2.3, 1.35, 12, 0.85),
    ("Kurtuluş Parkı", 39.9270, 32.8730, 0.20, 0.14, 0, 0.80),
    ("Kuğulu Park", 39.9030, 32.8610, 0.13, 0.12, 0, 0.75),
    ("Botanik Parkı", 39.8930, 32.8570, 0.36, 0.28, 0, 0.80),
    ("Seğmenler Parkı", 39.8890, 32.8620, 0.24, 0.16, 0, 0.75),
    ("ODTÜ Ormanı", 39.8620, 32.8000, 3.3, 1.6, -60, 0.85),
    ("Harikalar Diyarı", 39.9650, 32.6300, 0.75, 0.55, 0, 0.85),
    ("Göksu Parkı", 39.9780, 32.6450, 0.50, 0.38, 0, 0.85),
    ("Mamak Kent Ormanı", 39.9050, 32.9350, 0.90, 0.50, 30, 0.55),
    ("Beytepe Kampüsü", 39.8660, 32.7350, 1.4, 1.0, 0, 0.85),
]
# Bahçeli / site içi yeşil konut dokusu: (ad, enlem, boylam, yayılım km, ağaç payı)
# Ağaç payı: o semtte konut alanının yaklaşık ne kadarının ağaç / çim olduğu (avlu, site bahçesi, sokak ağacı).
GARDENS = [
    ("Batıkent", 39.9650, 32.7150, 2.2, 0.30), ("Ümitköy-Çayyolu", 39.8850, 32.6930, 2.8, 0.25),
    ("Yaşamkent", 39.8620, 32.6600, 1.8, 0.20), ("Gaziosmanpaşa-Çankaya", 39.8880, 32.8700, 1.7, 0.28),
    ("Eryaman", 39.9750, 32.6380, 2.0, 0.21), ("Oran", 39.8540, 32.8420, 1.2, 0.20),
    ("Bilkent", 39.8700, 32.7500, 1.2, 0.20),
]
# Doğrusal yeşil koridorlar: (ad, (enlem, boylam), (enlem, boylam), yarı genişlik km, şiddet)
CORRIDORS = [("Dikmen Vadisi", (39.9010, 32.8525), (39.8660, 32.8370), 0.28, 0.80)]
# Göller: (ad, enlem, boylam, sx, sy, açı°)
WATER = [("Eymir Gölü", 39.8280, 32.8320, 1.75, 0.40, -62), ("Mogan Gölü", 39.7750, 32.7900, 2.4, 0.85, -40)]
# Ana yollar (çoklu çizgi, enlem/boylam)
ROADS = [
    ("Atatürk Bulvarı", [(39.9410, 32.8545), (39.9310, 32.8550), (39.9208, 32.8541), (39.9050, 32.8600),
                         (39.8870, 32.8620)]),
    ("Gazi Mustafa Kemal Blv.", [(39.9208, 32.8541), (39.9260, 32.8350), (39.9340, 32.8250), (39.9400, 32.8050)]),
    ("Eskişehir Yolu", [(39.9208, 32.8541), (39.9120, 32.8320), (39.9080, 32.8080), (39.9000, 32.7750),
                        (39.8850, 32.7450), (39.8800, 32.7000), (39.8600, 32.6000)]),
    ("İstanbul Yolu", [(39.9430, 32.8520), (39.9520, 32.8350), (39.9570, 32.8000), (39.9550, 32.7400),
                       (39.9500, 32.6720), (39.9550, 32.5700)]),
    ("Fatih Sultan Mehmet Blv.", [(39.9520, 32.8350), (39.9620, 32.7900), (39.9680, 32.7550),
                                  (39.9720, 32.7200), (39.9800, 32.6400), (39.9750, 32.5800)]),
    ("Konya Yolu", [(39.9120, 32.8400), (39.8950, 32.8250), (39.8600, 32.8180), (39.7900, 32.8050),
                    (39.7000, 32.8000)]),
    ("Samsun Yolu", [(39.9350, 32.8700), (39.9320, 32.9100), (39.9350, 32.9500), (39.9500, 33.1000)]),
    ("Kızlarpınarı Cad.", [(39.9450, 32.8560), (39.9750, 32.8650), (40.0200, 32.8750), (40.1000, 32.9000)]),
    ("Mevlana Blv.", [(39.8900, 32.8150), (39.9050, 32.8100), (39.9150, 32.8050), (39.9350, 32.8020),
                      (39.9550, 32.8000)]),
]
RING = {"name": "Çevre Yolu", "center": ll2km(39.9250, 32.8000), "rx": 13.5, "ry": 11.0}
