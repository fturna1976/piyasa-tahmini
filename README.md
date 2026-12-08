# Piyasa Tahmini

Google **TimesFM 3.0** ile Dolar/TL, Euro/TL, gram altın, ons altın, Bitcoin ve BIST 100 için günlük, 120 adıma kadar olasılıklı tahmin. Telefonda ana ekrana eklenebilir.

- `forecast.py` — veriyi çeker (Yahoo; dolar/euro/gram altın/BTC₺ için ParaPusula verisi yedek), TimesFM 3.0 ile tahmin eder, geçmiş testini yapar, `tahmin.json` yazar.
- `.github/workflows/tahmin.yml` — otomatik çalışma şu an kapalı (yalnızca elle: Actions → Günlük tahmin → Run workflow). Açılırsa her gün 18:43'te (İstanbul) çalışır; sonucu `veri` dalına koyar. Bu dal Netlify'da yayın tetiklemez, kredi harcamaz.
- `site/` — Netlify'da yayınlanan tek sayfa. Veriyi açılışta `veri` dalından okur.

Elle çalıştırmak için: Actions → Günlük tahmin → Run workflow.

Kişisel kullanım içindir. TimesFM 3.0 ağırlıkları ticari olmayan lisanslıdır. Yatırım tavsiyesi değildir.
