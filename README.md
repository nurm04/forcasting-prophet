# EggForecast — Revisi Evaluasi Prophet

Dashboard Streamlit untuk peramalan harga telur di Blitar menggunakan Facebook/Meta Prophet.

## Apa yang direvisi

1. Evaluasi model menggunakan **holdout kronologis 12 bulan terakhir**.
   - Untuk data Januari 2018–Desember 2025: training Januari 2018–Desember 2024 (84 observasi).
   - Testing Januari–Desember 2025 (12 observasi).
2. Prophet untuk evaluasi hanya dilatih dengan data training, kemudian memprediksi 12 bulan testing.
3. MAPE, MAE, MSE, RMSE, dan R² dihitung dari prediksi testing, bukan dari fitted values pada data training.
4. Model pembanding manual disamakan dengan workbook Excel: tren linear `g(t) = a + bt` ditambah rata-rata residual untuk bulan yang sama.
5. Setelah evaluasi, Prophet dilatih ulang menggunakan seluruh data 2018–2025 untuk meramalkan Januari–Desember 2026 (horizon default 12 bulan).
6. Dashboard mempertahankan desain dan empat tab utama: Grafik Peramalan, Komponen Model, Tabel & Export Data, dan Perbandingan Model.
7. Export Excel berisi tiga sheet: forecast, rincian evaluasi testing, dan ringkasan metrik.

## Cara menjalankan di Windows / VS Code

1. Ekstrak ZIP ini ke folder kerja.
2. Buka folder tersebut di VS Code.
3. Buka Terminal di VS Code.
4. Buat virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

5. Instal semua library:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

6. Jalankan dashboard:

   ```powershell
   streamlit run app.py
   ```

7. Browser akan membuka dashboard Streamlit. Jika tidak terbuka otomatis, salin alamat lokal yang muncul di terminal (biasanya `http://localhost:8501`).

## File dalam folder

- `app.py`: kode dashboard yang telah direvisi.
- `Data Harga Telur Di Blitar 2018-2025.xlsx`: dataset default.
- `requirements.txt`: daftar library Python.
- `.streamlit/config.toml`: konfigurasi tema Streamlit.
- `Perhitungan_Manual_Prophet_dan_MAPE.xlsx`: workbook pendamping untuk mempelajari pendekatan manual.

## Cara kerja evaluasi

- Data diurutkan berdasarkan tanggal dan diperiksa agar tidak ada bulan duplikat atau bulan yang hilang.
- Dua belas observasi terakhir dijadikan data testing.
- Prophet dilatih hanya pada data sebelum periode testing.
- Prediksi testing dibandingkan dengan nilai aktual testing untuk menghitung metrik.
- Model final dilatih ulang menggunakan seluruh observasi dan digunakan untuk membuat forecast ke depan.

Rumus MAPE:

`MAPE = mean(abs((aktual - prediksi) / aktual)) × 100%`

Jika data aktual sama dengan nol, observasi tersebut tidak dimasukkan ke penyebut MAPE karena pembagian dengan nol tidak terdefinisi.

## Catatan metodologi

- **Prophet di dashboard adalah Prophet asli** dari library Python `prophet`.
- Workbook manual adalah pendekatan aditif untuk pembelajaran: regresi linear sebagai tren dan rata-rata residual per bulan sebagai komponen musiman. Workbook tersebut bukan implementasi algoritma Prophet secara persis.
- MAPE 5,53% pada workbook manual adalah hasil evaluasi pendekatan manual pada 12 bulan tahun 2025. MAPE Prophet akan dihitung saat dashboard dijalankan dan dapat berubah mengikuti parameter Prophet yang dipilih.
- Grafik forecast menampilkan fitted values dari model final yang dilatih dengan seluruh data ditambah forecast masa depan. Nilai MAPE di tab Perbandingan Model tetap berasal dari evaluasi holdout, bukan dari fitted values tersebut.
- Satuan harga mengikuti angka pada dataset; file sumber tidak mencantumkan satuan secara eksplisit.

## Parameter default dashboard

- Horizon forecast: 12 bulan.
- Changepoint prior scale: 0,05.
- Yearly Fourier order: 5.
- Seasonality mode: additive.
- Interval prediksi: 80%.
