# OcuSense — Dry Eye Disease & OSDI Clinical Risk Assessment

Aplikasi web responsif (*desktop* & *mobile*) untuk simulasi skrining risiko **Dry Eye Disease (DED)** berbasis kuesioner **OSDI** dan parameter gaya hidup/demografis (**Usia, Domisili, IMT, Screen Time, Durasi Tidur**) yang berjalan 100% di sisi klien (*static HTML/JS*) pada **GitHub Pages**.

- **Live App (GitHub Pages):** https://anaconduck.github.io/eye-app/

## Fitur Utama

1. **Usia & Domisili (Input Langsung)** — Input angka usia (tahun) dan ketik langsung kota/kabupaten domisili.
2. **Indeks Massa Tubuh / IMT (`kg/m²`)** — Input angka IMT langsung jika sudah tahu, pilih kategori, atau hitung otomatis dari **Kalkulator BB & TB**.
3. **Screen Time & Durasi Tidur** — Evaluasi durasi paparan layar digital dan kecukupan tidur harian.
4. **Kuesioner OSDI 12 Pertanyaan Terintegrasi** — Menghitung skor OSDI (`0–100`) untuk menentukan cutoff klinis **Skor OSDI ≥ 13 atau < 13**, lalu kembali ke form utama untuk memprediksi risiko Dry Eye.

## Menjalankan Secara Lokal

- Buka langsung `index.html` di *browser*, atau jalankan server lokal ringan:
  ```bash
  python serve_web.py
  ```
