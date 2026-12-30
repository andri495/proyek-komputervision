# Sistem Puzzle Interaktif Berbasis Kamera (Computer Vision)

Aplikasi Python berbasis **OpenCV** dan **MediaPipe** yang memungkinkan pengguna mengambil foto secara langsung melalui webcam/kamera laptop, memotongnya menjadi kepingan puzzle secara otomatis, lalu menyusunnya kembali menggunakan **Hand Gesture (gerakan cubit/pinch)** maupun **Mouse Drag-and-Drop**.

## Fitur Utama
- **Pengambilan Foto Langsung (Webcam)**: Pratinjau kamera real-time dengan panduan bingkai persegi, opsi hitung mundur 3 detik (`SPACE`), atau tangkap instan (`C`). Foto otomatis tersimpan di folder `captured_photos/`.
- **Kontrol Ganda (Computer Vision + Mouse)**:
  - **Hand Gesture (MediaPipe HandLandmarker)**: Arahkan kursor dengan jari telunjuk & ibu jari, lalu **cubit (pinch)** untuk mengambil dan menggeser kepingan puzzle tanpa menyentuh layar/mouse.
  - **Mouse Drag-and-Drop**: Klik dan seret kepingan puzzle secara presisi.
- **Tingkat Kesulitan**:
  - `1`: Mudah (`3x3` = 9 kepingan)
  - `2`: Sedang (`4x4` = 16 kepingan)
  - `3`: Sulit (`5x5` = 25 kepingan)
- **Snap-to-Grid & HUD**: Kepingan otomatis terkunci saat didekatkan ke posisi yang benar, dilengkapi timer, penghitung gerakan, bayangan referensi (`G`), dan tampilan kamera Picture-in-Picture (PiP).

## Struktur Proyek
- `main.py` — Entry point aplikasi dan loop utama.
- `src/config.py` — Konfigurasi tata letak, warna, tingkat kesulitan, dan parameter CV.
- `src/camera.py` — Pengelolaan webcam (`CameraManager`) dan penyimpanan foto.
- `src/hand_tracker.py` — Deteksi landmark tangan dan gesture cubit (`HandTracker`).
- `src/puzzle_engine.py` — Pemotongan gambar, pengacakan, drag-and-drop, dan logika snap (`PuzzleEngine`).
- `src/ui_renderer.py` — Rendering antarmuka untuk mode kamera, bermain, dan selesai (`UIRenderer`).
- `tests/test_puzzle_engine.py` — Pengujian unit otomatis.

## Cara Menjalankan
```bash
# Jalankan menggunakan virtual environment yang sudah disiapkan
.venv/bin/python main.py
```

Opsi tambahan:
```bash
# Pilih kamera tertentu (misal indeks 1)
.venv/bin/python main.py --camera 1

# Mode mouse saja tanpa deteksi tangan
.venv/bin/python main.py --no-hand

# Uji langsung menggunakan file gambar lokal
.venv/bin/python main.py --image captured_photos/contoh.jpg --grid 4
```

## Kontrol Keyboard
- **Mode Kamera**: `SPACE` (timer 3 detik), `C` (foto langsung), `1/2/3` (pilih grid 3x3, 4x4, 5x5), `Q`/`ESC` (keluar).
- **Mode Bermain**: `G` (tampilkan/sembunyikan bayangan referensi), `R` (acak ulang foto yang sama), `N` (ambil foto baru), `Q`/`ESC` (keluar).
- **Mode Selesai**: `R` (main lagi), `N` (foto baru), `Q`/`ESC` (keluar).

