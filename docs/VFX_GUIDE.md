# Panduan Menambahkan Visual Effect (VFX)

Panduan ini menjelaskan cara menambahkan efek visual untuk gestur baru tanpa menumpuk seluruh implementasi di satu file. Setiap efek memiliki modul sendiri di `visual_effects/`, sedangkan `VisualEffectManager` hanya bertugas memetakan label gestur ke efek.

## Struktur modul

```text
visual_effects/
├── __init__.py
├── manager.py
├── heart_confetti.py
├── thunderstorm.py
└── disco_lights.py
```

Gunakan satu modul untuk satu efek atau satu keluarga efek yang erat kaitannya. Letakkan dataclass dan helper privat yang hanya dipakai efek tersebut di modul yang sama. Jika helper mulai dipakai beberapa efek, pindahkan helper itu ke modul bersama dengan nama yang mencerminkan tanggung jawabnya.

## Kontrak setiap efek

Setiap kelas efek harus menyediakan dua metode:

- `start(frame_shape)`: menginisialisasi atau mereset state ketika gestur mulai aktif. `frame_shape` mengikuti format NumPy, yaitu `(height, width, channels)`.
- `render(frame, delta_time)`: menggambar efek langsung ke frame OpenCV yang diberikan. `delta_time` adalah waktu dalam detik sejak pembaruan sebelumnya.

Contoh implementasi minimal:

```python
import cv2
import numpy as np


class Sparkles:
    def __init__(self) -> None:
        self.width = 0
        self.height = 0
        self.elapsed = 0.0

    def start(self, frame_shape: tuple[int, ...]) -> None:
        self.height, self.width = frame_shape[:2]
        self.elapsed = 0.0

    def render(self, frame: np.ndarray, delta_time: float) -> None:
        self.elapsed += delta_time
        center = (self.width // 2, self.height // 2)
        radius = int(20 + 10 * np.sin(self.elapsed * 4))
        cv2.circle(frame, center, radius, (255, 220, 100), 2, cv2.LINE_AA)
```

Simpan sebagai `visual_effects/sparkles.py`. Contoh ini hanya kerangka untuk menunjukkan kontrak; ganti gambar lingkaran dengan simulasi atau komposisi yang dibutuhkan efekmu.

### Aturan implementasi

1. Gambar ke objek `frame` yang diterima. Jangan membuka window atau membaca kamera dari dalam kelas efek.
2. Jangan mengubah ukuran, jumlah channel, atau dtype frame. Inference mengharapkan frame BGR `uint8` dengan bentuk yang sama.
3. Gunakan `delta_time` untuk gerakan berbasis waktu. Hindari mengasumsikan FPS selalu konstan.
4. Reset seluruh state animasi di `start()`, termasuk particle list, timer, dan accumulator.
5. Batasi jumlah partikel dan operasi per frame. Hindari alokasi frame penuh untuk setiap partikel.
6. Gunakan random seed yang dapat dikontrol bila efek memerlukan randomness, agar tes bisa deterministik.
7. Simpan aset eksternal hanya bila benar-benar diperlukan. Pastikan path aset tidak bergantung pada working directory.

## Daftarkan efek ke manager

Buka `visual_effects/manager.py`.

**1. Import kelas baru:**

```python
from visual_effects.sparkles import Sparkles
```

**2. Tambahkan label kanonis ke `LABELS`:**

```python
LABELS = {
    # label lain yang sudah ada
    "sparkles": "sparkles",
    "sparkle_hands": "sparkles",
}
```

Key adalah label yang mungkin keluar dari classifier setelah dinormalisasi menjadi huruf kecil dengan spasi diganti underscore. Value adalah nama efek kanonis. Tambahkan alias hanya jika memang ada beberapa variasi nama label yang harus diarahkan ke efek sama.

**3. Daftarkan instance efek di `__init__`:**

```python
self.effects = {
    # efek lain yang sudah ada
    "sparkles": Sparkles(),
}
```

Value yang dihasilkan `LABELS` harus memiliki key yang sama di `self.effects`. Jika tidak, manager akan gagal saat gestur tersebut terdeteksi.

## Tambahkan gestur ke dataset dan model

VFX hanya aktif jika classifier menghasilkan label gestur yang sesuai. Untuk gestur yang belum ada di model:

1. Jalankan `uv run python collect_data.py`.
2. Daftarkan nama gestur baru melalui UI collector. Gunakan nama sederhana seperti `sparkles`; registry akan menormalisasi spasi dan tanda hubung menjadi underscore.
3. Rekam sampel dengan variasi posisi, jarak, orientasi, pencahayaan, dan pengguna. Hindari dataset yang hanya berisi satu kondisi.
4. Pastikan distribusi sampel tidak terlalu timpang dibanding label lain.
5. Jalankan training dengan `uv run python -m training.train`.
6. Jalankan inference dan periksa apakah label baru benar-benar muncul sebelum mengevaluasi VFX.

Jika label sudah ada di classifier dan hanya ingin mengganti nama yang ditampilkan atau menambah alias, tidak perlu mengumpulkan ulang data. Perbarui `LABELS` saja.

## Tambahkan tes

Buat atau perbarui `tests/test_visual_effects.py`. Minimal, uji bahwa:

- label baru dinormalisasi ke nama efek kanonis;
- manager memulai efek yang tepat ketika label berubah;
- label yang sama tidak memanggil `start()` berulang kali;
- `render()` tidak mengubah bentuk dan dtype frame;
- efek menggambar sesuatu pada frame sintetis;
- state direset saat efek dimulai ulang.

Contoh tes dasar:

```python
import numpy as np

from visual_effects.sparkles import Sparkles


def test_sparkles_preserves_frame_shape_and_dtype():
    effect = Sparkles()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    effect.start(frame.shape)
    effect.render(frame, 1.0 / 30.0)

    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8
    assert np.any(frame)
```

Jalankan tes terkait dan seluruh suite:

```bash
uv run pytest tests/test_visual_effects.py
uv run pytest
```

## Checklist

- [ ] Modul baru dibuat di `visual_effects/<nama_efek>.py`.
- [ ] Kelas menyediakan `start(frame_shape)` dan `render(frame, delta_time)`.
- [ ] State animasi direset pada `start()`.
- [ ] Label classifier ditambahkan ke `LABELS`.
- [ ] Instance efek ditambahkan ke `self.effects` dengan key kanonis yang sama.
- [ ] Gestur baru sudah dikumpulkan dan model dilatih jika label belum tersedia.
- [ ] Tes efek dan manager ditambahkan.
- [ ] `uv run pytest` lulus.
