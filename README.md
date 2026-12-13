# UAS Machine Learning – Kelompok 2

**Peringkasan Abstrak Paper untuk Membantu Seleksi Referensi Skripsi (Fine-tuning T5-small pada SciTLDR)**

Clarisya Adeline (140810230017) · Nazwa Nashatasya (140810230019) · Siti Nailah Eko Putri A. (140810230059) · Ammara Azwadiena A. (140810230073) Program Studi S-1 Teknik Informatika, FMIPA, Universitas Padjadjaran

## Masalah dan solusi

Mahasiswa tingkat akhir harus menyaring puluhan sampai ratusan calon referensi saat menyusun tinjauan pustaka skripsi, dan membaca setiap abstrak memakan waktu. Kami melatih ulang (fine-tuning) T5-small, sebuah Transformer encoder–decoder dengan 60,5 juta parameter, untuk menulis ulang abstrak menjadi satu kalimat TLDR. Paper lalu diurutkan berdasarkan kemiripan TF-IDF dengan topik skripsi, sehingga mahasiswa cukup membaca TLDR paper teratas sebelum memutuskan paper mana yang dibaca lengkap. Bagian deep learning adalah peringkasan abstraktif oleh T5; ranking memakai TF-IDF.

## Hasil utama (618 paper uji SciTLDR)

- ROUGE-1 42,86 (95% CI 41,64–44,28), ROUGE-2 21,77, ROUGE-L 36,01 (T5-small fine-tuned, beam 8\)  
- ROUGE-1 7,34 poin di atas TextRank (p \< 0,001) dan 8,34 poin di atas T5-small tanpa fine-tuning (p \< 0,001); uji Wilcoxon berpasangan dengan koreksi Holm  
- Dibanding Oracle ekstraktif (batas atas yang mengintip jawaban): ROUGE-1 1,52 poin di bawah Oracle, tidak berbeda signifikan (p \= 0,117); kesetaraan dalam batas ±2 poin belum terbukti  
- Waktu baca untuk menyaring 100 paper (estimasi 238 kata/menit): 68,1 menit (abstrak) → 9,3 menit (TLDR), hemat 86%  
- Simulasi pencarian, Recall@10: abstrak lengkap 90,45%, TLDR saja 67,80%, TLDR \+ abstrak seperti di alat 90,29%  
- Kesesuaian fakta: 80,36% angka dan 100,00% istilah di TLDR juga ada di abstrak; cek manual 30 paper acak: belum dinilai kelompok

## Proses training, validasi, dan testing

- Data: SciTLDR konfigurasi Abstract (3.229 paper ilmu komputer dari OpenReview). Dari 1.992 paper train, 4 dibuang karena abstraknya sama dengan paper validation/test atau duplikat di dalam train, sehingga train \= 1.988 paper; validation 619 paper; test 618 paper.  
- Training: batch 8 → 249 langkah/epoch, maksimum 10 epoch; teacher forcing, loss cross-entropy, AdamW learning rate 3e-4 dengan warm-up 124 langkah lalu turun linear, weight decay 0,01, dropout 0,1, presisi fp32; 11,6 menit di Tesla T4.  
- Validasi: setiap akhir epoch model menulis TLDR untuk 619 paper validasi dengan pengaturan decoding yang sama dengan test, lalu dihitung ROUGE-1. Early stopping (patience 3\) berhenti di epoch 5; bobot epoch 2 dipakai (ROUGE-1 validasi 41,10). Jumlah beam juga dipilih dengan data validasi.  
- Testing: 618 paper yang tidak pernah dipakai saat training; beam 8, maksimum 64 token, tanpa pengulangan trigram; skor diambil yang tertinggi terhadap semua TLDR referensi; semua baseline (Lead-1, TextRank, Oracle ekstraktif, T5-small tanpa fine-tuning) dinilai pada paper yang sama.  
- Learning curve: dengan 25% data train (497 paper) ROUGE-1 test \= 41,97, dengan data penuh \= 42,86.

## Isi pengumpulan

1. **Dataset**&nbsp;  
   Folder: [https\://drive.google.com/drive/folders/1OC0LPC2BVYdwPH-pHdFrKrULQWfkYLuA?usp=sharing](https://drive.google.com/drive/folders/1OC0LPC2BVYdwPH-pHdFrKrULQWfkYLuA?usp=sharing) scitldr\_train.csv (kolom dipakai\_training menandai paper yang dibuang), scitldr\_validation.csv, scitldr\_test.csv, scitldr\_all.csv, scitldr\_dataset.xlsx, README\_dataset.txt  
2. **Notebook (Colab)**&nbsp;  
   UAS\_ML\_Kelompok2\_T5\_SciTLDR.ipynb, sudah di-run dengan output lengkap: [https\://drive.google.com/file/d/1XhVkNQ1F-vcKWg1CR-fdbpZwLpu4y1hb/view?usp=sharing](https://drive.google.com/file/d/1XhVkNQ1F-vcKWg1CR-fdbpZwLpu4y1hb/view?usp=sharing)&nbsp;  
   Cara run ulang: Runtime \> Change runtime type \> T4 GPU \> Run all (±56 menit termasuk learning curve).  
3. **Paper** (format IEEE, bahasa Inggris)&nbsp;  
   Google Docs: https://drive.google.com/drive/u/2/folders/1j5z8SBCn-lM9IumQYsAIOfDZbuYdNsWu 
4. **Presentasi**&nbsp;  
   PPT: https://docs.google.com/presentation/d/153Hjvvaf6u2IH0WNm6meyFUSFt3N2oSt/edit?slide=id.p2&pli=1#slide=id.p2 
5. **Dashboard "Asisten Seleksi Referensi Skripsi"**&nbsp;  
   Folder: [https\://github.com/ClarisyaA/Peringkasan-Abstrak-Paper-Fine-tuning-T5-small-pada-SciTLDR-/tree/main/dashboard](https://github.com/ClarisyaA/Peringkasan-Abstrak-Paper-Fine-tuning-T5-small-pada-SciTLDR-/tree/main/dashboard) (Streamlit).&nbsp;  
   Alur pakai: tulis topik skripsi → ambil calon referensi (cari otomatis di OpenAlex atau Semantic Scholar, tempel abstrak sendiri, atau contoh 618 paper uji SciTLDR) → dashboard menulis TLDR dengan T5-small fine-tuned (beam 8, sama dengan notebook) dan mengurutkan paper dengan kemiripan TF-IDF antara topik dan TLDR + abstrak → centang paper yang mau dibaca lengkap dan unduh daftarnya sebagai CSV. Tab *Seberapa bisa dipercaya?* menampilkan hasil evaluasi yang dibaca langsung dari `outputs/ringkasan_hasil.json`.

   Cara menjalankan:
   ```bash
   pip install -r requirements.txt
   streamlit run dashboard/app.py
   ```
   Bobot model (`model.safetensors`, 242 MB) terlalu besar untuk repo, jadi disimpan sebagai lampiran [GitHub Release v1.0](https://github.com/ClarisyaA/Peringkasan-Abstrak-Paper-Fine-tuning-T5-small-pada-SciTLDR-/releases/tag/v1.0); konfigurasi dan tokenizer-nya ada di `model/t5-small-scitldr-best/`. Dashboard mengunduh bobot itu otomatis saat pertama kali meringkas (sekali saja). Tanpa koneksi, salin `model.safetensors` dari `hasil_kelompok2.zip` (keluaran notebook) ke folder tersebut. Mode *Contoh paper* tidak butuh model karena TLDR-nya sudah dibuat notebook (`outputs/prediksi_test.csv`). OpenAlex dan Semantic Scholar tanpa API key punya kuota harian kecil yang dihitung per alamat IP, sehingga di server bersama seperti Streamlit Cloud bisa habis dan menolak (HTTP 429); dashboard lalu otomatis mencoba database satunya. Agar lebih stabil, isi `OPENALEX_API_KEY` dan/atau `S2_API_KEY` sebagai environment variable, atau di Streamlit Cloud lewat *Settings → Secrets*. Font Fraunces dan Plus Jakarta Sans (SIL Open Font License) disertakan di `dashboard/static/` supaya tampilan tetap sama tanpa internet.

## Keterbatasan

- Hanya paper ilmu komputer berbahasa Inggris; kualitas untuk bidang lain dan abstrak berbahasa Indonesia belum diuji.  
- Simulasi pencarian memakai TLDR referensi sebagai query, bukan topik skripsi sungguhan; ranking memakai TF-IDF sehingga sinonim belum dikenali.  
- Proksi faktual otomatis tidak mendeteksi nama metode yang tertukar; penilaian manual hanya mencakup 30 paper.  
- Hasil berasal dari satu run training (seed 42); perbedaan di bawah ±1 poin ROUGE-1 belum bisa dibedakan dari variasi acak.  
- TLDR dipakai untuk menyaring referensi, bukan untuk dikutip. Baca paper aslinya sebelum mengutip.
