"""Asisten Seleksi Referensi Skripsi - dashboard UAS ML Kelompok 2.

Jalankan dari folder proyek:  streamlit run dashboard/app.py
"""
import altair as alt
import pandas as pd
import streamlit as st

import core

AKSEN, ABU = "#2a78d6", "#a8a7a1"
CONTOH_TOPIK = "graph neural networks for node classification and representation learning"
NAMA_ALAT = "TLDR T5 + abstrak (dipakai alat)"

st.set_page_config(page_title="Asisten Seleksi Referensi", page_icon=":material/menu_book:", layout="centered")
st.markdown("""<style>
.block-container {padding-top: 2.5rem; max-width: 820px;}
.tldr {font-size: 1.05rem; line-height: 1.55; margin: .15rem 0 .35rem;}
.meta {color: var(--text-color); opacity: .62; font-size: .85rem;}
</style>""", unsafe_allow_html=True)


def fmt(x, nd=1):
    # 43.34 -> '43,3' (gaya Indonesia)
    return f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")


@st.cache_resource(show_spinner="Menyiapkan model peringkas (sekali saja)...")
def model():
    return core.load_model()


@st.cache_data(show_spinner=False)
def tldr_cached(abstracts):
    tok, mdl = model()
    return core.summarize(list(abstracts), tok, mdl)


@st.cache_data(show_spinner=False)
def test_set():
    return core.load_test_predictions()


@st.cache_data(show_spinner=False, ttl=3600)
def openalex(q, n, tahun):
    return core.search_openalex(q, n, tahun)


R = core.load_ringkasan()
ADA_MODEL = core.MODEL_DIR.exists()

st.title("Asisten Seleksi Referensi Skripsi")
st.write("Saring puluhan calon referensi dalam hitungan menit. Tulis topik skripsimu, lalu baca "
         "**ringkasan satu kalimat (TLDR)** tiap paper untuk memutuskan mana yang perlu dibaca lengkap.")

tab_alat, tab_bukti = st.tabs(["Saring referensi", "Seberapa bisa diandalkan?"])

# =====================================================================
with tab_alat:
    topik = st.text_input("1 · Topik skripsimu (dalam bahasa Inggris)", value=CONTOH_TOPIK,
                          help="Pakai istilah yang biasa muncul di judul atau abstrak paper, "
                               "misalnya 'graph neural network', bukan 'jaringan saraf graf'.")

    sumber = st.radio("2 · Ambil calon referensi dari",
                      ["Cari otomatis (OpenAlex)", "Tempel abstrak sendiri", "Coba dengan contoh paper"],
                      horizontal=True)

    if sumber == "Cari otomatis (OpenAlex)":
        c1, c2, c3 = st.columns([3, 1, 1])
        kueri = c1.text_input("Kata kunci pencarian", value=topik)
        jumlah = c2.number_input("Jumlah paper", 5, 50, 25, step=5)
        tahun = c3.number_input("Terbit sejak", 1990, 2026, 2018)
        st.caption("OpenAlex adalah katalog paper ilmiah terbuka. Hanya paper yang punya abstrak yang diambil.")
    elif sumber == "Tempel abstrak sendiri":
        teks = st.text_area("Tempel abstrak di sini. Pisahkan tiap paper dengan satu baris kosong.", height=220,
                            placeholder="Abstrak paper pertama...\n\nAbstrak paper kedua...")
    else:
        jumlah = st.slider("Jumlah contoh paper", 20, 618, 100, step=10)
        st.caption("Contoh diambil dari 618 paper ilmu komputer (dataset SciTLDR). "
                   "Ringkasannya sudah disiapkan, jadi hasil langsung muncul.")

    butuh_model = sumber != "Coba dengan contoh paper"
    if butuh_model and not ADA_MODEL:
        st.warning("Model peringkas belum terpasang di komputer ini, jadi pilihan ini belum bisa dipakai. "
                   "Pilih *Coba dengan contoh paper*, atau taruh model di `model/t5-small-scitldr-best` (lihat README).")

    if st.button("3 · Ringkas dan urutkan", type="primary", disabled=(butuh_model and not ADA_MODEL)
                 or not core.clean(topik)):
        try:
            if sumber == "Cari otomatis (OpenAlex)":
                with st.spinner("Mencari paper..."):
                    df = openalex(core.clean(kueri) or topik, int(jumlah), int(tahun))
                if df.empty:
                    st.info("Tidak ada paper yang ditemukan. Coba kata kunci yang lebih umum atau tahun yang lebih awal.")
                    st.stop()
            elif sumber == "Tempel abstrak sendiri":
                abstracts = core.split_pasted(teks)
                if not abstracts:
                    st.info("Tempel minimal satu abstrak dulu.")
                    st.stop()
                df = pd.DataFrame({"judul": [f"Abstrak {i}" for i in range(1, len(abstracts) + 1)],
                                   "abstrak": abstracts})
            else:
                # sampel acak yang sama dengan notebook bagian 10 untuk 100 paper (random_state=1)
                t = test_set().sample(int(jumlah), random_state=1)
                df = pd.DataFrame({"judul": "Paper SciTLDR " + t.paper_id, "abstrak": t.abstract,
                                   "tldr": t[core.KOLOM_T5], "tldr_manusia": t.tldr_manusia,
                                   "link": "https://openreview.net/forum?id=" + t.paper_id})

            if "tldr" not in df:
                with st.spinner(f"Meringkas {len(df)} paper... (sekitar 1 detik per paper)"):
                    df["tldr"] = tldr_cached(tuple(df.abstrak))
            df["relevansi"] = core.rank(core.clean(topik), df.tldr.tolist(), df.abstrak.tolist())
            st.session_state.hasil = df.sort_values("relevansi", ascending=False).reset_index(drop=True)
            st.session_state.hasil_id = st.session_state.get("hasil_id", 0) + 1
        except OSError:
            st.error("Tidak bisa terhubung ke OpenAlex. Periksa koneksi internet, atau tempel abstrak sendiri.")

    hasil = st.session_state.get("hasil")
    if hasil is not None:
        st.divider()
        m_abs, m_tldr = core.menit_baca(hasil.abstrak), core.menit_baca(hasil.tldr)
        k1, k2, k3 = st.columns(3)
        k1.metric("Paper", len(hasil))
        k2.metric("Kalau baca semua abstrak", f"{fmt(m_abs)} mnt")
        k3.metric("Kalau baca ringkasan saja", f"{fmt(m_tldr)} mnt",
                  delta=f"hemat {fmt(100 * (1 - m_tldr / m_abs), 0)}%", delta_color="off")
        st.caption("Paling atas = paling cocok dengan topikmu, dilihat dari kata-kata topik yang muncul di ringkasan "
                   "dan abstrak. Skor kecocokan hanya untuk membandingkan paper di daftar ini.")

        tampil = st.radio("Tampilkan", ["10 teratas", "Semua"], horizontal=True, label_visibility="collapsed")
        n = 10 if tampil == "10 teratas" else len(hasil)
        hid = st.session_state.hasil_id

        for i, p in hasil.head(n).iterrows():
            with st.container(border=True):
                meta = [f"#{i + 1}", f"kecocokan {fmt(p.relevansi, 2)}"]
                if pd.notna(p.get("tahun")):
                    meta.append(str(int(p.tahun)))
                if pd.notna(p.get("sitasi")):
                    meta.append(f"dikutip {int(p.sitasi)}×")
                if p.relevansi == 0:
                    meta.append("tidak ada kata dari topikmu")
                st.markdown(f"<div class='meta'>{' · '.join(meta)}</div>", unsafe_allow_html=True)
                judul = p.judul if pd.isna(p.get("link")) else f"[{p.judul}]({p.link})"
                st.markdown(f"**{judul}**")
                st.markdown(f"<div class='tldr'>{p.tldr}</div>", unsafe_allow_html=True)
                c1, c2 = st.columns([3, 2])
                with c1.expander("Lihat abstrak"):
                    st.write(p.abstrak)
                    if pd.notna(p.get("tldr_manusia")):
                        st.caption(f"Sebagai pembanding, ringkasan yang ditulis manusia: {p.tldr_manusia}")
                c2.checkbox("Simpan ke daftar baca", key=f"pilih_{hid}_{i}")

        pilih = [i for i in hasil.index if st.session_state.get(f"pilih_{hid}_{i}")]
        unduh = hasil.loc[pilih] if pilih else hasil
        kolom = [c for c in ["judul", "tahun", "link", "relevansi", "tldr", "abstrak"] if c in unduh]
        st.download_button(f"Unduh daftar baca ({len(pilih)} paper)" if pilih else "Unduh semua hasil",
                           unduh[kolom].to_csv(index=False).encode("utf-8"), "daftar_referensi.csv", "text/csv")
        st.caption("Ringkasan ini untuk menyaring, bukan untuk dikutip. Baca dan kutip dari paper aslinya.")

# =====================================================================
with tab_bukti:
    sr, rt = R["seleksi_referensi"], R["rouge_test"]
    ab, alat = sr["Abstrak lengkap"], sr[NAMA_ALAT]
    sig = {s["vs"]: s for s in R["signifikansi"]}
    ci = R["rouge1_ci"][R["model"]]
    t5 = rt[R["model"]]
    n_uji = R["data"]["test"]

    st.write(f"Sebelum dipakai, alat ini diuji pada **{n_uji} paper** yang belum pernah dilihat model saat belajar. "
             "Berikut hasilnya.")

    # ---- 1. Waktu
    st.subheader("Menyaring jadi jauh lebih cepat")
    st.write(f"Abstrak rata-rata {fmt(ab['kata dibaca/paper'], 0)} kata, sedangkan ringkasannya hanya "
             f"{fmt(alat['kata dibaca/paper'], 0)} kata. Untuk 100 calon referensi:")
    w1, w2 = st.columns(2)
    w1.metric("Baca semua abstrak", f"± {fmt(ab['waktu baca 100 paper (menit)'], 0)} menit")
    w2.metric("Baca ringkasan saja", f"± {fmt(alat['waktu baca 100 paper (menit)'], 0)} menit")

    # ---- 2. Paper penting tidak terlewat
    lain = {k: v for k, v in sr.items() if k not in (NAMA_ALAT, "Abstrak lengkap")}
    lewat_min = round(100 - max(v["Recall@10"] for v in lain.values()))
    lewat_max = round(100 - min(v["Recall@10"] for v in lain.values()))
    st.subheader("Paper yang kamu cari tetap muncul di atas")
    st.write(f"Kami menguji: kalau kamu sedang mencari satu paper tertentu, apakah paper itu muncul di **10 teratas**? "
             f"Dengan cara alat ini, berhasil **{round(alat['Recall@10'])} dari 100 kali**, sama dengan menyaring "
             f"pakai abstrak lengkap ({round(ab['Recall@10'])} dari 100). Bedanya, yang kamu baca cukup ringkasannya.")
    label = {NAMA_ALAT: "Alat ini", "Abstrak lengkap": "Baca abstrak lengkap"}
    rec = pd.DataFrame([{"cara": k, "menit": v["waktu baca 100 paper (menit)"], "R10": v["Recall@10"],
                         "lo": v["R@10 CI low"], "hi": v["R@10 CI high"]} for k, v in sr.items()])
    rec["sorot"] = rec.cara.isin(label)
    rec["label"] = rec.cara.map(label).fillna("")
    rec["tip"] = rec.apply(lambda r: f"{round(r.R10)} dari 100 kali ketemu · ±{fmt(r.menit, 0)} menit baca", axis=1)
    warna = alt.condition("datum.sorot", alt.value(AKSEN), alt.value(ABU))
    x = alt.X("menit:Q", title="Waktu baca untuk 100 paper (menit)", scale=alt.Scale(domain=[0, 75]))
    ys = alt.Scale(domain=[40, 100])
    yy = alt.Y("R10:Q", title="Paper dicari masuk 10 teratas (%)", scale=ys)
    base = alt.Chart(rec)
    chart = (base.mark_rule(strokeWidth=2).encode(x=x, y=alt.Y("lo:Q", scale=ys), y2="hi:Q", color=warna)
             + base.mark_circle(size=90, opacity=1).encode(
                 x=x, y=yy, color=warna, tooltip=[alt.Tooltip("cara:N", title="Cara"),
                                                  alt.Tooltip("tip:N", title="Hasil")])
             + base.transform_filter("datum.menit < 40").mark_text(align="left", dx=9, dy=-9, fontSize=12)
             .encode(x=x, y=yy, text="label:N")
             + base.transform_filter("datum.menit >= 40").mark_text(align="right", dx=-9, dy=-9, fontSize=12)
             .encode(x=x, y=yy, text="label:N"))
    st.altair_chart(chart.properties(height=300), use_container_width=True)
    st.caption(f"Makin ke kiri makin cepat dibaca, makin ke atas makin jarang paper penting terlewat. "
               f"Titik abu-abu adalah cara lain yang hanya memakai ringkasan untuk mengurutkan: memang cepat, "
               f"tetapi {lewat_min}–{lewat_max} dari 100 paper yang dicari terlewat.")

    # ---- 3. Kualitas ringkasan
    st.subheader("Ringkasannya mendekati tulisan manusia")
    st.write(f"Ringkasan buatan model dibandingkan dengan ringkasan yang ditulis manusia, lalu dihitung berapa persen "
             f"katanya sama. Model ini mendapat **{fmt(t5['ROUGE-1'])}**, jelas lebih baik daripada mengambil satu "
             f"kalimat penting dari abstrak ({fmt(rt['TextRank']['ROUGE-1'])}) atau memakai model yang sama sebelum "
             f"dilatih ({fmt(rt['T5-small tanpa fine-tuning']['ROUGE-1'])}). Skornya juga hampir menyamai batas atas "
             f"({fmt(rt['Oracle ekstraktif']['ROUGE-1'])}), yaitu skor kalau kita bisa mengintip jawabannya.")
    urut = ["Oracle ekstraktif", R["model"], "TextRank", "T5-small tanpa fine-tuning", "Lead-1"]
    nama = {"Oracle ekstraktif": "Batas atas (mengintip jawaban)", R["model"]: "Model ini",
            "TextRank": "Kalimat terpenting di abstrak", "T5-small tanpa fine-tuning": "Model sebelum dilatih",
            "Lead-1": "Kalimat pertama abstrak"}
    rg = pd.DataFrame([{"cara": nama[k], "R1": rt[k]["ROUGE-1"], "kami": k == R["model"]} for k in urut])
    rg["teks"] = rg.R1.map(fmt)
    y = alt.Y("cara:N", sort=None, title=None, axis=alt.Axis(labelLimit=240))
    b = alt.Chart(rg)
    bars = (b.mark_bar(cornerRadiusEnd=4, height=18).encode(
                x=alt.X("R1:Q", title="Kata yang sama dengan ringkasan manusia (%)", scale=alt.Scale(domain=[0, 50]),
                        axis=alt.Axis(tickCount=5)), y=y,
                color=alt.condition("datum.kami", alt.value(AKSEN), alt.value(ABU)),
                tooltip=[alt.Tooltip("cara:N", title="Cara"), alt.Tooltip("teks:N", title="Skor")])
            + b.mark_text(align="left", dx=5, fontSize=12).encode(x="R1:Q", y=y, text="teks:N"))
    st.altair_chart(bars.properties(height=210), use_container_width=True)

    # ---- 4. Hati-hati
    fp = {f["model"]: f for f in R["faktual_proksi"]}[R["model"]]
    st.subheader("Kapan perlu hati-hati")
    st.markdown(f"""
- **Detail bisa keliru.** Sekitar {round(100 - fp['angka didukung abstrak (%)'])} dari 100 angka di ringkasan tidak
  ada di abstraknya, dan nama metode kadang tertukar. Buka abstraknya sebelum memutuskan.
- **Paling cocok untuk paper ilmu komputer berbahasa Inggris.** Bidang lain dan abstrak berbahasa Indonesia belum diuji.
- **Pencarian mencocokkan kata, bukan makna.** "GNN" dan "graph neural network" dianggap berbeda, jadi coba beberapa
  variasi istilah.
- **Jangan kutip ringkasannya.** Ringkasan hanya untuk menyaring; kutip dari paper aslinya.
""")

    # ---- Detail teknis
    with st.expander("Detail teknis untuk dosen dan penguji"):
        tr, d = R["training"], R["data"]
        st.markdown(f"""
Semua angka di tab ini dibaca langsung dari `outputs/ringkasan_hasil.json` keluaran notebook final.

**Model dan data.** T5-small (60,5 juta parameter) di-fine-tune pada SciTLDR konfigurasi Abstract.
Train {d['train_dipakai']} paper ({d['dibuang']} dibuang karena duplikat atau bocor ke validation/test), validation
{d['validation']}, test {d['test']}. AdamW lr 3e-4, batch 8, {tr['langkah_per_epoch']} langkah/epoch, warm-up
{tr['warmup']} langkah, {R['presisi']}, {fmt(tr['menit'])} menit di {R['device']}. Early stopping berhenti di epoch
{tr['epoch_berhenti']}; bobot epoch {tr['epoch_terbaik']} dipakai (ROUGE-1 validasi {fmt(tr['rouge1_validasi_terbaik'], 2)}).
Beam {R['beam_terpilih']} dipilih dengan data validasi.

**Kualitas ringkasan (test, {n_uji} paper).** ROUGE-1/2/L = {fmt(t5['ROUGE-1'], 2)} / {fmt(t5['ROUGE-2'], 2)} /
{fmt(t5['ROUGE-L'], 2)}; 95% CI ROUGE-1 {fmt(ci['CI low'], 2)}–{fmt(ci['CI high'], 2)} (bootstrap). Selisih ROUGE-1
+{fmt(sig['TextRank']['selisih rata2 ROUGE-1'], 2)} vs TextRank dan
+{fmt(sig['T5-small tanpa fine-tuning']['selisih rata2 ROUGE-1'], 2)} vs T5-small tanpa fine-tuning (p < 0,001,
Wilcoxon berpasangan + koreksi Holm); {fmt(sig['Oracle ekstraktif']['selisih rata2 ROUGE-1'], 2)} vs Oracle ekstraktif,
tidak signifikan (p = {fmt(sig['Oracle ekstraktif']['p (Holm)'], 3)}); kesetaraan dalam ±2 poin belum terbukti.

**Simulasi seleksi referensi.** Query = TLDR referensi terakhir tiap paper test, ranking TF-IDF di antara {n_uji} paper.
Recall@10 TLDR + abstrak {fmt(alat['Recall@10'], 2)}% (95% CI {fmt(alat['R@10 CI low'], 2)}–{fmt(alat['R@10 CI high'], 2)}),
abstrak lengkap {fmt(ab['Recall@10'], 2)}%, TLDR saja {fmt(sr[R['model']]['Recall@10'], 2)}%. Waktu baca diestimasi
{core.WPM} kata/menit.

**Kesesuaian fakta (proksi otomatis).** {fmt(fp['angka didukung abstrak (%)'], 2)}% angka dan
{fmt(fp['istilah didukung abstrak (%)'], 2)}% istilah di TLDR juga ada di abstrak. Cek manual 30 paper:
{'belum dinilai' if R['faktual_manual'] is None else 'sudah dinilai'}.

**Keterbatasan.** Satu run training (seed 42), sehingga selisih di bawah ±1 poin ROUGE-1 belum bisa dibedakan dari
variasi acak. Query simulasi adalah TLDR referensi, bukan topik skripsi sungguhan.
""")
        st.caption("Dibandingkan dengan paper resmi SciTLDR (Cachola dkk., 2020), test abstract-only, cara hitung sama:")
        st.dataframe(pd.DataFrame(
            [["MatchSum", "ekstraktif", "125 jt", 42.7, 20.0, 34.0],
             ["BART", "abstraktif", "400 jt", 43.3, 20.8, 35.0],
             ["CATTS-XSUM (terbaik)", "abstraktif + judul", "400 jt", 44.3, 21.3, 35.9],
             ["Oracle (paper)", "batas atas", "-", 47.7, 24.7, 38.5],
             ["T5-small fine-tuned (kami)", "abstraktif", "60 jt", t5["ROUGE-1"], t5["ROUGE-2"], t5["ROUGE-L"]]],
            columns=["Metode", "Jenis", "Param.", "ROUGE-1", "ROUGE-2", "ROUGE-L"]),
            hide_index=True, use_container_width=True)
        lc = pd.DataFrame(R["learning_curve"])
        lc = lc.assign(**{"data train": lc["n train"].astype(str) + " paper"})[["data train", "ROUGE-1", "ROUGE-2", "ROUGE-L"]]
        st.caption("Learning curve (ROUGE test). Hasil 50% data sedikit di atas data penuh: variasi acak antar-run "
                   "lebih besar daripada efek jumlah data di rentang ini.")
        st.dataframe(lc, hide_index=True, use_container_width=True)

st.caption("UAS Machine Learning · Kelompok 2 · Teknik Informatika FMIPA Universitas Padjadjaran")
