"""Asisten Seleksi Referensi Skripsi - dashboard UAS ML Kelompok 2.

Jalankan dari folder proyek:  streamlit run dashboard/app.py
"""
import html
import urllib.error

import altair as alt
import pandas as pd
import streamlit as st

import core

AKSEN, ABU, TINTA, REDUP = "#2f5bd3", "#c9c5ba", "#1c1f26", "#6b6a63"
CONTOH_TOPIK = "graph neural networks for node classification and representation learning"
NAMA_ALAT = "TLDR T5 + abstrak (dipakai alat)"
PRATINJAU = 35   # jumlah kata abstrak yang ditampilkan sebelum dibuka penuh

st.set_page_config(page_title="Asisten Seleksi Referensi", page_icon=":material/menu_book:", layout="centered")
st.markdown("""<style>
.block-container {padding-top: 4.5rem; max-width: 860px;}
.serif {font-family: 'Fraunces', Georgia, serif;}
.eyebrow {font-size: .74rem; letter-spacing: .09em; text-transform: uppercase; color: #6b6a63; font-weight: 600;}
.hero-title {font-family: 'Fraunces', Georgia, serif; font-weight: 600; font-size: 2.55rem; line-height: 1.12;
             color: #1c1f26; margin: .35rem 0 .7rem; letter-spacing: -.01em;}
.hero-title em {font-style: normal; color: #2f5bd3;}
.hero-sub {font-size: 1.05rem; color: #46454f; max-width: 640px; line-height: 1.6; margin-bottom: 1.3rem;}
.stats {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: .2rem 0 1.6rem;}
.stat {background: #fff; border: 1px solid #e3dfd5; border-radius: 14px; padding: 14px 16px;}
.stat b {display: block; font-family: 'Fraunces', Georgia, serif; font-weight: 600; font-size: 1.7rem;
         line-height: 1.15; color: #1c1f26;}
.stat span {font-size: .84rem; color: #5d5c56; line-height: 1.4; display: block; margin-top: 2px;}
.step {display: flex; align-items: center; gap: .6rem; margin: 1.3rem 0 .35rem; font-weight: 600; font-size: 1rem;}
.step i {font-style: normal; width: 26px; height: 26px; border-radius: 50%; background: #2f5bd3; color: #fff;
         display: inline-grid; place-items: center; font-size: .8rem; flex: none;}
.step small {font-weight: 400; color: #6b6a63; font-size: .85rem;}
.ringkas {background: #e9eefb; border-radius: 12px; padding: 14px 18px; margin: .4rem 0 1rem; line-height: 1.55;}
.ringkas b {font-family: 'Fraunces', Georgia, serif; font-size: 1.15rem;}
.card {display: flex; gap: 16px; align-items: flex-start;}
.rank {font-family: 'Fraunces', Georgia, serif; font-weight: 600; font-size: 1.75rem; color: #2f5bd3;
       min-width: 2.1rem; line-height: 1;}
.body {flex: 1; min-width: 0;}
.chips {display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: .35rem;}
.chips .chip {font-size: .74rem; padding: 2px 9px; border-radius: 999px; background: #efece4; color: #4a4943;}
.match {display: inline-flex; align-items: center; gap: 6px; font-size: .74rem; color: #4a4943;}
.match .bar {width: 64px; height: 5px; background: #e3dfd5; border-radius: 4px; overflow: hidden;}
.match .bar div {height: 100%; background: #2f5bd3; border-radius: 4px;}
.ptitle {font-weight: 600; font-size: .95rem; color: #1c1f26; margin-bottom: .25rem;}
.ptitle a {color: inherit; text-decoration: none; border-bottom: 1px solid #d5d1c6;}
.ptitle a:hover {color: #2f5bd3; border-color: #2f5bd3;}
.tldr {font-size: 1.08rem; line-height: 1.6; color: #1c1f26;}
.note {font-size: .85rem; color: #6b6a63;}
.abs {margin-top: .7rem; padding-top: .65rem; border-top: 1px dashed #e3dfd5; font-size: .92rem; line-height: 1.6;
      color: #46454f;}
.abs span {display: block; font-size: .7rem; letter-spacing: .08em; text-transform: uppercase; font-weight: 600;
           color: #8a887f; margin-bottom: .2rem;}
.human {margin-top: .55rem; font-size: .85rem; color: #6b6a63; font-style: italic;}
div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"]:has(.card) {background: #fff; border-radius: 14px;
  box-shadow: 0 1px 2px rgba(28,31,38,.04);}
button[data-baseweb="tab"] p {font-size: .98rem; font-weight: 600;}
@media (max-width: 640px) {.stats {grid-template-columns: 1fr;} .hero-title {font-size: 2rem;}}
</style>""", unsafe_allow_html=True)


def fmt(x, nd=1):
    # 43.34 -> '43,3' (gaya Indonesia)
    return f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def e(x):
    return html.escape(str(x))


def step(no, judul, catatan=""):
    st.markdown(f"<div class='step'><i>{no}</i>{judul} <small>{catatan}</small></div>", unsafe_allow_html=True)


def stats(items):
    sel = "".join(f"<div class='stat'><b>{a}</b><span>{b}</span></div>" for a, b in items)
    st.markdown(f"<div class='stats'>{sel}</div>", unsafe_allow_html=True)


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
def cari(db, q, n, tahun):
    f = core.search_openalex if db == "OpenAlex" else core.search_semantic_scholar
    return f(q, n, tahun).assign(sumber=db)


class Batal(Exception):
    """Hentikan proses meringkas saja; tab lain tetap tampil (st.stop akan mengosongkannya)."""


# Daftar baca: {abstrak: data paper}. Tetap tersimpan walau mencari topik lain, selama halaman tidak ditutup.
DAFTAR = st.session_state.setdefault("daftar", {})


def ubah_daftar(kunci, paper):
    if st.session_state[kunci]:
        DAFTAR[paper["abstrak"]] = paper
        st.toast("Tersimpan di tab Daftar baca", icon=":material/bookmark_added:")
    else:
        DAFTAR.pop(paper["abstrak"], None)


R = core.load_ringkasan()
SR = R["seleksi_referensi"]
AB, ALAT = SR["Abstrak lengkap"], SR[NAMA_ALAT]

# ---------------------------------------------------------------- hero
st.markdown(f"""
<div class='eyebrow'>Asisten Seleksi Referensi Skripsi</div>
<div class='hero-title'>Saring calon referensi <em>tanpa membaca</em> ratusan abstrak.</div>
<div class='hero-sub'>Tulis topik skripsimu, kumpulkan paper, lalu baca ringkasan satu kalimat (TLDR) tiap paper
untuk memutuskan mana yang layak dibaca lengkap.</div>""", unsafe_allow_html=True)
stats([(f"{fmt(AB['waktu baca 100 paper (menit)'], 0)} → {fmt(ALAT['waktu baca 100 paper (menit)'], 0)} menit",
        "waktu menyaring 100 paper"),
       (f"{round(ALAT['Recall@10'])} dari 100", "paper yang dicari tetap di 10 teratas"),
       (f"± {fmt(ALAT['kata dibaca/paper'], 0)} kata", f"per ringkasan, dari ± {fmt(AB['kata dibaca/paper'], 0)} kata abstrak")])

tab_alat, tab_daftar, tab_bukti = st.tabs(["Saring referensi", "Daftar baca", "Seberapa bisa diandalkan?"])

# =====================================================================
with tab_alat:
    step(1, "Topik skripsimu", "dalam bahasa Inggris")
    topik = st.text_input("Topik", value=CONTOH_TOPIK, label_visibility="collapsed",
                          help="Pakai istilah yang biasa muncul di judul atau abstrak paper, "
                               "misalnya 'graph neural network', bukan 'jaringan saraf graf'.")

    step(2, "Ambil calon referensi")
    sumber = st.segmented_control("Sumber", ["Cari otomatis", "Tempel abstrak", "Contoh paper"],
                                  default="Cari otomatis", label_visibility="collapsed") or "Cari otomatis"

    if sumber == "Cari otomatis":
        c0, c1 = st.columns([1.3, 3])
        db = c0.selectbox("Database", ["OpenAlex", "Semantic Scholar"])
        kueri = c1.text_input("Kata kunci pencarian", value=topik)
        c2, c3 = st.columns(2)
        jumlah = c2.slider("Jumlah paper", 5, 50, 25, step=5)
        tahun = c3.number_input("Terbit sejak", 1990, 2026, 2018)
        st.markdown("<div class='note'>Hanya paper yang punya abstrak yang diambil. Kedua database punya kuota "
                    "harian gratis; kalau yang dipilih sedang menolak, dashboard otomatis mencoba yang satunya.</div>", unsafe_allow_html=True)
    elif sumber == "Tempel abstrak":
        teks = st.text_area("Abstrak", height=220, label_visibility="collapsed",
                            placeholder="Tempel abstrak paper pertama...\n\nPisahkan tiap paper dengan satu baris "
                                        "kosong, lalu tempel abstrak berikutnya...")
    else:
        jumlah = st.slider("Jumlah contoh paper", 20, 618, 100, step=10)
        st.markdown("<div class='note'>Diambil dari 618 paper ilmu komputer (dataset SciTLDR). Ringkasannya sudah "
                    "disiapkan di notebook, jadi hasil langsung muncul.</div>", unsafe_allow_html=True)


    step(3, "Ringkas dan urutkan")
    if st.button("Ringkas dan urutkan", type="primary", icon=":material/auto_awesome_motion:",
                 disabled=not core.clean(topik)):
        try:
            if sumber == "Cari otomatis":
                lain = "Semantic Scholar" if db == "OpenAlex" else "OpenAlex"
                q = core.clean(kueri) or topik
                try:
                    with st.spinner(f"Mencari paper di {db}..."):
                        df = cari(db, q, int(jumlah), int(tahun))
                except urllib.error.HTTPError as err:
                    if err.code != 429:
                        raise
                    # kuota database ini habis: coba database satunya sebelum menyerah
                    try:
                        with st.spinner(f"{db} sedang membatasi akses, mencoba {lain}..."):
                            df = cari(lain, q, int(jumlah), int(tahun))
                    except urllib.error.HTTPError as err2:
                        if err2.code != 429:
                            raise
                        st.error(f"{db} dan {lain} sedang membatasi akses (kuota harian gratis di server ini habis). "
                                 "Coba lagi nanti, tempel abstrak sendiri, atau pakai *Contoh paper*.")
                        raise Batal
                    st.info(f"{db} sedang membatasi akses, jadi paper diambil dari {lain}.")
                if df.empty:
                    st.info("Tidak ada paper yang ditemukan. Coba kata kunci yang lebih umum atau tahun yang lebih awal.")
                    raise Batal
            elif sumber == "Tempel abstrak":
                abstracts = core.split_pasted(teks)
                if not abstracts:
                    st.info("Tempel minimal satu abstrak dulu.")
                    raise Batal
                df = pd.DataFrame({"judul": [f"Abstrak {i}" for i in range(1, len(abstracts) + 1)],
                                   "abstrak": abstracts})
            else:
                # sampel acak yang sama dengan notebook bagian 10 untuk 100 paper (random_state=1)
                t = test_set().sample(int(jumlah), random_state=1)
                df = pd.DataFrame({"judul": "Paper SciTLDR " + t.paper_id, "abstrak": t.abstract,
                                   "tldr": t[core.KOLOM_T5], "tldr_manusia": t.tldr_manusia,
                                   "link": "https://openreview.net/forum?id=" + t.paper_id})

            if "tldr" not in df and not core.model_ada():
                try:
                    with st.spinner("Mengunduh model peringkas (242 MB, hanya sekali di awal)..."):
                        core.unduh_model()
                except OSError:
                    st.error("Model peringkas belum bisa diunduh, jadi paper belum bisa diringkas. Coba lagi nanti, "
                             "atau pakai *Contoh paper* yang ringkasannya sudah disiapkan.")
                    raise Batal
            if "tldr" not in df:
                with st.spinner(f"Meringkas {len(df)} paper... (beberapa detik per paper, mohon tunggu)"):
                    df["tldr"] = tldr_cached(tuple(df.abstrak))
            df["relevansi"] = core.rank(core.clean(topik), df.tldr.tolist(), df.abstrak.tolist())
            st.session_state.hasil = df.sort_values("relevansi", ascending=False).reset_index(drop=True)
            st.session_state.hasil_id = st.session_state.get("hasil_id", 0) + 1
        except Batal:
            pass
        except urllib.error.HTTPError as err:
            st.error(f"Database menolak permintaan (HTTP {err.code}). Coba database lain.")
        except OSError:
            st.error("Tidak bisa terhubung ke database paper. Periksa koneksi internet, atau tempel abstrak sendiri.")

    hasil = st.session_state.get("hasil")
    if hasil is not None:
        m_abs, m_tldr = core.menit_baca(hasil.abstrak), core.menit_baca(hasil.tldr)
        st.markdown(f"""<div class='ringkas'><b>{len(hasil)} paper</b> sudah diurutkan dari yang paling cocok.
            Membaca semua ringkasannya cukup <b>± {fmt(m_tldr)} menit</b>, bukan {fmt(m_abs)} menit untuk semua
            abstraknya.</div>""", unsafe_allow_html=True)

        c1, c2 = st.columns([2, 1])
        tampil = c1.segmented_control("Tampilkan", ["10 teratas", "Semua"], default="10 teratas",
                                      label_visibility="collapsed") or "10 teratas"
        n = 10 if tampil == "10 teratas" else len(hasil)
        hid = st.session_state.hasil_id
        top = max(hasil.relevansi.max(), 1e-9)

        for i, p in hasil.head(n).iterrows():
            chips = []
            if pd.notna(p.get("tahun")):
                chips.append(str(int(p.tahun)))
            if pd.notna(p.get("sitasi")):
                chips.append(f"dikutip {int(p.sitasi)}×")
            if pd.notna(p.get("sumber")):
                chips.append(p.sumber)
            cocok = (f"<span class='match'><span class='bar'><div style='width:{100 * p.relevansi / top:.0f}%'></div>"
                     f"</span>kecocokan {fmt(p.relevansi, 2)}</span>" if p.relevansi > 0
                     else "<span class='match'>tidak ada kata dari topikmu</span>")
            judul = e(p.judul) if pd.isna(p.get("link")) else f"<a href='{e(p.link)}' target='_blank'>{e(p.judul)}</a>"
            kunci = f"full_{hid}_{i}"
            penuh = st.session_state.get(kunci, False)
            kata = p.abstrak.split()
            pendek = len(kata) <= PRATINJAU
            abstrak = p.abstrak if penuh or pendek else " ".join(kata[:PRATINJAU]) + " …"
            manusia = (f"<div class='human'>Ringkasan versi manusia: {e(p.tldr_manusia)}</div>"
                       if penuh and pd.notna(p.get("tldr_manusia")) else "")
            with st.container(border=True):
                st.markdown(f"""<div class='card'><div class='rank'>{i + 1}</div><div class='body'>
                    <div class='chips'>{''.join(f'<span class="chip">{e(c)}</span>' for c in chips)}{cocok}</div>
                    <div class='ptitle'>{judul}</div><div class='tldr'>{e(p.tldr)}</div>
                    <div class='abs'><span>Abstrak</span>{e(abstrak)}</div>{manusia}</div></div>""",
                            unsafe_allow_html=True)
                a, b = st.columns([3, 1.4])
                if not pendek:
                    a.button("Tutup abstrak lengkap" if penuh else "Lihat abstrak lengkap", key=f"btn_{kunci}",
                             type="tertiary", icon=":material/unfold_less:" if penuh else ":material/unfold_more:",
                             on_click=lambda k=kunci: st.session_state.update({k: not st.session_state.get(k, False)}))
                pilih = f"pilih_{hid}_{i}"
                if st.session_state.get(pilih, False) != (p.abstrak in DAFTAR):   # mis. baru dihapus di tab Daftar baca
                    st.session_state[pilih] = p.abstrak in DAFTAR
                paper = {k: p.get(k) for k in ["judul", "tahun", "link", "tldr", "abstrak"]}
                b.checkbox("Simpan ke daftar baca", key=pilih, on_change=ubah_daftar, args=(pilih, paper))

        kolom = [c for c in ["judul", "tahun", "link", "relevansi", "tldr", "abstrak"] if c in hasil]
        st.download_button("Unduh semua hasil (CSV)", hasil[kolom].to_csv(index=False).encode("utf-8-sig"),
                           "hasil_pencarian.csv", "text/csv", icon=":material/download:")
        st.markdown("<div class='note'>Paling atas = paling banyak kata topikmu yang muncul di ringkasan dan "
                    "abstraknya. Ringkasan ini untuk menyaring, bukan untuk dikutip; kutip dari paper aslinya.</div>",
                    unsafe_allow_html=True)

# =====================================================================
with tab_daftar:
    if not DAFTAR:
        st.write("Daftar bacamu masih kosong. Centang **Simpan ke daftar baca** pada paper di tab *Saring referensi*, "
                 "lalu papernya muncul di sini.")
    else:
        st.write(f"**{len(DAFTAR)} paper** yang ingin kamu baca lengkap.")
        for i, (kunci, p) in enumerate(list(DAFTAR.items())):
            judul = e(p["judul"])
            if pd.notna(p["link"]):
                judul = f"<a href='{e(p['link'])}' target='_blank'>{judul}</a>"
            tahun = f"<div class='chips'><span class='chip'>{int(p['tahun'])}</span></div>" if pd.notna(p["tahun"]) else ""
            with st.container(border=True):
                st.markdown(f"<div class='card'><div class='body'>{tahun}<div class='ptitle'>{judul}</div>"
                            f"<div class='tldr'>{e(p['tldr'])}</div></div></div>", unsafe_allow_html=True)
                st.button("Hapus dari daftar", key=f"hapus_{i}", type="tertiary", icon=":material/close:",
                          on_click=DAFTAR.pop, args=(kunci, None))
        st.download_button("Unduh daftar baca (CSV)", pd.DataFrame(DAFTAR.values()).to_csv(index=False).encode("utf-8-sig"),
                           "daftar_baca.csv", "text/csv", icon=":material/download:", type="primary")
        st.markdown("<div class='note'>Daftar ini hilang kalau halaman ditutup atau dimuat ulang, jadi unduh dulu "
                    "sebelum selesai.</div>", unsafe_allow_html=True)

# =====================================================================
with tab_bukti:
    rt, ci = R["rouge_test"], R["rouge1_ci"][R["model"]]
    sig = {s["vs"]: s for s in R["signifikansi"]}
    t5 = rt[R["model"]]
    n_uji = R["data"]["test"]

    st.write(f"Sebelum dipakai, alat ini diuji pada **{n_uji} paper** yang belum pernah dilihat model saat belajar. "
             "Berikut hasilnya.")

    # ---- 1. Waktu
    st.subheader("Menyaring jadi jauh lebih cepat")
    st.write(f"Abstrak rata-rata {fmt(AB['kata dibaca/paper'], 0)} kata, sedangkan ringkasannya hanya "
             f"{fmt(ALAT['kata dibaca/paper'], 0)} kata. Untuk 100 calon referensi:")
    stats([(f"± {fmt(AB['waktu baca 100 paper (menit)'], 0)} menit", "kalau membaca semua abstrak"),
           (f"± {fmt(ALAT['waktu baca 100 paper (menit)'], 0)} menit", "kalau membaca ringkasannya saja"),
           (f"{fmt(100 * (1 - ALAT['waktu baca 100 paper (menit)'] / AB['waktu baca 100 paper (menit)']), 0)}%",
            "waktu baca yang dihemat")])

    # ---- 2. Paper penting tidak terlewat
    lain = {k: v for k, v in SR.items() if k not in (NAMA_ALAT, "Abstrak lengkap")}
    lewat_min = round(100 - max(v["Recall@10"] for v in lain.values()))
    lewat_max = round(100 - min(v["Recall@10"] for v in lain.values()))
    st.subheader("Paper yang kamu cari tetap muncul di atas")
    st.write(f"Kami menguji: kalau kamu sedang mencari satu paper tertentu, apakah paper itu muncul di **10 teratas**? "
             f"Dengan cara alat ini, berhasil **{round(ALAT['Recall@10'])} dari 100 kali**, sama dengan menyaring "
             f"pakai abstrak lengkap ({round(AB['Recall@10'])} dari 100). Bedanya, yang kamu baca cukup ringkasannya.")
    label = {NAMA_ALAT: "Alat ini", "Abstrak lengkap": "Baca abstrak lengkap"}
    rec = pd.DataFrame([{"cara": k, "menit": v["waktu baca 100 paper (menit)"], "R10": v["Recall@10"],
                         "lo": v["R@10 CI low"], "hi": v["R@10 CI high"]} for k, v in SR.items()])
    rec["sorot"] = rec.cara.isin(label)
    rec["label"] = rec.cara.map(label).fillna("")
    rec["tip"] = rec.apply(lambda r: f"{round(r.R10)} dari 100 kali ketemu · ±{fmt(r.menit, 0)} menit baca", axis=1)
    warna = alt.condition("datum.sorot", alt.value(AKSEN), alt.value(ABU))
    x = alt.X("menit:Q", title="Waktu baca untuk 100 paper (menit)", scale=alt.Scale(domain=[0, 75]))
    ys = alt.Scale(domain=[40, 100])
    yy = alt.Y("R10:Q", title="Paper dicari masuk 10 teratas (%)", scale=ys)
    base = alt.Chart(rec)
    chart = (base.mark_rule(strokeWidth=2).encode(x=x, y=alt.Y("lo:Q", scale=ys), y2="hi:Q", color=warna)
             + base.mark_circle(size=110, opacity=1, stroke="#ffffff", strokeWidth=2).encode(
                 x=x, y=yy, color=warna, tooltip=[alt.Tooltip("cara:N", title="Cara"),
                                                  alt.Tooltip("tip:N", title="Hasil")])
             + base.transform_filter("datum.menit < 40").mark_text(align="left", dx=10, dy=-10, fontSize=12,
                                                                   fontWeight=600, color=TINTA)
             .encode(x=x, y=yy, text="label:N")
             + base.transform_filter("datum.menit >= 40").mark_text(align="right", dx=-10, dy=-10, fontSize=12,
                                                                    fontWeight=600, color=TINTA)
             .encode(x=x, y=yy, text="label:N"))
    st.altair_chart(chart.properties(height=300).configure(font="Plus Jakarta Sans")
                    .configure_axis(labelColor=REDUP, titleColor=REDUP, gridColor="#ebe7de", domainColor="#d5d1c6")
                    .configure_view(stroke=None), use_container_width=True)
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
    y = alt.Y("cara:N", sort=None, title=None, axis=alt.Axis(labelLimit=240, labelColor=TINTA, labelFontSize=12))
    b = alt.Chart(rg)
    bars = (b.mark_bar(cornerRadiusEnd=4, height=20).encode(
                x=alt.X("R1:Q", title="Kata yang sama dengan ringkasan manusia (%)", scale=alt.Scale(domain=[0, 50]),
                        axis=alt.Axis(tickCount=5)), y=y,
                color=alt.condition("datum.kami", alt.value(AKSEN), alt.value(ABU)),
                tooltip=[alt.Tooltip("cara:N", title="Cara"), alt.Tooltip("teks:N", title="Skor")])
            + b.mark_text(align="left", dx=6, fontSize=12, fontWeight=600, color=TINTA)
            .encode(x="R1:Q", y=y, text="teks:N"))
    st.altair_chart(bars.properties(height=220).configure(font="Plus Jakarta Sans")
                    .configure_axis(labelColor=REDUP, titleColor=REDUP, gridColor="#ebe7de", domainColor="#d5d1c6")
                    .configure_view(stroke=None), use_container_width=True)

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
Recall@10 TLDR + abstrak {fmt(ALAT['Recall@10'], 2)}% (95% CI {fmt(ALAT['R@10 CI low'], 2)}–{fmt(ALAT['R@10 CI high'], 2)}),
abstrak lengkap {fmt(AB['Recall@10'], 2)}%, TLDR saja {fmt(SR[R['model']]['Recall@10'], 2)}%. Waktu baca diestimasi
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

st.markdown("<div class='note' style='margin-top:2rem'>UAS Machine Learning · Kelompok 2 · Teknik Informatika "
            "FMIPA Universitas Padjadjaran</div>", unsafe_allow_html=True)
