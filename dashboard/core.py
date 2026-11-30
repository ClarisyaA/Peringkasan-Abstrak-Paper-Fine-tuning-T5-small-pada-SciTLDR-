"""Logika alat seleksi referensi, disamakan dengan notebook final (bagian 5, 6, dan 10).

Tidak ada kode Streamlit di sini supaya bisa diuji terpisah.
"""
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
MODEL_DIR = ROOT / "model" / "t5-small-scitldr-best"

# Pengaturan dari notebook final
PREFIX = "summarize: "
MAX_IN, MAX_OUT = 512, 64
BEAM = 8              # dipilih dengan data validasi; generation_config.json model masih menyimpan 4
WPM = 238             # kecepatan baca (Brysbaert, 2019)
KOLOM_T5 = "T5-small fine-tuned (beam=8)"

CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean(t):
    # buang karakter kontrol dan spasi ganda (sama dengan notebook)
    return re.sub(r"\s+", " ", CTRL.sub(" ", t or "")).strip()


def menit_baca(teks):
    return sum(len(t.split()) for t in teks) / WPM


# ---------- Model ----------
def load_model(path=MODEL_DIR):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(path).eval()
    return tok, mdl


def summarize(abstracts, tok, mdl, batch_size=8):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(abstracts), batch_size):
            enc = tok([PREFIX + a for a in abstracts[i:i + batch_size]], max_length=MAX_IN,
                      truncation=True, padding=True, return_tensors="pt")
            gen = mdl.generate(**enc, num_beams=BEAM, early_stopping=True,
                               max_length=MAX_OUT, no_repeat_ngram_size=3)
            out += [clean(g) for g in tok.batch_decode(gen, skip_special_tokens=True)]
    return out


# ---------- Ranking (notebook bagian 10: seleksi_referensi) ----------
def rank(topik, tldrs, abstracts):
    """Kemiripan TF-IDF antara topik dan (TLDR + abstrak). Mengembalikan skor per paper."""
    docs = [t + " " + a for t, a in zip(tldrs, abstracts)]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit(docs + [topik])
    return cosine_similarity(vec.transform([topik]), vec.transform(docs))[0]


# ---------- Sumber kandidat ----------
def split_pasted(teks):
    return [clean(a) for a in re.split(r"\n\s*\n", teks or "") if clean(a)]


def load_test_predictions():
    """618 paper test beserta TLDR yang sudah dibuat notebook (tidak perlu model)."""
    df = pd.read_csv(OUTPUTS / "prediksi_test.csv")
    return df.assign(tldr_manusia=df.all_tldrs.str.split(r" \|\|\| ").str[0])


def _abstract_from_index(inv):
    if not inv:
        return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return clean(" ".join(w for _, w in pos))


def search_openalex(query, n=25, from_year=None, timeout=20):
    """Cari paper ber-abstrak di OpenAlex (gratis, tanpa API key)."""
    filt = "has_abstract:true"
    if from_year:
        filt += f",from_publication_date:{int(from_year)}-01-01"
    params = {"search": query, "per_page": n, "filter": filt,
              "select": "id,doi,title,publication_year,cited_by_count,abstract_inverted_index"}
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "UAS-ML-Kelompok2-SciTLDR"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        hasil = json.load(r)["results"]
    rows = []
    for w in hasil:
        abstrak = _abstract_from_index(w.get("abstract_inverted_index"))
        if len(abstrak.split()) < 30:      # abstrak terlalu pendek/rusak, lewati
            continue
        rows.append({"judul": clean(w.get("title")), "tahun": w.get("publication_year"),
                     "sitasi": w.get("cited_by_count"), "link": w.get("doi") or w.get("id"),
                     "abstrak": abstrak})
    return pd.DataFrame(rows)


def load_ringkasan():
    with open(OUTPUTS / "ringkasan_hasil.json", encoding="utf-8") as f:
        return json.load(f)
