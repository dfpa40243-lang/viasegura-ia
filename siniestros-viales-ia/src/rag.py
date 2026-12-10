"""Pipeline RAG: fragmentación de documentos normativos + recuperación híbrida TF-IDF.

Se usa TF-IDF (palabras + n-gramas de caracteres) porque es liviano, explicable y corre en
el plan gratuito de Streamlit Cloud sin GPU. La interfaz `buscar()` permite cambiarlo por
embeddings densos (p. ej. `sentence-transformers`) sin tocar el agente.

Para agregar documentos: copia archivos .md o .txt en data/docs/ (o .pdf si instalas pypdf) y
ejecuta `python scripts/entrenar.py` (o simplemente reinicia la app).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config

INDICE = config.MODELOS / "indice_rag.joblib"
STOPWORDS = ("de la que el en y a los del se las por un para con no una su al lo como mas o pero sus le ya "
             "este esta entre cuando muy sin sobre tambien me hasta hay donde quien desde todo nos durante "
             "es son ser fue han ha sea cual cuales que debo puedo").split()


@dataclass
class Fragmento:
    texto: str
    documento: str
    seccion: str
    fuente: str


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def _leer(ruta) -> str:
    if ruta.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # opcional
        return "\n".join(p.extract_text() or "" for p in PdfReader(ruta).pages)
    return ruta.read_text(encoding="utf-8")


def fragmentar(texto: str, documento: str, max_chars: int = 900) -> list[Fragmento]:
    meta = dict(re.findall(r"^(\w+):\s*(.+)$", texto.split("---")[1], re.M)) if texto.startswith("---") else {}
    cuerpo = texto.split("---", 2)[2] if texto.startswith("---") else texto
    titulo = meta.get("titulo", documento)
    fuente = meta.get("fuente", documento)
    frags, seccion = [], titulo
    for bloque in re.split(r"\n(?=#{1,3} )", cuerpo):
        m = re.match(r"#{1,3} (.+)", bloque.strip())
        if m:
            seccion = m.group(1).strip()
        bloque = bloque.strip()
        if not bloque:
            continue
        # Partir secciones largas por párrafos
        actual = ""
        for parrafo in bloque.split("\n\n"):
            if len(actual) + len(parrafo) > max_chars and actual:
                frags.append(Fragmento(f"{titulo} — {seccion}\n{actual.strip()}", titulo, seccion, fuente))
                actual = ""
            actual += parrafo + "\n\n"
        if actual.strip():
            frags.append(Fragmento(f"{titulo} — {seccion}\n{actual.strip()}", titulo, seccion, fuente))
    return frags


def construir_indice() -> int:
    frags = []
    for ruta in sorted(config.DOCS_RAG.glob("*")):
        if ruta.suffix.lower() in (".md", ".txt", ".pdf"):
            frags.extend(fragmentar(_leer(ruta), ruta.stem))
    textos = [_norm(f.texto) for f in frags]
    vec_pal = TfidfVectorizer(ngram_range=(1, 2), stop_words=STOPWORDS, sublinear_tf=True, min_df=1)
    vec_car = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    X = hstack([vec_pal.fit_transform(textos), 0.6 * vec_car.fit_transform(textos)]).tocsr()
    config.MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"frags": frags, "vec_pal": vec_pal, "vec_car": vec_car, "X": X}, INDICE, compress=3)
    return len(frags)


_cache: dict | None = None


def _indice() -> dict:
    global _cache
    if _cache is None:
        if not INDICE.exists():
            construir_indice()
        _cache = joblib.load(INDICE)
    return _cache


def buscar(consulta: str, k: int = 4, umbral: float = 0.04) -> list[dict]:
    """Devuelve los k fragmentos más relevantes con su puntaje de similitud coseno."""
    idx = _indice()
    q = _norm(consulta)
    vq = hstack([idx["vec_pal"].transform([q]), 0.6 * idx["vec_car"].transform([q])]).tocsr()
    # Normalización L2 para que el producto punto sea similitud coseno
    def _l2(m):
        n = np.sqrt(m.multiply(m).sum(axis=1)).A1
        n[n == 0] = 1
        return m.multiply(1 / n[:, None]).tocsr()
    sims = (_l2(idx["X"]) @ _l2(vq).T).toarray().ravel()
    orden = np.argsort(-sims)[:k]
    return [{"texto": idx["frags"][i].texto, "documento": idx["frags"][i].documento,
             "seccion": idx["frags"][i].seccion, "fuente": idx["frags"][i].fuente,
             "similitud": round(float(sims[i]), 3)}
            for i in orden if sims[i] >= umbral]
