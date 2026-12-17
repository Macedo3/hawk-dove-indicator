"""
Sentiment Classifier - com pesos léxicos derivados do LLM.

Processamento incremental com entradas em input/, anotacoes em cache/
e resultados em output/. Configuracao privada somente via ambiente ou .env local.

Uso:
  python sentiment_classifier.py            # incremental
  python sentiment_classifier.py --force    # re-anota tudo
  python sentiment_classifier.py --faiss    # tambem (re)cria FAISS
"""

import argparse
import json
import math
import re
import time
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import requests

from config import (
    ANNOTATIONS_JSON,
    COMUNICADOS_JSON,
    EMB_BASE_URL,
    EMB_MODEL,
    API_KEY,
    EVA_BASE_URL,
    EVA_MODEL,
    EVA_USER,
    EVA_USER_TYPE,
    FAISS_INDEX_PATH,
    API_KEY,
    PLOT_PATH,
    SCORES_JSON,
    STRUCTURAL_ANALYSIS_JSON,
    WEIGHTS_JSON,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="COPOM Sentiment Classifier")
    p.add_argument("--force", action="store_true", help="Re-anota todos os comunicados (ignora cache)")
    p.add_argument("--faiss", action="store_true", help="(Re)cria índice FAISS para RAG")
    p.add_argument("--sleep", type=float, default=0.8, help="Pausa entre chamadas à EVA (s)")
    return p.parse_args()


def _eva_headers() -> Dict[str, str]:
    return {
        "x-api-key": API_KEY,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def call_eva_completion(prompt_text: str) -> str:
    body = {
        "user": EVA_USER,
        "user_type": XXXX,
        "content": prompt_text,
        "model": EVA_MODEL,
    }
    url = f"{EVA_BASE_URL.rstrip('/')}/chat/completion/test"
    try:
        resp = requests.post(url, headers=_eva_headers(), json=body, timeout=120)
    except requests.RequestException:
        raise RuntimeError("Falha na conexao com a EVA; verifique a configuracao local.") from None
    if resp.status_code >= 400:
        raise RuntimeError(f"EVA retornou HTTP {resp.status_code}.")
    try:
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise TypeError
        return content
    except (ValueError, KeyError, IndexError, TypeError):
        raise RuntimeError("Resposta da EVA em formato inesperado.") from None


def load_comunicados(path: Path) -> List[Dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
        return [data] if isinstance(data, dict) else data
    except json.JSONDecodeError:
        pass
    fixed = raw.replace("}\n{", "},{").replace("}\r\n{", "},{")
    if not fixed.startswith("["):
        fixed = "[" + fixed
    if not fixed.endswith("]"):
        fixed += "]"
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass
    rows = []
    for line in raw.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def normalize_df(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["dataReferencia", "texto"]).copy()
    df["data"] = pd.to_datetime(df["dataReferencia"], errors="coerce")
    df = df.dropna(subset=["data"]).sort_values("data")
    df = df.drop_duplicates(subset=["data"], keep="last").reset_index(drop=True)
    return df[["data", "texto"]]


def load_annotation_cache(path: Path) -> Dict[str, Dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


_SENT_RE = re.compile(r'(?<=[\.\?\!\;:])\s+(?=[A-ZÁÂÃÀÉÊÍÓÔÕÚÜÇ0-9""(])')


def split_sentences(text: str, min_tokens: int = 4) -> List[str]:
    parts = _SENT_RE.split(text.strip().replace("\n", " "))
    return [s.strip(' """') for s in parts if s.strip() and len(s.split()) >= min_tokens]


ANCHORS = """
Âncoras de calibração (guia heurístico, não ground truth):
- 2020-03-18: comunicado claramente expansionista (forward guidance) → score ~ -0.8
- 2021-05-05: sinalização firme de alta de juros, inflação persistente → score ~ +0.7
- 2023-08-02: início de ciclo de cortes, linguagem mais dovish → score ~ -0.3
"""

PROMPT_TEMPLATE = """
Você é um especialista em comunicação do COPOM. Para CADA SENTENÇA abaixo, faça duas coisas:

1) Classifique a sentença em uma das classes:
- "hawk"   : tom contracionista, ênfase em inflação alta/persistente, riscos altistas, aperto monetário ou viés a subir juros, fiscal desancorado.
- "dove"   : tom expansionista, ênfase em desinflação, hiato ocioso, fragilidade da atividade, afrouxamento ou viés a cortar juros.
- "neutral": informativa/operacional/ambígua; não desloca claramente o policy stance.
- "out"    : fora do tema de política monetária ou condições macroeconômicas.

2) Identifique, se houver, os principais adjetivos/expressões que tornam a sentença mais hawkish ou dovish.
Para cada um desses "sinais", atribua:
- "tipo"  : "hawk" ou "dove"
- "trecho": a expressão curta original em português
- "peso"  : número entre 0 e 1 (float), onde:
            0.1-0.3 → sinal fraco
            0.4-0.6 → sinal moderado
            0.7-1.0 → sinal forte/muito claro

Use "sinais" somente quando a sentença tiver conteúdo minimamente hawkish ou dovish.
Sentenças neutras geralmente terão "sinais": [].

⚠️ REGRA ESPECIAL — SENTENÇA FORMAL DE DECISÃO ⚠️
Sentenças que APENAS descrevem a decisão mecânica (ex: "O Comitê decidiu elevar/reduzir/manter a taxa ...") devem ser classificadas como "neutral" com "sinais": [].

📌 REGRA ESPECÍFICA — BALANÇO DE RISCOS
- Predominam riscos de ALTA para inflação → "hawk", sinais peso 0.6-1.0
- Predominam riscos de BAIXA para inflação → "dove", sinais peso 0.6-1.0
- Balanço simétrico/equilibrado → "neutral" ou sinais fracos 0.1-0.3

Âncoras históricas (apenas guia de escala, NÃO rotule por data):
{anchors}

Responda SOMENTE em JSON:
{{
  "sentencas": [
    {{
      "idx": <int>,
      "texto": "<sentença original>",
      "classe": "<hawk|dove|neutral|out>",
      "sinais": [
        {{"tipo": "<hawk|dove>", "trecho": "<expressão>", "peso": <float 0-1>}}
      ]
    }}
  ]
}}

Sentenças:
---------------------------
{sentencas_formatadas}
---------------------------
"""


def classify_sentences(sents: List[str]) -> List[Dict[str, Any]]:
    if not sents:
        return []

    MAX_PER_CALL = 40
    results: List[Dict[str, Any]] = []

    for w in range(math.ceil(len(sents) / MAX_PER_CALL)):
        chunk = sents[w * MAX_PER_CALL : (w + 1) * MAX_PER_CALL]
        linhas = "\n".join(f"{i+1}. {s}" for i, s in enumerate(chunk))
        prompt = PROMPT_TEMPLATE.format(anchors=ANCHORS, sentencas_formatadas=linhas)

        try:
            raw = call_eva_completion(prompt)
        except Exception as exc:
            print(f"  [WARN] EVA call falhou na janela {w} ({type(exc).__name__}).")
            continue

        items = _parse_llm_response(raw)

        for it in items:
            idx_local = max(0, int(it.get("idx", 1)) - 1)
            if idx_local < len(chunk):
                it["idx"] = w * MAX_PER_CALL + idx_local + 1
            else:
                it["idx"] = w * MAX_PER_CALL + 1

            it["classe"] = _norm_class(it.get("classe"))
            if not it.get("texto") and 0 <= (it["idx"] - 1) < len(sents):
                it["texto"] = sents[it["idx"] - 1]
            it["sinais"] = _norm_signals(it.get("sinais"))
            results.append(it)

    return results


def _parse_llm_response(raw: str) -> list:
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj.get("sentencas", []) or []
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1)).get("sentencas", []) or []
        except json.JSONDecodeError:
            pass
    return []


def _norm_class(c: Any) -> str:
    c = str(c).lower().strip() if c else "neutral"
    return c if c in {"hawk", "dove", "neutral", "out"} else "neutral"


def _norm_signals(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out = []
    for sig in raw:
        if not isinstance(sig, dict):
            continue
        tipo = str(sig.get("tipo", "")).lower().strip()
        if tipo not in {"hawk", "dove"}:
            continue
        trecho = str(sig.get("trecho", "")).strip()
        if not trecho:
            continue
        try:
            peso = max(0.0, min(1.0, float(sig.get("peso", 0.0))))
        except (ValueError, TypeError):
            peso = 0.0
        out.append({"tipo": tipo, "trecho": trecho, "peso": peso})
    return out


def annotate_incremental(
    df: pd.DataFrame,
    cache: Dict[str, Dict[str, Any]],
    sleep_s: float = 0.8,
) -> Dict[str, Dict[str, Any]]:
    """Anota apenas comunicados cujas datas NÃO estão no cache."""
    new_count = 0
    for row in df.itertuples(index=False):
        dt = row.data.strftime("%Y-%m-%d")
        if dt in cache:
            continue
        texto = str(row.texto).replace("\n", " ").strip()
        sents = split_sentences(texto)
        classifs = classify_sentences(sents)
        cache[dt] = {"sentences": classifs}
        new_count += 1
        time.sleep(sleep_s)

    print(f"  → {new_count} comunicado(s) novo(s) anotado(s) via LLM")
    print(f"  → {len(cache) - new_count} comunicado(s) carregados do cache")
    return cache


def compute_global_weights(annotations: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    hawk_w, dove_w = [], []
    for doc in annotations.values():
        for sent in doc.get("sentences", []):
            for sig in sent.get("sinais", []):
                try:
                    peso = float(sig["peso"])
                except (KeyError, ValueError, TypeError):
                    continue
                if sig.get("tipo") == "hawk":
                    hawk_w.append(peso)
                elif sig.get("tipo") == "dove":
                    dove_w.append(peso)
    return {
        "p_hawk": mean(hawk_w) if hawk_w else 1.0,
        "p_dove": mean(dove_w) if dove_w else 1.0,
    }


def compute_scores(
    annotations: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    scores = {}
    for dt, doc in annotations.items():
        sents = doc.get("sentences", [])
        n_h = sum(1 for s in sents if s.get("classe") == "hawk")
        n_d = sum(1 for s in sents if s.get("classe") == "dove")
        n_n = sum(1 for s in sents if s.get("classe") == "neutral")
        denom = n_h + n_d + n_n

        hawk_w = [float(sig["peso"]) for s in sents for sig in s.get("sinais", []) if sig.get("tipo") == "hawk"]
        dove_w = [float(sig["peso"]) for s in sents for sig in s.get("sinais", []) if sig.get("tipo") == "dove"]
        p_hawk = mean(hawk_w) if hawk_w else 1.0
        p_dove = mean(dove_w) if dove_w else 1.0

        score = (p_hawk * n_h - p_dove * n_d) / denom if denom else 0.0
        score = max(-1.0, min(1.0, score))
        scores[dt] = {"score_final": score, "n_hawk": n_h, "n_dove": n_d, "n_neutral": n_n}
    return scores


def plot_history(scores: Dict[str, Any], save_path: Path) -> None:
    if not scores:
        print("Nada para plotar.")
        return

    plot_start = pd.Timestamp("2016-08-01")

    df = (
        pd.DataFrame(
            [{"data": pd.to_datetime(k), "score": float(v["score_final"])} for k, v in scores.items()]
        )
        .dropna(subset=["data"])
        .sort_values("data")
        .reset_index(drop=True)
    )

    df = df[df["data"] >= plot_start].reset_index(drop=True)

    if df.empty:
        print("Nada para plotar no período a partir de Aug-2016.")
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df["data"], df["score"], marker="o", linewidth=1.8, label="Score Hawk/Dove")
    ax.axhline(0, color="gray", linewidth=1.4)
    ax.fill_between(df["data"], df["score"], 0, where=(df["score"] >= 0), alpha=0.10, label="Hawk (>=0)")
    ax.fill_between(df["data"], df["score"], 0, where=(df["score"] <= 0), alpha=0.10, label="Dove (<0)")

    step = max(1, len(df) // 15)
    ax.set_xticks(df["data"].iloc[::step])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%Y"))
    fig.autofmt_xdate()

    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
    ax.grid(False, axis="x")
    ax.set_ylim(-1.1, 1.1)
    ax.set_ylabel("Score (Dove < 0 < Hawk)")

    y_last = df["score"].iloc[-1]
    ax.annotate(
        f"{y_last:+.2f}",
        xy=(df["data"].iloc[-1], y_last),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7),
    )
    ax.legend(loc="upper left", frameon=False)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_faiss(df: pd.DataFrame) -> None:
    if not EMB_BASE_URL or not LLM_BUS_API_KEY:
        raise SystemExit("Configure EMB_BASE_URL e LLM_BUS_API_KEY no ambiente ou .env local.")

    from langchain_community.vectorstores import FAISS
    from langchain_openai import OpenAIEmbeddings

    emb = OpenAIEmbeddings(model=EMB_MODEL, base_url=EMB_BASE_URL, api_key=LLM_BUS_API_KEY)
    texts = df["texto"].tolist()
    metas = [{"data": d.strftime("%Y-%m-%d")} for d in df["data"]]
    vs = FAISS.from_texts(texts=texts, embedding=emb, metadatas=metas)
    vs.save_local(str(FAISS_INDEX_PATH))


STRUCTURAL_PROMPT_TEMPLATE = """
Você é um especialista em comunicação monetary policy do COPOM. Analise o comunicado abaixo e classifique-o em 4 dimensões:

1) **guidance_direction_e**: Direção do guidance
   -1 = guidance aponta para alívio / menos aperto / corte / pausa (dovish)
    0 = sem direção clara ou ambíguo
   +1 = guidance aponta para aperto / postura mais dura / continuação do ciclo (hawkish)

2) **guidance_explicitness_e**: Quão explícito é o guidance
    0 = sem guidance (comunicado não sinaliza direção)
  0.5 = guidance indireto / condicional / muito parcial ou ambíguo
    1 = guidance explícito e claro

3) **uncertainty_level_e**: Nível de incerteza mencionado
    0 = incerteza ausente ou irrelevante
    1 = incerteza leve (mencionada mas não central)
    2 = incerteza relevante (importante para o balanço de riscos)
    3 = incerteza central (eixo principal da decisão)

4) **uncertainty_change_e**: Mudança de incerteza vs. reunião anterior
   -1 = menos incerteza que no comunicado anterior
    0 = sem mudança relevante na percepção de incerteza
   +1 = mais incerteza que no comunicado anterior
   (Note: Se não houver informação suficiente para comparar, use 0)

Responda SOMENTE em JSON:
{{
  "guidance_direction_e": <-1|0|1>,
  "guidance_explicitness_e": <0|0.5|1>,
  "uncertainty_level_e": <0|1|2|3>,
  "uncertainty_change_e": <-1|0|1>,
  "justificativa": "<breve explicação dos critérios escolhidos>"
}}

Comunicado:
---------------------------
{comunicado_texto}
---------------------------
"""


def classify_structural(comunicado_texto: str) -> Dict[str, Any]:
    """Classifica guidance e incerteza nas quatro dimensoes estruturais."""
    prompt = STRUCTURAL_PROMPT_TEMPLATE.format(comunicado_texto=comunicado_texto)

    try:
        raw = call_eva_completion(prompt)
    except Exception as exc:
        print(f"  [WARN] EVA call falhou na análise estrutural ({type(exc).__name__}).")
        return {}

    return _parse_structural_response(raw)


def _parse_structural_response(raw: str) -> Dict[str, Any]:
    """Extrai JSON da resposta da EVA e normaliza valores."""
    result = {}
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            result = obj
    except json.JSONDecodeError:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if m:
            try:
                result = json.loads(m.group(1))
            except json.JSONDecodeError:
                pass

    guidance_dir = result.get("guidance_direction_e")
    if guidance_dir not in {-1, 0, 1}:
        guidance_dir = 0

    guidance_expl = result.get("guidance_explicitness_e")
    if guidance_expl not in {0, 0.5, 1}:
        guidance_expl = 0

    uncertainty_lvl = result.get("uncertainty_level_e")
    if uncertainty_lvl not in {0, 1, 2, 3}:
        uncertainty_lvl = 0

    uncertainty_chg = result.get("uncertainty_change_e")
    if uncertainty_chg not in {-1, 0, 1}:
        uncertainty_chg = 0

    return {
        "guidance_direction_e": guidance_dir,
        "guidance_explicitness_e": guidance_expl,
        "uncertainty_level_e": uncertainty_lvl,
        "uncertainty_change_e": uncertainty_chg,
        "justificativa": str(result.get("justificativa", ""))
    }


def analyze_structural_incremental(
    df: pd.DataFrame,
    cache: Dict[str, Dict[str, Any]],
    sleep_s: float = 0.8,
) -> Dict[str, Dict[str, Any]]:
    """Analisa dimensões estruturais apenas de comunicados não-cachados."""
    new_count = 0
    for row in df.itertuples(index=False):
        dt = row.data.strftime("%Y-%m-%d")
        if dt in cache:
            continue

        texto = str(row.texto).replace("\n", " ").strip()
        analysis = classify_structural(texto)
        cache[dt] = analysis
        new_count += 1
        time.sleep(sleep_s)

    print(f"  → {new_count} comunicado(s) novo(s) analisado(s) via LLM")
    print(f"  → {len(cache) - new_count} comunicado(s) carregados do cache")
    return cache


def main() -> None:
    args = parse_args()

    if not EVA_BASE_URL:
        raise SystemExit("Configure EVA_BASE_URL no ambiente ou .env local.")
    if not API_KEY:
        raise SystemExit("API_KEY não encontrada no ambiente ou .env local.")
    if not EVA_USER:
        raise SystemExit("EVA_USER não definido no ambiente ou .env local.")

    print("1) Lendo comunicados …")
    rows = load_comunicados(COMUNICADOS_JSON)
    df = normalize_df(rows)
    if df.empty:
        raise SystemExit("comunicados.json vazio ou inválido.")
    print(f"   {len(df)} comunicados válidos")

    cache: Dict[str, Dict[str, Any]] = {}
    if not args.force:
        cache = load_annotation_cache(ANNOTATIONS_JSON)
        if cache:
            print(f"   Cache carregado: {len(cache)} datas")

    print("2) Anotando sentenças (incremental) …")
    annotations = annotate_incremental(df, cache, sleep_s=args.sleep)

    print("3) Salvando anotações …")
    save_json(annotations, ANNOTATIONS_JSON)

    print("4) Carregando análises estruturais em cache …")
    struct_cache: Dict[str, Dict[str, Any]] = {}
    if not args.force:
        struct_cache = load_annotation_cache(STRUCTURAL_ANALYSIS_JSON)
        if struct_cache:
            print(f"   Cache carregado: {len(struct_cache)} datas")

    print("5) Analisando dimensões estruturais (guidance, incerteza) …")
    struct_analysis = analyze_structural_incremental(df, struct_cache, sleep_s=args.sleep)

    print("6) Salvando análises estruturais …")
    save_json(struct_analysis, STRUCTURAL_ANALYSIS_JSON)

    print("7) Calculando pesos globais …")
    weights = compute_global_weights(annotations)
    save_json(weights, WEIGHTS_JSON)
    print(f"   p_hawk={weights['p_hawk']:.3f}  p_dove={weights['p_dove']:.3f}")

    print("8) Calculando scores …")
    scores = compute_scores(annotations)
    save_json(scores, SCORES_JSON)

    print("9) Gerando gráfico …")
    plot_history(scores, PLOT_PATH)
    print(f"   → {PLOT_PATH}")

    if args.faiss:
        print("10) Criando índice FAISS …")
        build_faiss(df)
        print(f"   → {FAISS_INDEX_PATH}")

    print("Concluído")


if __name__ == "__main__":
    main()