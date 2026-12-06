"""
Valutazione dell'output della pipeline contro la chiave attesa (ground_truth.json).

Da lanciare DOPO prova_finale_llm_finale.py. Legge:
  - output/analysis_results.json
  - output/cross_document_findings.json
  - output/theme_coverage.json
e produce output/evaluation.json e output/evaluation.md.

Formato di ground_truth.json:
{
  "documents": {"<file>": {"category": "...", "expected_insights": ["...", "..."]}},
  "anomalies": [{"id": "A1", "description": "..."}],
  "expected_themes": {"<Tema>": ["<file>", ...]}          (opzionale)
}
"""
import json
from typing import Dict, List

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import JsonOutputParser

from prova_finale_llm_finale import get_llm, BASE_FOLDER, OUTPUT_FOLDER

GROUND_TRUTH_PATH = BASE_FOLDER / "ground_truth.json"


def load(name: str):
    path = OUTPUT_FOLDER / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(num: int, den: int) -> str:
    return f"{num}/{den} ({num / den:.0%})" if den else "n/d"


def judge(llm, produced: str, expected: Dict[str, str]) -> Dict[str, bool]:
    """LLM come giudice: per ogni elemento atteso dice se è presente nell'output
    (lo stesso fatto può essere scritto con parole diverse). Una chiamata per gruppo."""
    if not expected:
        return {}
    expected_txt = "\n".join(f"{k}: {v}" for k, v in expected.items())
    response = llm.chat_model.invoke([
        SystemMessage(content=(
            "Sei un valutatore rigoroso. Rispondi ESCLUSIVAMENTE con un oggetto JSON "
            "che associa ogni id a true o false, es. {\"I1\": true, \"I2\": false}."
        )),
        HumanMessage(content=(
            f"OUTPUT DEL SISTEMA:\n\"\"\"\n{produced}\n\"\"\"\n\n"
            f"ELEMENTI ATTESI:\n{expected_txt}\n\n"
            "Per ogni elemento atteso rispondi true solo se l'output contiene la stessa "
            "informazione, con numeri e fatti coerenti. Un accenno generico non basta."
        )),
    ])
    try:
        verdicts = JsonOutputParser().parse(response.content)
    except Exception:
        verdicts = {}
    if not isinstance(verdicts, dict):
        verdicts = {}
    # Un id che il giudice non restituisce conta come non trovato
    return {k: bool(verdicts.get(k, False)) for k in expected}


def main() -> None:
    gt = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    analyses = {a["file_name"]: a for a in (load("analysis_results.json") or [])}
    findings = load("cross_document_findings.json") or []
    coverage: Dict[str, List[str]] = load("theme_coverage.json") or {}
    llm = get_llm()

    report = {"documents": {}, "anomalies": {}, "themes": {}}

    # 1) Categoria e insight per documento
    cat_ok = ins_found = ins_total = 0
    for fname, exp in gt["documents"].items():
        a = analyses.get(fname, {})
        cat_match = a.get("category") == exp["category"]
        cat_ok += cat_match

        insights = {f"I{i + 1}": t for i, t in enumerate(exp.get("expected_insights", []))}
        produced = json.dumps(a, ensure_ascii=False)
        verdicts = judge(llm, produced, insights)
        found = sum(verdicts.values())
        ins_found += found
        ins_total += len(insights)

        report["documents"][fname] = {
            "expected_category": exp["category"],
            "predicted_category": a.get("category"),
            "insight_recall": pct(found, len(insights)),
            "missed_insights": [insights[k] for k, v in verdicts.items() if not v],
        }
        print(f"- {fname:42s} categoria {'OK' if cat_match else 'NO'}  insight {pct(found, len(insights))}")

    # 2) Anomalie: cercate nelle criticità dei singoli documenti e nella verifica incrociata
    anomalies = {x["id"]: x["description"] for x in gt.get("anomalies", [])}
    produced_issues = "\n".join(
        [f"[{f}] {c}" for f, a in analyses.items() for c in a.get("critical_issues", [])]
        + [f"[incrociata] {x.get('description', '')} -- {x.get('evidence', '')}" for x in findings]
    )
    verdicts = judge(llm, produced_issues, anomalies)
    report["anomalies"] = {k: {"expected": anomalies[k], "found": v} for k, v in verdicts.items()}
    anom_found = sum(verdicts.values())

    # 3) Copertura dei temi
    n_docs = len(analyses)
    for theme, included in coverage.items():
        entry = {"included": included, "coverage": pct(len(included), n_docs)}
        expected = gt.get("expected_themes", {}).get(theme)
        if expected:
            entry["missing"] = [f for f in expected if f not in included]
        report["themes"][theme] = entry

    report["summary"] = {
        "category_accuracy": pct(cat_ok, len(gt["documents"])),
        "insight_recall": pct(ins_found, ins_total),
        "anomaly_recall": pct(anom_found, len(anomalies)),
    }

    (OUTPUT_FOLDER / "evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["summary"]
    md = [
        "# Valutazione del sistema", "",
        "| Metrica | Risultato |", "|---|---|",
        f"| Accuratezza categoria | {s['category_accuracy']} |",
        f"| Recall insight attesi | {s['insight_recall']} |",
        f"| Recall anomalie piantate | {s['anomaly_recall']} |",
        "", "## Anomalie",
        *[f"- {k} {'trovata' if v['found'] else 'NON trovata'}: {v['expected']}"
          for k, v in report["anomalies"].items()],
        "", "## Copertura dei temi", "",
        "| Tema | Documenti inclusi | Attesi mancanti |", "|---|---|---|",
        *[f"| {t} | {v['coverage']} | {', '.join(v.get('missing', [])) or '-'} |"
          for t, v in report["themes"].items()],
    ]
    (OUTPUT_FOLDER / "evaluation.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n--- Valutazione ---")
    print(f"Accuratezza categoria : {s['category_accuracy']}")
    print(f"Recall insight attesi : {s['insight_recall']}")
    print(f"Recall anomalie       : {s['anomaly_recall']}")
    print(f"Dettaglio in: {OUTPUT_FOLDER / 'evaluation.md'}")


if __name__ == "__main__":
    main()
