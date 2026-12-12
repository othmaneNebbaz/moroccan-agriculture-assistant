import os
import re
import time
from pathlib import Path

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError
from ragas.embeddings import GoogleEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from rag import query_rag_with_context

BACKEND_DIR = Path(__file__).resolve().parent
ENV_PATH = BACKEND_DIR / ".env"
OUTPUT_CSV = BACKEND_DIR / "ragas_benchmark.csv"

SLEEP_SECONDS = float(os.getenv("EVAL_SLEEP_SECONDS", "4.0"))
MAX_RETRIES = int(os.getenv("EVAL_MAX_RETRIES", "5"))

# Jeu de test initial basé sur des documents réellement présents dans ChromaDB
test_cases = [
    {
        "question": "Quel était l'effectif des bovins femelles au Maroc en 2020 ?",
        "ground_truth": (
            "En 2020, l'effectif de Bovins Femelles (Cheptel Bovins) au Maroc "
            "était de 2337.9276 milliers de têtes."
        ),
    },
    {
        "question": "Combien d'ovins femelles comptait le cheptel marocain en 2020 ?",
        "ground_truth": (
            "En 2020, l'effectif de Ovins Femelles (Cheptel Ovins) au Maroc "
            "était de 15015.0559 milliers de têtes."
        ),
    },
    {
        "question": (
            "Quelle était la production d'oranges Maroc late au Maroc "
            "pendant la saison agricole 2010/2011 ?"
        ),
        "ground_truth": (
            "Pendant la saison agricole 2010/2011, la production de Orange Maroc late "
            "(filière Agrumes) au Maroc était de 414549.44 tonnes."
        ),
    },
    {
        "question": (
            "Quelle était la production de lentilles au Maroc "
            "lors de la saison agricole 2010/2011 ?"
        ),
        "ground_truth": (
            "Pendant la saison agricole 2010/2011, la production de Lentille "
            "(filière Légumineuses) au Maroc était de 45438.7 tonnes."
        ),
    },
    {
        "question": (
            "Quelle était la moyenne des précipitations nationales au Maroc "
            "pendant la saison agricole 2019/20 ?"
        ),
        "ground_truth": (
            "Pendant la saison agricole 2019/20, dans le secteur Agriculture, "
            "l'indicateur Moyenne des précipitations nationales était de 255.6 mm."
        ),
    },
]


def _extract_retry_seconds(exc: Exception) -> float | None:
    match = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", str(exc), re.IGNORECASE)
    if match:
        return float(match.group(1)) + 1.5
    return None


def _is_rate_limit_error(exc: BaseException) -> bool:
    current: BaseException | None = exc
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, ClientError) and getattr(current, "code", None) == 429:
            return True
        msg = str(current)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "rate-limits" in msg:
            return True
        current = current.__cause__ or current.__context__
    return False


def score_with_retry(score_fn, **kwargs) -> float | None:
    """Exécute une métrique Ragas avec gestion des erreurs 429 et pause."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = score_fn(**kwargs).value
            if SLEEP_SECONDS > 0:
                time.sleep(SLEEP_SECONDS)
            return result
        except Exception as exc:
            if _is_rate_limit_error(exc) and attempt < MAX_RETRIES:
                wait_s = _extract_retry_seconds(exc) or min(65.0, 15.0 * attempt)
                print(
                    f"   [429 Quota] Pause de {wait_s:.1f}s avant nouvelle tentative "
                    f"({attempt}/{MAX_RETRIES})..."
                )
                time.sleep(wait_s)
                continue
            print(f"   [Erreur métrique] {type(exc).__name__}: {exc}")
            return None


def build_ragas_judge() -> tuple:
    """Charge GEMINI_API_KEY et configure le LLM juge et les embeddings Ragas."""
    load_dotenv(ENV_PATH)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "La clé GEMINI_API_KEY est manquante ou invalide dans backend/.env."
        )

    client = genai.Client(api_key=api_key)
    evaluator_llm = llm_factory("gemini-3.5-flash-lite", provider="google", client=client)
    evaluator_embeddings = GoogleEmbeddings(
        client=client,
        model="gemini-embedding-001",
    )
    return evaluator_llm, evaluator_embeddings


def collect_rag_outputs(cases: list[dict]) -> Dataset:
    """Interroge le pipeline RAG pour chaque question et construit un Dataset HuggingFace."""
    records = []
    for idx, case in enumerate(cases, start=1):
        question = case["question"]
        print(f"[{idx}/{len(cases)}] Interrogation du pipeline RAG : {question}")
        answer, contexts = query_rag_with_context(question)
        records.append(
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": case["ground_truth"],
            }
        )
        if SLEEP_SECONDS > 0:
            time.sleep(min(SLEEP_SECONDS, 2.0))
    return Dataset.from_list(records)


def run_benchmark() -> pd.DataFrame:
    """Exécute l'évaluation Ragas, affiche les scores et sauvegarde le CSV."""
    evaluator_llm, evaluator_embeddings = build_ragas_judge()
    dataset = collect_rag_outputs(test_cases)

    faithfulness_metric = Faithfulness(llm=evaluator_llm)
    answer_relevancy_metric = AnswerRelevancy(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )
    context_precision_metric = ContextPrecision(llm=evaluator_llm)
    context_recall_metric = ContextRecall(llm=evaluator_llm)

    rows = []
    for idx, sample in enumerate(dataset, start=1):
        question = sample["user_input"]
        response = sample["response"]
        contexts = sample["retrieved_contexts"]
        reference = sample["reference"]

        print(f"[{idx}/{len(dataset)}] Évaluation Ragas : {question}")
        faithfulness = score_with_retry(
            faithfulness_metric.score,
            user_input=question,
            response=response,
            retrieved_contexts=contexts,
        )
        answer_relevancy = score_with_retry(
            answer_relevancy_metric.score,
            user_input=question,
            response=response,
        )
        context_precision = score_with_retry(
            context_precision_metric.score,
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts,
        )
        context_recall = score_with_retry(
            context_recall_metric.score,
            user_input=question,
            retrieved_contexts=contexts,
            reference=reference,
        )

        rows.append(
            {
                "question": question,
                "ground_truth": reference,
                "answer": response,
                "contexts_count": len(contexts),
                "contexts": " | ".join(contexts),
                "faithfulness": faithfulness,
                "answer_relevancy": answer_relevancy,
                "context_precision": context_precision,
                "context_recall": context_recall,
            }
        )

        # Sauvegarde intermédiaire pour ne pas perdre les lignes déjà évaluées
        pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    results_df = pd.DataFrame(rows)
    metric_cols = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    print("\n=== Résultats détaillés par question ===")
    display_cols = ["question", *metric_cols]
    print(results_df[display_cols].to_string(index=False))

    print("\n=== Scores moyens Ragas ===")
    summary_df = results_df[metric_cols].mean(numeric_only=True).to_frame(name="score_moyen")
    print(summary_df.to_string())

    print(f"\nBenchmark sauvegardé dans : {OUTPUT_CSV}")
    return results_df


if __name__ == "__main__":
    run_benchmark()