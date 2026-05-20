"""Markdown report generation for router diagnostics."""

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


def write_diagnosis_report(
    output_dir: Path,
    training_variant_summary: pd.DataFrame,
    score_correlation: pd.DataFrame,
    benchmark_similarity: pd.DataFrame,
    random_summary: pd.DataFrame,
    embedding_summary: pd.DataFrame,
    similarity_weight_summary: pd.DataFrame,
    nearest_neighbors: pd.DataFrame,
) -> None:
    """Write a report-ready Markdown diagnostic summary."""
    report_score_correlation = _report_score_correlation(score_correlation)
    lines = [
        "# Router Diagnostics",
        "",
        f"Generated at: {datetime.now(UTC).isoformat()}",
        "",
        "## Key Findings",
        "",
        *_finding_lines(
            training_variant_summary,
            score_correlation,
            benchmark_similarity,
            random_summary,
        ),
        "",
        "## Training Variant Summary",
        "",
        _markdown_table(training_variant_summary),
        "",
        "## Score Ranking Quality",
        "",
        _markdown_table(report_score_correlation),
        "",
        "## Benchmark Similarity",
        "",
        _markdown_table(benchmark_similarity),
        "",
        "## Embedding and Similarity Diagnostics",
        "",
        *_embedding_similarity_lines(
            embedding_summary=embedding_summary,
            similarity_weight_summary=similarity_weight_summary,
            nearest_neighbors=nearest_neighbors,
        ),
        "",
        "## Random Baseline Seeds",
        "",
        _markdown_table(random_summary),
        "",
    ]
    with (output_dir / "diagnosis_report.md").open("w", encoding="utf-8") as output_file:
        output_file.write("\n".join(lines))


def _finding_lines(
    training_variant_summary: pd.DataFrame,
    score_correlation: pd.DataFrame,
    benchmark_similarity: pd.DataFrame,
    random_summary: pd.DataFrame,
) -> list[str]:
    """Return concise, data-grounded report findings."""
    lines: list[str] = []
    lines.append(_similarity_finding(benchmark_similarity))
    lines.append(_score_separation_finding(score_correlation))
    lines.append(_random_finding(random_summary))
    lines.append(_judge_imbalance_finding(training_variant_summary))
    lines.append(_likely_explanation(training_variant_summary, score_correlation))
    return [f"- {line}" for line in lines]


def _report_score_correlation(score_correlation: pd.DataFrame) -> pd.DataFrame:
    """Keep a compact score-correlation table for the Markdown report."""
    if score_correlation.empty:
        return score_correlation
    random_seed_mask = (
        score_correlation["router_name"].eq("random")
        & score_correlation["training_variant"].astype(str).str.startswith("seed_")
    )
    return score_correlation[~random_seed_mask].copy()


def _embedding_similarity_lines(
    embedding_summary: pd.DataFrame,
    similarity_weight_summary: pd.DataFrame,
    nearest_neighbors: pd.DataFrame,
) -> list[str]:
    """Return the report section for embedding and official SW-weight health."""
    return [
        f"- Embedding dimensions: {_dimension_answer(embedding_summary)}",
        f"- Zero/NaN/duplicate checks: {_embedding_health_answer(embedding_summary)}",
        f"- Nearest-neighbor semantics: {_nearest_neighbor_answer(nearest_neighbors)}",
        f"- Weight locality: {_weight_locality_answer(similarity_weight_summary)}",
        f"- Score-collapse attribution: {_score_collapse_answer(similarity_weight_summary)}",
        "- Detailed artifacts: `embedding_summary.csv`, `similarity_weight_summary.csv`, "
        "`nearest_neighbors.csv`, `nearest_neighbor_examples.md`, and embedding plots under `plots/`.",
    ]


def _dimension_answer(embedding_summary: pd.DataFrame) -> str:
    """Answer whether train/eval embedding dimensions are consistent."""
    if embedding_summary.empty:
        return "unavailable because no embedding summary rows were produced."
    dimensions = sorted(
        {
            int(value)
            for value in embedding_summary["embedding_dim"].dropna().tolist()
            if int(value) > 0
        }
    )
    if len(dimensions) == 1:
        return f"consistent across train/eval sources at dimension {dimensions[0]}."
    return f"inconsistent dimensions detected: {dimensions}."


def _embedding_health_answer(embedding_summary: pd.DataFrame) -> str:
    """Answer whether embedding sources contain obvious health problems."""
    if embedding_summary.empty:
        return "unavailable because no embedding summary rows were produced."
    zero_count = int(embedding_summary["zero_vector_count"].fillna(0).sum())
    nan_count = int(embedding_summary["nan_count"].fillna(0).sum())
    duplicate_count = int(embedding_summary["duplicate_embedding_count"].fillna(0).sum())
    if zero_count == 0 and nan_count == 0 and duplicate_count == 0:
        return "no zero vectors, NaN values, or exact duplicate embeddings were found."
    return (
        f"found zero_vectors={zero_count}, nan_values={nan_count}, "
        f"duplicate_embeddings={duplicate_count}."
    )


def _nearest_neighbor_answer(nearest_neighbors: pd.DataFrame) -> str:
    """Answer nearest-neighbor semantic quality using exported examples and lexical overlap."""
    if nearest_neighbors.empty:
        return "unavailable because nearest-neighbor rows were not produced."
    top1 = nearest_neighbors[nearest_neighbors["rank"] == 1].copy()
    if top1.empty:
        return "unavailable because no rank-1 nearest neighbors were produced."
    top1_similarity = float(top1["similarity"].astype(float).mean())
    lexical_overlap = _mean_prompt_overlap(top1)
    if lexical_overlap >= 0.08:
        overlap_text = "lexical overlap is non-trivial"
    else:
        overlap_text = "lexical overlap is low, so manual semantic review matters"
    return (
        f"rank-1 mean cosine is {top1_similarity:.4f}; {overlap_text} "
        f"(mean token Jaccard {lexical_overlap:.4f}). See `nearest_neighbor_examples.md`."
    )


def _weight_locality_answer(similarity_weight_summary: pd.DataFrame) -> str:
    """Answer whether official SW weights are local or diffuse."""
    if similarity_weight_summary.empty:
        return "unavailable because no similarity-weight rows were produced."
    top1 = float(similarity_weight_summary["top1_weight_share"].astype(float).mean())
    top10 = float(similarity_weight_summary["top10_weight_share"].astype(float).mean())
    top100 = float(similarity_weight_summary["top100_weight_share"].astype(float).mean())
    top1000 = float(similarity_weight_summary["top1000_weight_share"].astype(float).mean())
    ess = float(similarity_weight_summary["effective_sample_size"].astype(float).mean())
    if top100 < 0.10 and ess > 1000:
        locality = "diffuse/global rather than strongly local"
    elif top10 > 0.20:
        locality = "strongly local"
    else:
        locality = "moderately local"
    return (
        f"weights look {locality}: mean top-1={top1:.4f}, top-10={top10:.4f}, "
        f"top-100={top100:.4f}, top-1000={top1000:.4f}, ESS={ess:.1f}."
    )


def _score_collapse_answer(similarity_weight_summary: pd.DataFrame) -> str:
    """Attribute SW score collapse to weight uniformity or transfer signal."""
    if similarity_weight_summary.empty:
        return "unavailable because no similarity-weight rows were produced."
    top100 = float(similarity_weight_summary["top100_weight_share"].astype(float).mean())
    ess = float(similarity_weight_summary["effective_sample_size"].astype(float).mean())
    max_similarity = float(similarity_weight_summary["max_similarity"].astype(float).mean())
    if top100 < 0.10 and ess > 1000:
        return (
            "embedding/weight uniformity is a plausible contributor because official SW weights "
            f"spread mass broadly (mean top-100 share {top100:.4f}, ESS {ess:.1f}, "
            f"mean max cosine {max_similarity:.4f})."
        )
    return (
        "weight concentration is not obviously uniform enough to explain collapse alone; "
        f"lack of transfer signal or tier-level Elo aggregation remains likely "
        f"(mean top-100 share {top100:.4f}, ESS {ess:.1f}, mean max cosine {max_similarity:.4f})."
    )


def _mean_prompt_overlap(rows: pd.DataFrame) -> float:
    """Return mean token Jaccard overlap between eval prompts and rank-1 train prompts."""
    overlaps: list[float] = []
    for _, row in rows.iterrows():
        eval_tokens = _prompt_tokens(str(row["eval_prompt"]))
        train_tokens = _prompt_tokens(str(row["train_prompt"]))
        if not eval_tokens and not train_tokens:
            overlaps.append(0.0)
            continue
        union = eval_tokens | train_tokens
        if not union:
            overlaps.append(0.0)
            continue
        overlaps.append(len(eval_tokens & train_tokens) / len(union))
    if not overlaps:
        return 0.0
    return float(sum(overlaps) / len(overlaps))


def _prompt_tokens(text: str) -> set[str]:
    """Return coarse content tokens for prompt-overlap diagnostics."""
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "for",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "which",
    }
    tokens = {
        token.strip(".,:;!?()[]{}\"'").lower()
        for token in text.split()
    }
    return {token for token in tokens if len(token) >= 3 and token not in stopwords}


def _similarity_finding(benchmark_similarity: pd.DataFrame) -> str:
    """Summarize whether augmentation improved benchmark similarity."""
    findings: list[str] = []
    for dataset, augmented_variant in {"mmlu": "arena_gold", "gsm8k": "arena_judge"}.items():
        base_row = _single_row(benchmark_similarity, dataset, "arena")
        augmented_row = _single_row(benchmark_similarity, dataset, augmented_variant)
        if base_row is None or augmented_row is None:
            continue
        delta = float(augmented_row["mean"]) - float(base_row["mean"])
        direction = "increased" if delta > 0 else "did not increase"
        findings.append(f"{dataset.upper()} {direction} with {augmented_variant} (mean max-cos delta {delta:+.4f})")
    if not findings:
        return "Benchmark similarity comparison was unavailable."
    return "Benchmark similarity: " + "; ".join(findings) + "."


def _score_separation_finding(score_correlation: pd.DataFrame) -> str:
    """Summarize SW score separation between helpful and harmful samples."""
    sw_rows = score_correlation[score_correlation["router_name"] == "sw_ranking"]
    if sw_rows.empty:
        return "SW-ranking score separation was unavailable."
    mean_delta = sw_rows["helpful_minus_harmful"].dropna().astype(float).mean()
    mean_auroc = sw_rows["auroc_strong_helpful"].dropna().astype(float).mean()
    return (
        "SW-ranking score separation: average helpful-minus-harmful score "
        f"{mean_delta:+.4f}; average AUROC {mean_auroc:.4f}."
    )


def _random_finding(random_summary: pd.DataFrame) -> str:
    """Summarize random seed variance."""
    if random_summary.empty:
        return "Multi-seed random diagnostics were unavailable."
    auroc_ci = random_summary["auroc_ci_width"].dropna().astype(float)
    if auroc_ci.empty:
        return "Random single-seed variance could not be estimated."
    return (
        "Random baseline: multi-seed AUROC 95% CI width averages "
        f"{auroc_ci.mean():.4f}, so single-seed random curves can be noisy on finite evaluation sets."
    )


def _judge_imbalance_finding(training_variant_summary: pd.DataFrame) -> str:
    """Summarize D_judge outcome balance from full pairwise data."""
    row = training_variant_summary[
        training_variant_summary["training_variant"] == "arena_judge"
    ]
    if row.empty:
        return "D_judge label imbalance could not be inspected."
    model_a_rate = float(row.iloc[0]["model_a_win_rate"])
    model_b_rate = float(row.iloc[0]["model_b_win_rate"])
    tie_rate = float(row.iloc[0]["tie_rate"])
    return (
        "D_arena + D_judge full pairwise outcomes: "
        f"model_a_wins={model_a_rate:.1%}, model_b_wins={model_b_rate:.1%}, ties={tie_rate:.1%}."
    )


def _likely_explanation(
    training_variant_summary: pd.DataFrame,
    score_correlation: pd.DataFrame,
) -> str:
    """Return a likely explanation for underwhelming SW-ranking behavior."""
    del training_variant_summary
    sw_rows = score_correlation[score_correlation["router_name"] == "sw_ranking"]
    if sw_rows.empty:
        return "Likely explanation: SW-ranking requires further score diagnostics before attribution."
    mean_delta = sw_rows["helpful_minus_harmful"].dropna().astype(float).mean()
    if mean_delta <= 0:
        return (
            "Likely explanation: SW-ranking scores are not consistently higher on strong-helpful "
            "samples than strong-harmful samples, so threshold sweeps cannot recover the oracle ordering."
        )
    return (
        "Likely explanation: official weighted-Elo SW-ranking has some helpful/harmful "
        "separation, but finite-sample variance and augmentation label/domain effects may "
        "be limiting curve quality."
    )


def _single_row(
    dataframe: pd.DataFrame,
    dataset: str,
    training_variant: str,
) -> pd.Series | None:
    """Return one matching row or None."""
    matching = dataframe[
        (dataframe["dataset"] == dataset)
        & (dataframe["training_variant"] == training_variant)
    ]
    if matching.empty:
        return None
    return matching.iloc[0]


def _markdown_table(dataframe: pd.DataFrame) -> str:
    """Render a dataframe as a compact Markdown table."""
    if dataframe.empty:
        return "_No rows._"
    columns = [str(column) for column in dataframe.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in dataframe.iterrows():
        values = [_format_value(row[column]) for column in dataframe.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _format_value(value: object) -> str:
    """Format scalar values for Markdown."""
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
