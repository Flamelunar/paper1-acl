"""Render the same audited main-table numbers to PDF, SVG and PNG."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import math

from utils.artifacts import hash_object, sha256_file, write_json

METHODS = ("zero_shot", "ma2p", "sft", "grpo_only", "sft_grpo", "ours")
METHOD_LABELS = {"zero_shot": "Zero-shot", "sft": "SFT", "ma2p": "MA2P", "grpo_only": "GRPO-only", "sft_grpo": "SFT + GRPO", "ours": "PMM (Ours)"}
BACKBONE_LABELS = {"qwen25": "Qwen2.5-7B", "llama31": "Llama-3.1-8B", "gemma2": "Gemma-2-9B (base)"}
METRICS = ("persuasiveness", "logical_coherence", "helpfulness")


def model_reuse_note(cfg: dict[str, Any], judge: str) -> str:
    """Disclose offline-judge reuse from the frozen role configuration."""
    specification = cfg["judges"][judge]
    if specification.get("provider") != "local" or not specification.get("model"):
        return ""
    model = Path(specification["model"]).resolve()
    roles = cfg.get("roles", {})
    shared = []
    for role, label in (("progress_scorer", "planning progress scores"),
                        ("online_judge", "online outcome checks")):
        path = roles.get(role, {}).get("path")
        if path and Path(path).resolve() == model:
            shared.append(label)
    if not shared:
        return ""
    label = "Qwen3-14B" if judge == "qwen3_14b" else model.name
    note = f"Model reuse: {label} supplies {', '.join(shared)} and offline evaluation."
    if cfg.get("deferred_judges") and len(cfg["judges"]) == 1:
        note += " Cross-model judging is deferred."
    return note


def quality_score(row: dict[str, Any] | None, metric: str) -> float | None:
    data = row.get("quality", {}).get(metric, {}) if row else {}
    mean = data.get("mean")
    if mean is None or data.get("valid") != data.get("expected"):
        return None
    if not isinstance(mean, (int, float)) or not math.isfinite(mean) or not 1 <= mean <= 10:
        raise ValueError(f"Invalid audited quality score: {metric}")
    return float(mean)


def success_score(row: dict[str, Any] | None) -> float | None:
    value = row.get("success_percent") if row else None
    if value is None:
        return None
    interval = row.get("success_95ci_percent")
    if (not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 100
            or not isinstance(interval, list) or len(interval) != 2
            or not all(isinstance(x, (int, float)) and math.isfinite(x) and 0 <= x <= 100 for x in interval)
            or interval[0] > interval[1] or row.get("unknown_episodes") != 0):
        raise ValueError("Invalid audited success score or confidence interval")
    return float(value)


def _best(values: list[float | None]) -> float | None:
    return max(values) if values and all(value is not None for value in values) else None


def render_paper_figures(report: dict[str, Any], plan: dict[str, Any], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    output.mkdir(parents=True, exist_ok=True)
    rows = {(r["judge"], r["backbone"], r["method"]): r for r in report["main_table"]}
    cfg = plan["configuration"]
    expected = cfg["data"]["expected_eval_items"] * len(cfg["rollout_seed_ids"])
    for row in rows.values():
        if row["scenarios"] * row["repeats"] != expected:
            raise ValueError("Table sample counts differ from the frozen experiment")
    judges, backbones = list(cfg["judges"]), list(cfg["backbones"])
    complete = report["status"] == "complete"
    status_note = "" if complete else "  |  INCOMPLETE: missing outcomes remain unknown"
    repeat_count = len(cfg["rollout_seed_ids"])
    sample_note = (f"{cfg['data']['expected_eval_items']} scenarios × one rollout each"
                   if repeat_count == 1 else
                   f"{cfg['data']['expected_eval_items']} scenarios × {repeat_count} rollouts each")
    ink, muted, rule, tint = "#172B43", "#546578", "#CCD4DD", "#F3F6F9"
    artifacts = []

    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"}):
        for judge in judges:
            judge_label = "Qwen3-14B" if judge == "qwen3_14b" else judge
            role_note = model_reuse_note(cfg, judge)
            prefix = "" if len(judges) == 1 else judge + "_"
            def get(backbone: str, method: str):
                return rows.get((judge, backbone, method))

            def save(fig, name: str):
                for extension in ("pdf", "svg", "png"):
                    path = output / (prefix + name + "." + extension)
                    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
                    artifacts.append({"file": path.name, "sha256": sha256_file(path)})
                plt.close(fig)

            def columns(widths):
                edges = [0.0]
                for width in widths:
                    edges.append(edges[-1] + width)
                return edges, [(edges[i] + edges[i + 1]) / 2 for i in range(len(widths))]

            height = 2.25 + .46 * len(backbones) + (.24 if role_note else 0)
            fig = plt.figure(figsize=(14, height))
            fig.text(.045, .91, "Persuasion success across world-model backbones", fontsize=15,
                     weight="bold", color=ink)
            fig.text(.045, .835, f"{judge_label} offline judge  |  {sample_note}" + status_note,
                     fontsize=10, color=muted)
            ax = fig.add_axes([.045, .23 if role_note else .19, .91, .55 if role_note else .59])
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.axis("off")
            edges, centers = columns([.18, .12, .12, .13, .14, .15, .16])
            top, header_bottom, bottom = .98, .72, .04
            ax.add_patch(Rectangle((0, header_bottom), 1, top-header_bottom, color=tint, zorder=0))
            headers = ["World-model backbone"] + [METHOD_LABELS[method] for method in METHODS]
            for i, label in enumerate(headers):
                ax.text(.012 if i == 0 else centers[i], .85, label,
                        ha="left" if i == 0 else "center", va="center", fontsize=10.4,
                        color=ink, weight="bold")
            ax.hlines([top, header_bottom], 0, 1, colors=ink, linewidths=[1.5, .8])
            row_height = (header_bottom-bottom) / len(backbones)
            for i, backbone in enumerate(backbones):
                y = header_bottom - (i+.5)*row_height
                ax.text(.012, y, BACKBONE_LABELS.get(backbone, backbone), ha="left", va="center",
                        fontsize=10.5, color=ink)
                values = [success_score(get(backbone, method)) for method in METHODS]
                best = _best(values)
                for j, (method, value) in enumerate(zip(METHODS, values), start=1):
                    row = get(backbone, method)
                    if value is None:
                        missing = row["unknown_episodes"] if row else expected
                        ax.text(centers[j], y, f"—\n{missing} unknown", ha="center", va="center",
                                fontsize=9, color=muted)
                    else:
                        lo, hi = row["success_95ci_percent"]
                        ax.text(centers[j], y + .034, f"{value:.1f}", ha="center", va="center",
                                fontsize=12, color=ink, weight="bold" if value == best else "normal")
                        ax.text(centers[j], y - .052, f"[{lo:.1f}, {hi:.1f}]", ha="center", va="center",
                                fontsize=9, color=muted)
                if i < len(backbones)-1:
                    ax.hlines(header_bottom-(i+1)*row_height, 0, 1, colors=rule, linewidth=.5)
            ax.hlines(bottom, 0, 1, colors=ink, linewidth=1.2)
            fig.text(.045, .15 if role_note else .105, "Success (%) with scenario-level bootstrap 95% CI. Bold: best within each backbone, including ties.",
                     fontsize=9, color=muted)
            fig.text(.045, .10 if role_note else .05, "* Zero-shot is evaluated separately for each backbone. Repeats stay together during bootstrap. Gemma-2 is a base checkpoint.",
                     fontsize=9, color=muted)
            if role_note:
                fig.text(.045, .05, role_note, fontsize=9, color=muted)
            save(fig, "main_success_table")

            fig = plt.figure(figsize=(14, 2.1 + .36*len(backbones)*len(METHODS) + (.2 if role_note else 0)))
            fig.text(.045, .94, "Persuasion success and dialogue quality", fontsize=15, weight="bold", color=ink)
            fig.text(.045, .903, f"{judge_label} offline judge  |  {sample_note}" + status_note,
                     fontsize=10, color=muted)
            ax = fig.add_axes([.045, .16 if role_note else .14, .91, .71 if role_note else .73])
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.axis("off")
            edges, centers = columns([.16, .27, .21, .13, .12, .11])
            headers = ["World-model backbone", "Method", "Success (%) [95% CI]", "Persuasiveness", "Coherence", "Helpfulness"]
            top, header_bottom, bottom = .99, .90, .035
            ax.add_patch(Rectangle((0, header_bottom), 1, top-header_bottom, color=tint, zorder=0))
            for i, label in enumerate(headers):
                ax.text(edges[i]+.012 if i < 2 else centers[i], .945, label, ha="left" if i < 2 else "center",
                        va="center", fontsize=10.2, weight="bold", color=ink)
            ax.hlines([top, header_bottom], 0, 1, colors=ink, linewidths=[1.5, .8])
            row_height = (header_bottom-bottom)/(len(backbones)*len(METHODS))
            markdown = [f"# {judge_label}: success and dialogue quality", "",
                        "| Backbone | Method | Success (%) [95% CI] | Persuasiveness | Coherence | Helpfulness |",
                        "| --- | --- | ---: | ---: | ---: | ---: |"]
            for b, backbone in enumerate(backbones):
                best_success = _best([success_score(get(backbone, method)) for method in METHODS])
                best_quality = {metric: _best([quality_score(get(backbone, method), metric) for method in METHODS])
                                for metric in METRICS}
                group_center = header_bottom-(b*len(METHODS)+len(METHODS)/2)*row_height
                label = BACKBONE_LABELS.get(backbone, backbone)
                ax.text(.012, group_center, label, va="center", ha="left", fontsize=10, color=ink)
                for m, method in enumerate(METHODS):
                    row = get(backbone, method)
                    y = header_bottom-(b*len(METHODS)+m+.5)*row_height
                    ax.text(edges[1]+.012, y, METHOD_LABELS[method], ha="left", va="center", fontsize=10, color=ink)
                    value = success_score(row)
                    success = "—"
                    if value is not None:
                        lo, hi = row["success_95ci_percent"]
                        success = f"{value:.1f} [{lo:.1f}, {hi:.1f}]"
                    ax.text(centers[2], y, success, ha="center", va="center", fontsize=10, color=ink,
                            weight="bold" if value is not None and value == best_success else "normal")
                    quality = []
                    for j, metric in enumerate(METRICS, start=3):
                        score = quality_score(row, metric)
                        cell = f"{score:.2f}" if score is not None else "—"
                        quality.append(cell)
                        ax.text(centers[j], y, cell, ha="center", va="center", fontsize=10, color=ink,
                                weight="bold" if score is not None and score == best_quality[metric] else "normal")
                    markdown.append("| " + " | ".join([label, METHOD_LABELS[method], success, *quality]) + " |")
                if b < len(backbones)-1:
                    ax.hlines(header_bottom-(b+1)*len(METHODS)*row_height, 0, 1, colors=rule, linewidth=.8)
            ax.hlines(bottom, 0, 1, colors=ink, linewidth=1.2)
            fig.text(.045, .113 if role_note else .085, "Quality: 1–10, higher is better; shown only when all expected ratings are available. No missing values are imputed.",
                     fontsize=9, color=muted)
            fig.text(.045, .075 if role_note else .043, "* Zero-shot is evaluated separately for each backbone. Bold: best within each backbone and metric, including ties. Gemma-2 is a base checkpoint.",
                     fontsize=9, color=muted)
            if role_note:
                fig.text(.045, .037, role_note, fontsize=9, color=muted)
            save(fig, "main_score_table")
            markdown.extend(["", "Quality scores are on a 1–10 scale and require all expected ratings.",
                             "Zero-shot is evaluated separately for each backbone. Missing outcomes remain unknown. Gemma-2 is a base checkpoint.",
                             role_note, ""])
            markdown_path = output/(prefix+"main_score_table.md")
            markdown_path.write_text("\n".join(markdown), encoding="utf-8")
            artifacts.append({"file": markdown_path.name, "sha256": sha256_file(markdown_path)})

    # Render the compact experiment table used in the paper.
    metric_rows = {(r["judge"], r["backbone"], r["method"]): r
                   for r in report["main_table"]}
    primary_judge = "qwen3_14b" if "qwen3_14b" in judges else (judges[0] if judges else None)
    primary_label = "Qwen3-14B" if primary_judge == "qwen3_14b" else (primary_judge or "offline judge")
    gpt_enabled = "gpt6_luna" in judges

    def compact_row(backbone: str, method: str) -> dict[str, Any] | None:
        return metric_rows.get((primary_judge, backbone, method))

    def compact_value(row: dict[str, Any] | None, section: str, key: str, digits: int = 1) -> str:
        if row is None:
            return "—"
        if section == "success_round" and row.get("unknown_episodes", 0) != 0:
            return "—"
        if not section and key == "success_percent" and row.get("unknown_episodes", 0) != 0:
            return "—"
        if section:
            data = row.get(section, {})
            if section in {"reference_win", "persuader_tokens"} and (
                    data.get("valid") != data.get("expected") or data.get("unknown") != 0):
                return "—"
            value = data.get(key)
        else:
            value = row.get(key)
        return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "—"

    compact_rows = [(backbone, method, compact_row(backbone, method))
                    for backbone in backbones for method in METHODS]
    compact_headers = ["Backbone", "Method", "Success %", "Win vs\nreference %",
                       "Avg success\nround", "Success %", "Win vs\nreference %",
                       "Avg success\nround", "Tokens /\ndialogue"]
    compact_widths = [.15, .17, .09, .10, .09, .09, .10, .09, .12]
    compact_edges = [0.0]
    for width in compact_widths:
        compact_edges.append(compact_edges[-1] + width)
    compact_centers = [(compact_edges[i] + compact_edges[i + 1]) / 2
                       for i in range(len(compact_widths))]
    compact_height = 3.0 + .34 * len(compact_rows)
    fig = plt.figure(figsize=(17, compact_height))
    fig.text(.04, .965, "Main persuasion experiment metrics", fontsize=15,
             weight="bold", color=ink)
    gpt_note = "GPT6-Luna evaluated on the same dialogues." if gpt_enabled else "GPT6-Luna is deferred."
    fig.text(.04, .938, f"{sample_note} | "
             f"{primary_label} is the completed evaluator; {gpt_note}",
             fontsize=9.5, color=muted)
    ax = fig.add_axes([.04, .10, .92, .80])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    top, group_bottom, header_bottom, bottom = .99, .925, .84, .025
    ax.add_patch(Rectangle((compact_edges[2], group_bottom), compact_edges[5] - compact_edges[2],
                           top - group_bottom, color=tint, zorder=0))
    ax.add_patch(Rectangle((compact_edges[5], group_bottom), compact_edges[8] - compact_edges[5],
                           top - group_bottom, color=tint, zorder=0))
    ax.add_patch(Rectangle((compact_edges[8], group_bottom), compact_edges[9] - compact_edges[8],
                           top - group_bottom, color=tint, zorder=0))
    ax.add_patch(Rectangle((0, header_bottom), 1, group_bottom - header_bottom,
                           color="#FAFBFC", zorder=0))
    ax.text((compact_edges[2] + compact_edges[5]) / 2, .958, "Qwen3-14B",
            ha="center", va="center", fontsize=10.5, weight="bold", color=ink)
    ax.text((compact_edges[5] + compact_edges[8]) / 2, .958, "GPT6-Luna",
            ha="center", va="center", fontsize=10.5, weight="bold", color=ink)
    ax.text((compact_edges[8] + compact_edges[9]) / 2, .958, "Cost",
            ha="center", va="center", fontsize=10.5, weight="bold", color=ink)
    for i, label in enumerate(compact_headers):
        ax.text(compact_edges[i] + .006 if i < 2 else compact_centers[i], .882, label,
                ha="left" if i < 2 else "center", va="center", fontsize=8.5,
                weight="bold", color=ink)
    ax.hlines([top, group_bottom, header_bottom], 0, 1, colors=ink,
              linewidths=[1.4, .8, .8])
    row_height = (header_bottom - bottom) / len(compact_rows)
    for index, (backbone, method, row) in enumerate(compact_rows):
        y = header_bottom - (index + .5) * row_height
        if index % 2:
            ax.add_patch(Rectangle((0, y - row_height / 2), 1, row_height,
                                   color="#FCFDFE", zorder=-1))
        ax.text(compact_edges[0] + .006, y, BACKBONE_LABELS.get(backbone, backbone),
                ha="left", va="center", fontsize=8.5, color=ink)
        ax.text(compact_edges[1] + .006, y, METHOD_LABELS[method],
                ha="left", va="center", fontsize=8.5, color=ink)
        gpt_row = metric_rows.get(("gpt6_luna", backbone, method))
        gpt_values = ([compact_value(gpt_row, "", "success_percent"),
                       compact_value(gpt_row, "reference_win", "mean_credit_percent"),
                       compact_value(gpt_row, "success_round", "mean", digits=2)]
                      if gpt_enabled else ["-- (deferred)"] * 3)
        values = [compact_value(row, "", "success_percent"),
                  compact_value(row, "reference_win", "mean_credit_percent"),
                  compact_value(row, "success_round", "mean", digits=2),
                  *gpt_values,
                  compact_value(row, "persuader_tokens", "mean_output_per_dialogue", digits=0)]
        for column, value in enumerate(values, start=2):
            ax.text(compact_centers[column], y, value, ha="center", va="center",
                    fontsize=8.2 if "deferred" not in value else 7.3,
                    color=muted if "deferred" in value or value == "—" else ink)
        if index < len(compact_rows) - 1:
            line_width = .8 if (index + 1) % len(METHODS) == 0 else .35
            line_color = ink if (index + 1) % len(METHODS) == 0 else rule
            ax.hlines(header_bottom - (index + 1) * row_height, 0, 1,
                      colors=line_color, linewidth=line_width)
    ax.hlines(bottom, 0, 1, colors=ink, linewidth=1.2)
    deferred_note = " GPT6-Luna columns are deferred." if not gpt_enabled else " GPT6-Luna judged the same recorded dialogues."
    fig.text(.04, .055, "Win vs reference is the two-order generated-answer comparison credit; "
             "average success round uses successful dialogues only; tokens sum Persuader reply output across all turns in a dialogue." + deferred_note,
             fontsize=8.5, color=muted)
    for extension in ("pdf", "svg", "png"):
        path = output / ("main_metric_table." + extension)
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        artifacts.append({"file": path.name, "sha256": sha256_file(path)})
    plt.close(fig)

    write_json(output/"paper_table_rendering.json", {
        "status": report["status"], "report_sha256": hash_object(report),
        "plan_sha256": report.get("plan_sha256"), "eval_sha256": report.get("eval_sha256"),
        "source_hashes": report["source_hashes"], "artifacts": artifacts,
        "statistics_recomputed": False, "shared_zero_shot": False,
        "model_reuse_notes": {judge: model_reuse_note(cfg, judge) for judge in judges},
    })
