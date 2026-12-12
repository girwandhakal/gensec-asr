"""Render all Stage 6 artifacts from the same numeric results."""

import csv
import json

from .bootstrap import format_pooled
from .child_metrics import CHILD_COLUMNS


def number(value, spec=".4g"):
    return format(value, spec) if value is not None else "unavailable"


def pp(value):
    return "unavailable" if value is None else f"{100 * value:+.2f} pp"


def interval(row):
    if row["ci_low"] is None:
        return row["reason"]
    return f"[{pp(row['ci_low'])}, {pp(row['ci_high'])}]"


def contrast(label, row):
    return (
        f"{label}: {pp(row['estimate'])}, CI {interval(row)}, "
        f"t={number(row['t'])}, df={number(row['df'])}, p={number(row['p'])}"
    )


def render_analysis_report(results):
    r = results
    meta = r["provenance"]
    settings = meta["settings"]
    lines = [
        "GenSEC child-level statistical analysis",
        "",
        f"Minimum utterances per child: {settings['min_utterances']}",
        f"Marginal intervals: {1 - settings['alpha']:.1%}. Two-sided tests.",
    ]
    for key, row in r["populations"].items():
        lines.append(
            f"{key}: {row['children']} children, {row['utterances']} utterances, "
            f"LT {row['LT']}, TD {row['TD']}"
        )
    lines.extend(
        [
            "Exclusions by corpus and group are in population_summary.csv.",
            "",
            *format_pooled(r["pooled"], meta["bootstrap_method"]),
            "",
            "Paired improvement per child (Whisper minus GenSEC)",
        ]
    )
    for group, row in {"overall": r["overall"], **r["groups"]}.items():
        lines.append(contrast(f"{group} (n={row['n']})", row))
        if row["n"]:
            lines.extend(
                [
                    (
                        f"  WER {row['whisper_wer']:.2%} to {row['gensec_wer']:.2%}, "
                        f"median {pp(row['median'])}, SD {pp(row['sd'])}, dz={number(row['dz'])}"
                    ),
                    "  "
                    + ", ".join(
                        f"{k} {row[k]} ({row[k + '_fraction']:.1%})"
                        for k in ("improved", "unchanged", "worsened")
                    ),
                ]
            )
        if group != "overall":
            lines.append(f"  Holm p={number(row['p_holm'])} (family size {row['family_size']})")
    lines += [
        "Secondary bootstrap CI for mean gain " + interval(r["mean_bootstrap"]),
        "",
        "Absolute gain comparisons (LT minus TD)",
        contrast("Supporting unadjusted Welch", r["unadjusted"]),
        contrast("Primary corpus-adjusted OLS, HC3", r["adjusted"]),
        "Corpus-specific Welch comparisons (separate Holm family)",
    ]
    for row in r["corpora"]:
        if not row["n_lt"] or not row["n_td"]:
            group = "LT" if row["n_lt"] else "TD"
            lines.append(
                f"{row['corpus']} ({group} only, n={row['n_lt'] + row['n_td']}): "
                f"gain {pp(row[group + '_improvement'])}. No group contrast."
            )
            continue
        lines.append(
            contrast(
                f"{row['corpus']} (LT {row['n_lt']}, TD {row['n_td']}, weight {row['weight']:.2%})", row
            )
        )
        lines.append(
            f"  LT gain {pp(row.get('LT_improvement'))}, TD gain {pp(row.get('TD_improvement'))}, "
            f"Holm p={number(row['p_holm'])} (family size {row['family_size']})"
        )
    perm = r["permutation"]
    lines += [
        "",
        "Sensitivity checks",
        f"Within-corpus HC3 permutation, approximate p={number(perm['p'])} {perm.get('reason', '')}",
        contrast("Equal corpus weights (approximate)", r["equal_corpus"]),
    ]
    for row in r["thresholds"]:
        lines.append(
            f"Minimum {row['threshold']}: n={row['retained']}, shared {row['shared']}, "
            f"unadjusted {pp(row['unadjusted_estimate'])}, adjusted {pp(row['adjusted_estimate'])}"
        )
    lines += ["", "Diagnostics and limitations"]
    for group, row in r["groups"].items():
        lines.append(f"{group} gain Shapiro-Wilk p={number(row.get('shapiro_p'))} (diagnostic only)")
    lines += [
        "The adjusted estimate describes children in overlapping corpora only.",
        "Small cells limit precision. Group associations do not establish causation or equivalence.",
        "These analyses were chosen after inspecting results.",
        "",
        f"Method {meta['version']}, seed {meta['seed']}, mode {meta['mode']}",
        f"Settings {settings}",
        f"Versions {meta['packages']}",
    ]
    return "\n".join(lines) + "\n"


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()}
            )


def write_analysis_tables(output, frame, results):
    frame[CHILD_COLUMNS].to_csv(output / "per_child_wer.csv", index=False)
    groups = {"overall": results["overall"], **results["groups"]}
    write_table(output / "group_summary.csv", [dict(group=g, **row) for g, row in groups.items()])
    for file, key in (
        ("population_summary", "population_rows"),
        ("corpus_comparisons", "corpora"),
        ("threshold_sensitivity", "thresholds"),
    ):
        write_table(output / f"{file}.csv", results[key])


def write_analysis_metrics(output, frame, results):
    report = render_analysis_report(results)
    metrics = json.dumps(results, indent=2, allow_nan=False)
    write_analysis_tables(output, frame, results)
    (output / "statistical_report.txt").write_text(report, encoding="utf-8")
    (output / "statistical_metrics.json").write_text(metrics, encoding="utf-8")
    return report


def render_results_markdown(report):
    return "# GenSEC evaluation\n\n~~~text\n" + report + "~~~\n"
