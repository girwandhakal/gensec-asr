"""Align utterances with evaluate.align() and emit POS-annotated error events."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from evaluate import align
from text import normalize_prediction_for_scoring

from .classify import length_bucket


@dataclass(frozen=True)
class ErrorEvent:
    system: str
    uid: str
    corpus: str
    group: str
    length_bucket: str
    error_type: str  # "S", "D", or "I"
    ref_token: str
    hyp_token: str
    ref_pos: str
    hyp_pos: str
    ref_class: str
    hyp_class: str

    @property
    def attributed_pos(self) -> str:
        """S and D attribute to the reference word; I attributes to the hypothesis word."""
        return self.hyp_pos if self.error_type == "I" else self.ref_pos

    @property
    def attributed_class(self) -> str:
        return self.hyp_class if self.error_type == "I" else self.ref_class


@dataclass(frozen=True)
class UtteranceRecord:
    system: str
    uid: str
    corpus: str
    group: str
    length_bucket: str
    reference: str
    hypothesis: str
    ref_words: int
    errors: tuple[ErrorEvent, ...]


def extract_utterance_errors(
    rows: Iterable[Mapping[str, str]],
    metadata: Mapping[str, Mapping[str, str]],
    systems: Mapping[str, str],
    tagger,
) -> tuple[list[UtteranceRecord], dict[str, int]]:
    """Build tagged UtteranceRecord entries for each (system, row).

    `systems` maps system name -> column name in `rows` (e.g. "one_best", "prediction").
    """
    row_list = list(rows)
    ref_token_lists = [row["truth"].split() for row in row_list]
    ref_tagged_all = tagger.tag_batch(ref_token_lists)

    records: list[UtteranceRecord] = []
    ref_word_totals: dict[str, int] = {}

    for system, column in systems.items():
        hyp_token_lists = [
            normalize_prediction_for_scoring(row[column]).split() for row in row_list
        ]
        hyp_tagged_all = tagger.tag_batch(hyp_token_lists)
        total_ref_words = 0

        for row, ref_toks, hyp_toks, ref_tagged, hyp_tagged in zip(
            row_list, ref_token_lists, hyp_token_lists, ref_tagged_all, hyp_tagged_all
        ):
            uid = row["id"]
            meta = metadata.get(uid, {})
            corpus = str(meta.get("corpus", "unknown"))
            group = str(meta.get("group", "unknown"))
            bucket = length_bucket(len(ref_toks))
            total_ref_words += len(ref_toks)

            # align() walks backwards, so track cursors in reverse then flip.
            events: list[ErrorEvent] = []
            i, j = len(ref_toks), len(hyp_toks)
            for op, _ in align(ref_toks, hyp_toks):
                if op in ("M", "S"):
                    if op == "S":
                        rt, rpos, rcls = ref_tagged[i - 1]
                        ht, hpos, hcls = hyp_tagged[j - 1]
                        events.append(
                            ErrorEvent(
                                system=system,
                                uid=uid,
                                corpus=corpus,
                                group=group,
                                length_bucket=bucket,
                                error_type="S",
                                ref_token=rt,
                                hyp_token=ht,
                                ref_pos=rpos,
                                hyp_pos=hpos,
                                ref_class=rcls,
                                hyp_class=hcls,
                            )
                        )
                    i, j = i - 1, j - 1
                elif op == "D":
                    rt, rpos, rcls = ref_tagged[i - 1]
                    events.append(
                        ErrorEvent(
                            system=system,
                            uid=uid,
                            corpus=corpus,
                            group=group,
                            length_bucket=bucket,
                            error_type="D",
                            ref_token=rt,
                            hyp_token="",
                            ref_pos=rpos,
                            hyp_pos="",
                            ref_class=rcls,
                            hyp_class="",
                        )
                    )
                    i -= 1
                else:
                    ht, hpos, hcls = hyp_tagged[j - 1]
                    events.append(
                        ErrorEvent(
                            system=system,
                            uid=uid,
                            corpus=corpus,
                            group=group,
                            length_bucket=bucket,
                            error_type="I",
                            ref_token="",
                            hyp_token=ht,
                            ref_pos="",
                            hyp_pos=hpos,
                            ref_class="",
                            hyp_class=hcls,
                        )
                    )
                    j -= 1
            events.reverse()
            records.append(
                UtteranceRecord(
                    system=system,
                    uid=uid,
                    corpus=corpus,
                    group=group,
                    length_bucket=bucket,
                    reference=" ".join(ref_toks),
                    hypothesis=" ".join(hyp_toks),
                    ref_words=len(ref_toks),
                    errors=tuple(events),
                )
            )
        ref_word_totals[system] = total_ref_words

    return records, ref_word_totals


def verify_reconciliation(
    records: Iterable[UtteranceRecord], metrics: Mapping[str, Mapping[str, object]]
) -> dict[str, dict[str, int]]:
    """Fail loudly if categorized S/D/I counts diverge from Stage 5 metrics.json."""
    observed: dict[str, dict[str, int]] = {}
    for rec in records:
        bucket = observed.setdefault(
            rec.system, {"utterances": 0, "ref_words": 0, "S": 0, "D": 0, "I": 0}
        )
        bucket["utterances"] += 1
        bucket["ref_words"] += rec.ref_words
        for err in rec.errors:
            bucket[err.error_type] += 1

    key_map = {"S": "substitutions", "D": "deletions", "I": "insertions"}
    for system, counts in observed.items():
        if system not in metrics:
            raise ValueError(f"System {system!r} missing from Stage 5 metrics.json")
        expected = metrics[system]
        if counts["utterances"] != int(expected["utterances"]):
            raise ValueError(
                f"{system}: utterance count mismatch "
                f"({counts['utterances']} != {expected['utterances']})"
            )
        if counts["ref_words"] != int(expected["reference_words"]):
            raise ValueError(
                f"{system}: reference word mismatch "
                f"({counts['ref_words']} != {expected['reference_words']})"
            )
        for short, full in key_map.items():
            if counts[short] != int(expected[full]):
                raise ValueError(
                    f"{system}: {full} count mismatch ({counts[short]} != {expected[full]})"
                )
    return observed
