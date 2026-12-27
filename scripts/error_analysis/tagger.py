"""Pre-tokenized batch POS tagger backed by spaCy."""

from __future__ import annotations

from collections.abc import Sequence

from .classify import broad_class

DISABLED_COMPONENTS = ("parser", "ner", "lemmatizer")


class SpacyPOSTagger:
    """Tag whitespace-tokenized utterances in full-sentence context.

    Constructing Doc(vocab, words=tokens) directly guarantees 1-to-1 token
    alignment with evaluate.align() even when tokens contain contractions.
    """

    def __init__(self, model_name: str = "en_core_web_sm", batch_size: int = 256) -> None:
        import spacy
        from spacy.tokens import Doc

        self.model_name = model_name
        self.batch_size = batch_size
        self._doc_cls = Doc
        self._nlp = spacy.load(model_name, disable=list(DISABLED_COMPONENTS))
        self.spacy_version = spacy.__version__
        self.model_version = str(self._nlp.meta.get("version", "unknown"))

    def metadata(self) -> dict[str, str]:
        return {
            "backend": "spacy",
            "model": self.model_name,
            "model_version": self.model_version,
            "spacy_version": self.spacy_version,
        }

    def tag_batch(
        self, token_sequences: Sequence[Sequence[str]]
    ) -> list[list[tuple[str, str, str]]]:
        """Return [(token, ud_pos, broad_class), ...] aligned with each input."""
        unique: dict[tuple[str, ...], list[tuple[str, str, str]]] = {}
        to_tag: list[tuple[str, ...]] = []
        for seq in token_sequences:
            key = tuple(seq)
            if not key:
                unique[key] = []
                continue
            if key not in unique:
                unique[key] = []
                to_tag.append(key)

        if to_tag:
            docs = (self._doc_cls(self._nlp.vocab, words=list(key)) for key in to_tag)
            for key, doc in zip(to_tag, self._nlp.pipe(docs, batch_size=self.batch_size)):
                tagged = [(tok.text, tok.pos_, broad_class(tok.pos_)) for tok in doc]
                if len(tagged) != len(key):
                    raise ValueError(
                        f"Token count mismatch after POS tagging: {len(tagged)} != {len(key)}"
                    )
                unique[key] = tagged

        return [unique[tuple(seq)] for seq in token_sequences]
