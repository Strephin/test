"""
Text cleaning — the single most important file for correctness.

The EXACT same cleaning is applied to:
  - every training document (build pipeline), and
  - every incoming query (serve pipeline).

If the two sides ever clean text differently, the query vector and the
document vectors live in "different spaces" and the similarity scores
become meaningless. So we keep one function and reuse it everywhere.
"""
import spacy

_NLP = None


def get_nlp():
    """Load spaCy once and cache it. We disable the parser and NER because
    we only need the tokenizer + lemmatizer, which makes cleaning much faster."""
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    return _NLP


def _keep(token):
    """Keep a token only if it is a real word worth embedding."""
    return (
        not token.is_stop
        and not token.is_punct
        and not token.is_space
        and token.is_alpha          # drops numbers / symbols
        and len(token.lemma_) > 2    # drops 1-2 char noise
    )


def clean_text(text: str) -> list[str]:
    """Clean ONE piece of text (used for live queries).
    Steps: lowercase -> remove stopwords/punctuation -> keep alphabetic -> lemmatize."""
    if not text:
        return []
    doc = get_nlp()(text.lower())
    return [t.lemma_.strip() for t in doc if _keep(t)]


def clean_corpus(texts, batch_size: int = 200) -> list[list[str]]:
    """Clean MANY documents efficiently with nlp.pipe() (used while training)."""
    nlp = get_nlp()
    cleaned = []
    for doc in nlp.pipe((str(t).lower() for t in texts), batch_size=batch_size):
        cleaned.append([t.lemma_.strip() for t in doc if _keep(t)])
    return cleaned
