"""Rank every paper block with deterministic BM25."""
import math
import re
import unicodedata
from collections import Counter

TOKEN = re.compile(r"\d+(?:[.,]\d+)?%?|[^\W\d_]+", re.UNICODE)
STOPWORDS = set("a an and are as at be by for from in is it of on or that the to was were with".split())


def tokens(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [
        token.replace(",", ".") if token[0].isdigit() else token
        for token in TOKEN.findall(normalized)
        if token not in STOPWORDS
    ]


class BM25:
    def __init__(self, blocks, *, k1=1.5, b=0.75):
        self.blocks = blocks
        self.k1 = k1
        self.b = b
        self.counts = [Counter(tokens(block["text"])) for block in blocks]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.mean_length = sum(self.lengths) / len(blocks) or 1
        frequencies = Counter(term for count in self.counts for term in count)
        self.idf = {
            term: math.log1p((len(blocks) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in frequencies.items()
        }

    def rank(self, query):
        terms = sorted(set(tokens(query)) & self.idf.keys())
        ranked = []
        for position, (block, count, length) in enumerate(zip(self.blocks, self.counts, self.lengths)):
            norm = self.k1 * (1 - self.b + self.b * length / self.mean_length)
            score = sum(
                self.idf[term] * count[term] * (self.k1 + 1) / (count[term] + norm)
                for term in terms if count[term]
            )
            ranked.append((position, block, score))
        ranked.sort(key=lambda result: (-result[2], result[0]))
        return ranked


def select_context(ranked, budget, top_k=None):
    selected = []
    spent = 0
    for _, block, _ in ranked:
        size = len(render_block(block))
        if spent + size > budget:
            continue
        selected.append(block)
        spent += size
        if top_k is not None and len(selected) >= top_k:
            break
    if not selected:
        raise ValueError("Context budget cannot fit any complete article block")
    return selected


def render_block(block):
    return (
        f"[{block['bid']} | page {block.get('page', '?')} | {block['kind']} | "
        f"{block.get('section', '')} | {block.get('label', '')}]\n{block['text']}\n\n"
    )
