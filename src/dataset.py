import numpy as np
from gensim.models import KeyedVectors

def load_embeddings(src_emb_path: str, tgt_emb_path: str):
    src_emb = KeyedVectors.load_word2vec_format(src_emb_path)
    tgt_emb = KeyedVectors.load_word2vec_format(tgt_emb_path)
    return src_emb, tgt_emb


def load_word_pairs(filename: str, src_emb, tgt_emb):
    pairs = []
    src_vectors = []
    tgt_vectors = []
    with open(filename, "r") as inpf:
        for line in inpf:
            src_w, tgt_w = line.rstrip().split("\t")
            if src_w not in src_emb or tgt_w not in tgt_emb:
                continue
            pairs.append((src_w, tgt_w))
            src_vectors.append(src_emb[src_w])
            tgt_vectors.append(tgt_emb[tgt_w])
    return pairs, np.array(src_vectors), np.array(tgt_vectors)


def load_sentences(path: str):
    with open(path, "r") as inpf:
        sentences = [line.rstrip().lower() for line in inpf]
    return sentences