import numpy as np
from nltk.tokenize import TweetTokenizer

def precision(pairs, mapped_vectors, tgt_emb, topn=1):
    assert len(pairs) == len(mapped_vectors)
    num_matches = 0
    for i, (_, tgt_w) in enumerate(pairs):
        neighbors = tgt_emb.most_similar(mapped_vectors[i], topn=topn)
        neighbors_list = [word for word, _ in neighbors]
        if tgt_w in neighbors_list:
            num_matches += 1
    precision_val = num_matches / len(pairs)
    return precision_val


def translate(sentence: str, src_emb, tgt_emb, W):
    tokenizer = TweetTokenizer()
    tgt_sentence = []
    tokens = tokenizer.tokenize(sentence.lower())
    for word in tokens:
        if (not word.isalpha()) or (word not in src_emb):
            tgt_sentence.append(word)
            continue

        y_hat = np.dot(src_emb[word], W)
        tgt_word = tgt_emb.similar_by_vector(y_hat, topn=1)[0][0]
        tgt_sentence.append(tgt_word)
    tgt_sentence = " ".join(tgt_sentence)
    return tgt_sentence