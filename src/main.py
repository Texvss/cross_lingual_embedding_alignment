from config import (
    SRC_EMB_PATH, TGT_EMB_PATH,
    TRAIN_PAIRS_PATH, TEST_PAIRS_PATH,
    SENTENCES_PATH
)

from dataset import load_embeddings, load_word_pairs, load_sentences
from model import fit_linear_mapping, learn_transform
from inference import precision, translate

import numpy as np

def main():
    src_emb, tgt_emb = load_embeddings(SRC_EMB_PATH, TGT_EMB_PATH)

    tgt_emb.most_similar([tgt_emb["август"]], topn=10)
    src_emb.most_similar([src_emb["серпень"]])
    tgt_emb.most_similar([src_emb["серпень"]])

    train_pairs, X_train, Y_train = load_word_pairs(TRAIN_PAIRS_PATH, src_emb, tgt_emb)
    test_pairs, X_test, Y_test = load_word_pairs(TEST_PAIRS_PATH, src_emb, tgt_emb)

    mapping = fit_linear_mapping(X_train, Y_train)

    august = mapping.predict(src_emb["серпень"].reshape(1, -1))
    tgt_emb.most_similar(august)

    me = mapping.predict(src_emb["я"].reshape(1, 300))
    tgt_emb.most_similar(me)

    assert precision([("серпень", "август")], august, tgt_emb, topn=5) == 0.0
    assert precision([("серпень", "август")], august, tgt_emb, topn=9) == 1.0
    assert precision([("серпень", "август")], august, tgt_emb, topn=10) == 1.0

    assert precision(test_pairs, X_test, tgt_emb) == 0.0
    assert precision(test_pairs, Y_test, tgt_emb) == 1.0

    precision_top1 = precision(test_pairs, mapping.predict(X_test), tgt_emb, 1)
    precision_top5 = precision(test_pairs, mapping.predict(X_test), tgt_emb, 5)

    assert precision_top1 >= 0.635
    assert precision_top5 >= 0.813

    W = learn_transform(X_train, Y_train)
    tgt_emb.most_similar([np.matmul(src_emb["серпень"], W)])

    assert precision(test_pairs, np.matmul(X_test, W), tgt_emb) >= 0.653
    assert precision(test_pairs, np.matmul(X_test, W), tgt_emb, 5) >= 0.824

    sentences = load_sentences(SENTENCES_PATH)

    tgt_emb.most_similar("я")
    assert translate(".", src_emb, tgt_emb, W) == "."
    assert translate("1 , 3", src_emb, tgt_emb, W) == "1 , 3"
    assert translate("кіт зловив мишу", src_emb, tgt_emb, W) == "кот поймал мышку"

    for s in sentences:
        print("src: {}\ndst: {}\n".format(s, translate(s, src_emb, tgt_emb, W)))


if __name__ == "__main__":
    main()