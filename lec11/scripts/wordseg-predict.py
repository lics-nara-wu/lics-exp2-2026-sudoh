#!/usr/bin/env python3
###
### wordseg-predict.py
### 学習済みモデルで、標準入力から読んだ文を分かち書きして出力する（変更不要）
###
### 使い方:
###   head -n 3 ${DATADIR}/jawiki-20241201-pages-test.ja | python3 wordseg-predict.py -m wordseg.model
###   python3 wordseg-predict.py -m wordseg.model < ${DATADIR}/jawiki-20241201-pages-test.ja > test.seg
###   echo "私は奈良女の学生です" | python3 wordseg-predict.py -m wordseg.model
###

import sys
import time
import pickle
import importlib
from collections import Counter
from argparse import ArgumentParser


parser = ArgumentParser(description="学習済みモデルで分かち書きする")
parser.add_argument("-m", "--model", type=str, required=True, help="学習済みモデルファイル")
parser.add_argument("-l", "--lib", type=str, default=None, help="特徴量抽出に使う自作ライブラリ (既定値: モデルに記録されたもの)")
parser.add_argument("-d", "--debug", action="store_true", help="予測ラベルも表示する")
parser.add_argument("-b", "--batch", type=int, default=1000, help="まとめて予測する行数 (既定値: 1000)")
args = parser.parse_args()

with open(args.model, 'rb') as rh:
    saved = pickle.load(rh)
model_pipeline = saved["pipeline"]
lib_name = args.lib if args.lib is not None else saved["lib"]
lib = importlib.import_module(lib_name)
use_history = getattr(lib, "USE_HISTORY", False)
print(f"INFO: ライブラリ {lib_name} を使って分かち書きします", file=sys.stderr)


def nonspace_chars(line):
    """ 行から空白以外の文字のリストを作る """
    return [c for c in line if c != " "]


def space_gaps(line):
    """ もともと空白がある分割候補点の番号の集合を返す """
    gaps = set()
    j = 0
    prev_space = False
    for c in line:
        if c == " ":
            prev_space = True
            continue
        if prev_space and j > 0:
            gaps.add(j - 1)
        prev_space = False
        j += 1
    return gaps


def predict_batch(lines):
    """ 複数行をまとめて予測する（1行ずつ predict を呼ぶより速い） """
    X_all = []
    spans = []
    for line in lines:
        char_list = nonspace_chars(line)
        start = len(X_all)
        for i in range(len(char_list) - 1):
            X_all.append(" ".join(lib.extract_features(char_list, i)))
        spans.append((start, len(X_all)))
    y_all = model_pipeline.predict(X_all) if X_all else []
    return [list(y_all[s:e]) for s, e in spans]


### 発展課題B用: 直前のラベルを使う場合は、左から1つずつ予測する
if use_history:
    vectorizer, classifier = model_pipeline[0], model_pipeline[-1]
    vocab = vectorizer.vocabulary_
    weights = classifier.coef_[0]
    bias = classifier.intercept_[0]
    pos_label, neg_label = classifier.classes_[1], classifier.classes_[0]

    def predict_greedy(line):
        """ 線形分類器のスコア = 特徴量の重みの和 + バイアス を左から順に計算する """
        char_list = nonspace_chars(line)
        gaps = space_gaps(line)
        history = []
        for i in range(len(char_list) - 1):
            if i in gaps:
                history.append("|")   ### もともとの空白は「分割する」とみなす
                continue
            counts = Counter(" ".join(lib.extract_features(char_list, i, history)).split())
            score = bias + sum(weights[vocab[f]] * n for f, n in counts.items() if f in vocab)
            history.append(pos_label if score > 0 else neg_label)
        return history


t_start = time.time()
n_lines = 0
buffer = []


def flush(buffer):
    if use_history:
        results = [predict_greedy(line) for line in buffer]
    else:
        results = predict_batch(buffer)
    for line, y_predict in zip(buffer, results):
        if args.debug:
            print("DEBUG: " + "".join(y_predict), file=sys.stderr)
        print(lib.apply_wordseg(line, y_predict))


for line in sys.stdin:
    buffer.append(line.rstrip("\n"))
    n_lines += 1
    if len(buffer) >= args.batch:
        flush(buffer)
        buffer = []
if buffer:
    flush(buffer)

print(f"INFO: {n_lines} 行を {time.time() - t_start:.1f} 秒で処理しました", file=sys.stderr)
