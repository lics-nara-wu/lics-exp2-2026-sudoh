#!/usr/bin/env python3
###
### segment_wrime.py
### 【発展課題A】第9回の WRIME のデータを、自作の単語分割モデルで分かち書きし直す（変更不要）
###
### 第9回で作った「分かち書きしていない」JSON (wrime_v2_sentiment.json) を入力にして、
### 同じ形式の JSON を出力する。出力したJSONは第9回のプログラムでそのまま使える。
###
### 使い方:
###   # 自作の単語分割モデルで分かち書き
###   python3 segment_wrime.py -m wordseg2.model ${EXPDIR}/data/wrime_v2_sentiment.json ${EXPDIR}/data/wrime_v2_sentiment.myseg.json
###   # 1文字ずつに区切る（比較用）
###   python3 segment_wrime.py --char ${EXPDIR}/data/wrime_v2_sentiment.json ${EXPDIR}/data/wrime_v2_sentiment.char.json
###

import os
import sys
import json
import time
import pickle
import importlib
from argparse import ArgumentParser

parser = ArgumentParser(description="WRIME のJSONを自作の単語分割モデルで分かち書きし直す")
parser.add_argument("-m", "--model", type=str, default=None, help="単語分割の学習済みモデル")
parser.add_argument("--char", action="store_true", help="モデルを使わず、1文字ずつ空白で区切る")
parser.add_argument("-f", "--force", action="store_true", help="出力ファイルが既にあっても上書きする")
parser.add_argument("input", type=str, help="分かち書きしていないWRIMEのJSON (wrime_v2_sentiment.json)")
parser.add_argument("output", type=str, help="出力するJSON")
args = parser.parse_args()

if args.model is None and not args.char:
    sys.exit("ERROR: -m でモデルを指定するか、--char を指定してください。")
if os.path.exists(args.output) and not args.force:
    sys.exit(f"ERROR: {args.output} は既に存在します。上書きするときは -f をつけてください。")

with open(args.input, 'r', encoding='utf-8') as rh:
    DATASET = json.load(rh)

if args.char:
    def segment_all(sentences):
        return [" ".join(c for c in s if c != " ") for s in sentences]
else:
    with open(args.model, 'rb') as rh:
        saved = pickle.load(rh)
    pipeline = saved["pipeline"]
    lib = importlib.import_module(saved["lib"])
    if getattr(lib, "USE_HISTORY", False):
        sys.exit("ERROR: 直前のラベルを使うモデル（発展課題B）にはこのプログラムは対応していません。")

    def segment_all(sentences):
        X_all, spans = [], []
        for s in sentences:
            char_list = [c for c in s if c != " "]
            start = len(X_all)
            for i in range(len(char_list) - 1):
                X_all.append(" ".join(lib.extract_features(char_list, i)))
            spans.append((start, len(X_all)))
        y_all = pipeline.predict(X_all)
        return [lib.apply_wordseg(s, list(y_all[a:b])) for s, (a, b) in zip(sentences, spans)]

t_start = time.time()
OUTPUT = {}
for key in DATASET:
    sentences = [d["Sentence"].replace("\n", " ") for d in DATASET[key]]
    segmented = segment_all(sentences)
    OUTPUT[key] = [{"Sentence": seg, "Writer_Sentiment": d["Writer_Sentiment"]} for seg, d in zip(segmented, DATASET[key])]
    print(f"INFO: {key}: {len(segmented)} 文 例: {segmented[0]}", file=sys.stderr)

with open(args.output, 'w', encoding='utf-8') as wh:
    json.dump(OUTPUT, wh, ensure_ascii=False)
print(f"Success! {args.output} に保存しました（{time.time() - t_start:.0f} 秒）。", file=sys.stderr)
