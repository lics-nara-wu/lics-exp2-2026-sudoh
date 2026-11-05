#!/usr/bin/env python3
###
### wrime2-classify-sentence.py
### 自分で入力した文の感情極性を、学習済みモデルで判定する（変更不要）
###
### 使い方（1行に1文を入力する。終わるときは Ctrl-D）:
###   python3 wrime2-classify-sentence.py -m wrime2.model
###   echo "このパスタマジヤバい" | python3 wrime2-classify-sentence.py -m wrime2.model
###
### 注意: 分かち書きの方法は、モデルを学習したときのデータと揃える必要がある
###   -t mecab : MeCabで分かち書きする（wrime_v2_sentiment.tok.json で学習したモデル向け、既定値）
###   -t none  : 分かち書きしない（wrime_v2_sentiment.json で学習したモデル向け）
###

import sys
import pickle
from argparse import ArgumentParser

parser = ArgumentParser(description="入力した文の感情極性を判定する")
parser.add_argument("-m", "--model", type=str, required=True, help="学習済みモデルファイル")
parser.add_argument("-t", "--tokenizer", type=str, default="mecab", choices=["mecab", "none"], help="分かち書きの方法 (既定値: mecab)")
args = parser.parse_args()

with open(args.model, 'rb') as rh:
    model_pipeline = pickle.load(rh)

tagger = None
if args.tokenizer == "mecab":
    from MeCab import Tagger
    tagger = Tagger("-Owakati")

LABEL_NAMES = {1: "ポジティブ", 0: "ニュートラル", -1: "ネガティブ"}

if sys.stdin.isatty():
    print("文を入力してください（終わるときは Ctrl-D）", file=sys.stderr)

for line in sys.stdin:
    line = line.strip()
    if line == "":
        continue
    text = tagger.parse(line).strip() if tagger is not None else line
    label = model_pipeline.predict([text])[0]
    print(f"{LABEL_NAMES.get(label, label)} ({label})\t分かち書き: {text}")
