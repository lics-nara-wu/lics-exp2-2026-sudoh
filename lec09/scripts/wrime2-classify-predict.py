#!/usr/bin/env python3
###
### wrime2-classify-predict.py
### 学習済みモデルを使って、WRIME ver.2 の文の感情極性ラベルを予測し、1行に1つずつ出力する
###
### 完成したときの使い方（この形で動くように作る）:
###   python3 wrime2-classify-predict.py -m wrime2.model -s dev ${EXPDIR}/data/wrime_v2_sentiment.tok.json > dev.pred
###   python3 wrime2-classify-predict.py -m wrime2.model -s test ${EXPDIR}/data/wrime_v2_sentiment.tok.json > test.pred
###
### 【課題】TODO と書かれた部分を完成させてください。
###         wrime2-classify-train.py（お手本）の書き方を参考にしましょう。
###

import sys
import json
import pickle
from argparse import ArgumentParser

from mylib_wrime2 import extract_wrime2


### (1) コマンドライン引数・オプションの設定
parser = ArgumentParser(description="学習済みモデルで WRIME ver.2 の文の感情極性を予測する")
##### TODO 1: parser.add_argument() を使って、次の3つを指定できるようにする
#####   - 学習済みモデルファイル   : -m / --model （必須）
#####   - 予測するデータの種類     : -s / --split （"dev" か "test" など。指定しないときは "dev"）
#####       ヒント: default="dev" と書くと、指定しなかったときの値になる
#####   - JSONファイル            : data （オプション記号のない引数）
#####
##### ここから書く

args = parser.parse_args()


### (2) JSONファイルを読み込む
with open(args.data, 'r', encoding='utf-8') as rh:
    DATASET = json.load(rh)

### (3) 学習済みモデルを読み込む
##### TODO 2: 学習用プログラムでモデルを保存した部分 (pickle.dump) を参考に、
#####         pickle.load() でモデルを読み込んで model_pipeline という変数に入れる
#####   ヒント: 保存するときは 'wb' (write binary)、読み込むときは 'rb' (read binary) でファイルを開く
#####
##### ここから書く


### (4) 指定された部分 (dev や test) の文とラベルを取り出す
X_str, y_true = extract_wrime2(DATASET, args.split)

### (5) 予測する（正解ラベル y_true はここでは使わない）
y_predict = model_pipeline.predict(X_str)

### (6) 予測ラベルを1行に1つずつ出力する
##### TODO 3: for文を使って、y_predict の要素を1つずつ print する
#####
##### ここから書く


print(f"INFO: {args.split} の {len(y_predict)} 文の予測ラベルを出力しました", file=sys.stderr)
