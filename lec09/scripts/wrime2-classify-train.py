#!/usr/bin/env python3
###
### wrime2-classify-train.py
### WRIME ver.2 の学習データ (train) で感情極性の分類モデルを学習し、ファイルに保存する
###
### 使い方:
###   python3 wrime2-classify-train.py -m wrime2.model ${EXPDIR}/data/wrime_v2_sentiment.tok.json
###
### このプログラムは「お手本」です。そのまま動きます（mylib_wrime2.py が完成していれば）。
### 推論用・評価用のプログラムを作るときに、このプログラムの書き方を参考にしてください。
###

import os
import sys
import json
import pickle
from argparse import ArgumentParser

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline

### 自作ライブラリ (mylib_wrime2.py) から関数を読み込む
from mylib_wrime2 import extract_wrime2, compute_accuracy


### (1) コマンドライン引数・オプションの設定
###     argparse の使い方: README_python.md の「argparse」を参照
parser = ArgumentParser(description="WRIME ver.2 で感情極性の分類モデルを学習する")
parser.add_argument("-m", "--model", type=str, required=True, help="出力するモデルファイル")
parser.add_argument("-f", "--force", action="store_true", help="モデルファイルが既にあっても上書きする")
parser.add_argument("-C", type=float, default=1.0, help="LinearSVC の正則化パラメータ C (既定値: 1.0)")
parser.add_argument("data", type=str, help="extract_wrime_v2_data.py で作成したJSONファイル")
args = parser.parse_args()
### ↑ これで args.model, args.force, args.C, args.data に指定した値が入る

### モデルファイルが既に存在する場合は、うっかり上書きしないように止める
if os.path.exists(args.model) and not args.force:
    sys.exit(f"ERROR: {args.model} は既に存在します。別の名前にするか、上書きするときは -f をつけてください。")


### (2) JSON形式のデータを読み込む（train/dev/test がすべて入っている）
with open(args.data, 'r', encoding='utf-8') as rh:
    DATASET = json.load(rh)


### (3) 学習データ (train) から 文のリスト と ラベルのリスト を取り出す
X_train_str, y_train = extract_wrime2(DATASET, 'train')
print(f"INFO: 学習データ {len(y_train)} 文を読み込みました", file=sys.stderr)
print(f"INFO: 1文目: {X_train_str[0]} => ラベル {y_train[0]}", file=sys.stderr)


### (4) 分類モデルの定義
###   CountVectorizer : 文を空白で区切って単語の列とし、各単語を特徴量にする (Bag-of-Words)
###       token_pattern=r"\S+" : 「空白以外の文字のかたまり」を1単語とみなす
###                              （指定しないと、1文字の単語「え」「何」「！」などが捨てられてしまう）
###       binary=True          : 単語の出現回数ではなく「出現したか (1) / しなかったか (0)」を値にする
###   LinearSVC       : 分類器の一種（線形サポートベクトル分類器）
###       C : 正則化パラメータ。小さいほど「学習データに合わせすぎない」ように学習する（-C オプションで変更できる）
###   make_pipeline   : 特徴量の抽出と分類器をつなげて1つのモデルとして扱えるようにする
model_pipeline = make_pipeline(
    CountVectorizer(token_pattern=r"\S+", binary=True),
    LinearSVC(C=args.C, random_state=42),
)


### (5) モデルの学習（ここで機械学習が行われる）
model_pipeline.fit(X_train_str, y_train)

### 参考: 学習データ自身に対する正解率（学習データは「答えを見て」学習しているので高めに出る）
y_train_predict = model_pipeline.predict(X_train_str)
print(f"INFO: 学習データでの正解率: {100 * compute_accuracy(y_train, y_train_predict):.1f} %", file=sys.stderr)


### (6) 学習したモデルをファイルに保存する
with open(args.model, 'wb') as wh:
    pickle.dump(model_pipeline, wh)
print(f"Success! 学習したモデルを {args.model} に保存しました。", file=sys.stderr)
