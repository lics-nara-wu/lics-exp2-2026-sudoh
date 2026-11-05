#!/usr/bin/env python3
###
### wrime2-classify-evaluate.py
### 感情極性の予測結果を正解と比べて評価する
###
### 完成したときの使い方（この形で動くように作る）:
###   python3 wrime2-classify-evaluate.py -s dev ${EXPDIR}/data/wrime_v2_sentiment.tok.json dev.pred
###
### 【課題】TODO と書かれた部分を完成させてください。
###

import sys
import json
from collections import Counter
from argparse import ArgumentParser

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from mylib_wrime2 import extract_wrime2, compute_accuracy


### (1) コマンドライン引数・オプションの設定
parser = ArgumentParser(description="感情極性の予測結果を評価する")
##### TODO 1: parser.add_argument() を使って、次の3つを指定できるようにする
#####   - 評価するデータの種類 : -s / --split （指定しないときは "dev"）
#####   - JSONファイル        : data       （オプション記号のない引数、1つ目）
#####   - 予測結果のファイル   : prediction （オプション記号のない引数、2つ目）
#####
##### ここから書く

args = parser.parse_args()


### (2) JSONファイルを読み込む
with open(args.data, 'r', encoding='utf-8') as rh:
    DATASET = json.load(rh)

### (3) 予測結果のファイルを読み込み、ラベルを y_predict に格納する
y_predict = []
with open(args.prediction, 'r', encoding='utf-8') as rh:
    for line in rh:
        ##### TODO 2: 1行ずつ読み込んだラベルを y_predict に追加する
        #####   注意1: line の末尾には改行文字 "\n" がついているので rstrip("\n") で取り除く
        #####   注意2: ファイルから読んだ "1" や "-1" は文字列なので、int() で整数に変換してから追加する
        #####
        ##### ここから書く（次の行の pass は消すこと）
        pass


##### ここから下は変更不要
LABELS = [1, 0, -1]
LABEL_NAMES = ["ポジティブ(1)", "ニュートラル(0)", "ネガティブ(-1)"]

X_str, y_true = extract_wrime2(DATASET, args.split)
if len(y_true) != len(y_predict):
    sys.exit(f"ERROR: 正解 ({len(y_true)}個) と予測 ({len(y_predict)}個) の数が違います。--split の指定と予測ファイルが合っているか確認してください。")

print(f"=== {args.split} の評価結果 ({len(y_true)} 文) ===")
print(f"正解率 (自作の compute_accuracy) : {100 * compute_accuracy(y_true, y_predict):.1f} %")
print(f"正解率 (scikit-learn)            : {100 * accuracy_score(y_true, y_predict):.1f} %")

### 多数派ベースライン: 学習データで一番多いラベルを、どんな文に対しても答え続けた場合の正解率
### 「分類器の正解率がこれを上回っているか？」が、まず確認すべきこと
_, y_train = extract_wrime2(DATASET, 'train')
majority_label, _ = Counter(y_train).most_common(1)[0]
baseline_accuracy = compute_accuracy(y_true, [majority_label] * len(y_true))
print(f"参考: 多数派ベースライン (学習データで最も多いラベル {majority_label} を常に答えた場合) : {100 * baseline_accuracy:.1f} %")

print()
print("=== 混同行列（行: 正解ラベル、列: 予測ラベル）===")
cm = confusion_matrix(y_true, y_predict, labels=LABELS)
print(" " * 16 + "".join(f"{name:>16}" for name in LABEL_NAMES))
for name, row in zip(LABEL_NAMES, cm):
    print(f"{name:>16}" + "".join(f"{v:>16}" for v in row))

print()
print("=== ラベルごとの適合率 (precision)・再現率 (recall)・F値 (f1-score) ===")
print(classification_report(y_true, y_predict, labels=LABELS, target_names=LABEL_NAMES, digits=3, zero_division=0))
