#!/usr/bin/env python3
###
### wordseg-train.py
### 単語分割（分割する/しないの二値分類）のモデルを学習する（変更不要）
###
### 使い方:
###   python3 wordseg-train.py -m wordseg.model ${DATADIR}/jawiki-20241201-pages-train-tiny.ja.tok.label
###   python3 wordseg-train.py -l mylib_wordseg2 -m wordseg2.model ${DATADIR}/jawiki-20241201-pages-train-tiny.ja.tok.label
###
###   -l で特徴量抽出に使う自作ライブラリを指定する（既定値: mylib_wordseg）
###   使ったライブラリの名前はモデルファイルにも記録され、予測時には自動的に同じものが使われる
###

import sys
import os
import time
import pickle
import importlib
from argparse import ArgumentParser

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline


parser = ArgumentParser(description="単語分割モデルを学習する")
parser.add_argument("-m", "--model", type=str, required=True, help="出力するモデルファイル")
parser.add_argument("-l", "--lib", type=str, default="mylib_wordseg", help="特徴量抽出に使う自作ライブラリ (既定値: mylib_wordseg)")
parser.add_argument("-C", type=float, default=0.1, help="LinearSVC の正則化パラメータ C (既定値: 0.1)")
parser.add_argument("-f", "--force", action="store_true", help="モデルファイルが既にあっても上書きする")
parser.add_argument("-d", "--debug", action="store_true", help="最初の数例の特徴量を表示する")
parser.add_argument("traindata", type=str, help="学習データ (.ja.tok.label 形式)")
args = parser.parse_args()

if os.path.exists(args.model) and not args.force:
    sys.exit(f"ERROR: {args.model} は既に存在します。別の名前にするか、上書きするときは -f をつけてください。")

### 自作ライブラリを読み込む（-l で指定した名前の .py ファイル）
lib = importlib.import_module(args.lib)
use_history = getattr(lib, "USE_HISTORY", False)   ### 発展課題B（直前のラベルを使う）用


def parse_labeled_line(line):
    """ ラベルつきの文字列を「文字のリスト」と「ラベルのリスト」に分ける
        例: "私|は|奈-良" => (['私','は','奈','良'], ['|','|','-'])
        文字とラベルは交互に並んでいる。ラベルは "-", "|", " " の3種類。
        形式が正しくない行は (None, None) を返す。
    """
    char_list = []
    label_list = []
    for k, c in enumerate(line):
        if k % 2 == 0:
            char_list.append(c)
        else:
            if c not in ("-", "|", " "):
                return None, None
            label_list.append(c)
    if len(char_list) != len(label_list) + 1:
        return None, None
    return char_list, label_list


### 学習データを読み込み、分割候補点ごとに 特徴量 と ラベル の組を作る
X_train_str = []   ### 特徴量（空白区切りの文字列）のリスト
y_train = []       ### ラベル ("-" か "|") のリスト
n_lines = n_skipped = 0
t_start = time.time()
with open(args.traindata, 'rt', encoding='utf-8') as rh:
    for line in rh:
        line = line.rstrip("\n")
        char_list, label_list = parse_labeled_line(line)
        if char_list is None:
            n_skipped += 1
            continue
        n_lines += 1
        ### 直前までのラベルの履歴（もともとの空白は「分割する」とみなす）
        history = ["|" if lab == " " else lab for lab in label_list]
        for i in range(len(label_list)):
            if label_list[i] == " ":
                continue   ### もともと空白がある箇所は分類する必要がないのでスキップ
            if use_history:
                X_list = lib.extract_features(char_list, i, history)
            else:
                X_list = lib.extract_features(char_list, i)
            X_train_str.append(" ".join(X_list))
            y_train.append(label_list[i])
            if args.debug and len(y_train) <= 10:
                print(f"DEBUG: 「{char_list[i]}」と「{char_list[i + 1]}」の間: ラベル {label_list[i]} 特徴量 {X_list}", file=sys.stderr)

print(f"INFO: {n_lines} 行から {len(y_train)} 個の学習事例を作成しました（形式エラーでスキップした行: {n_skipped}）", file=sys.stderr)
if len(y_train) == 0:
    sys.exit("ERROR: 学習事例がありません。学習データのファイルを確認してください。")
print(f"INFO: 「分割する(|)」の割合: {100 * y_train.count('|') / len(y_train):.1f} %", file=sys.stderr)

### 分類モデルの定義
###   CountVectorizer(token_pattern=r"\S+", lowercase=False)
###     … 空白で区切られた特徴量の文字列を、そのまま1つの特徴量として扱う
###       （既定の設定のままだと "L0:私" が "l0" になってしまい、文字の情報が消える）
model_pipeline = make_pipeline(
    CountVectorizer(token_pattern=r"\S+", lowercase=False),
    LinearSVC(C=args.C, random_state=42),
)
model_pipeline.fit(X_train_str, y_train)
print(f"INFO: 特徴量の種類数: {len(model_pipeline[0].vocabulary_)}", file=sys.stderr)
print(f"INFO: 学習時間: {time.time() - t_start:.1f} 秒", file=sys.stderr)

### モデルと、使ったライブラリの名前をあわせて保存する
with open(args.model, 'wb') as wh:
    pickle.dump({"lib": args.lib, "pipeline": model_pipeline}, wh)
print(f"Success! 学習したモデルを {args.model} に保存しました（ライブラリ: {args.lib}）。", file=sys.stderr)
