#!/usr/bin/env python3
###
### show_bow.py
### Bag-of-Words (BoW) が実際にどのようなベクトルになるのかを確認するためのプログラム（変更不要）
###
### 使い方:
###   python3 show_bow.py
###   python3 show_bow.py "この パスタ マジ ヤバい" "その パスタ ヤバい"   # 自分で文を与えることもできる
###

import sys
from sklearn.feature_extraction.text import CountVectorizer

if len(sys.argv) > 1:
    sentences = sys.argv[1:]
else:
    sentences = [
        "この パスタ マジ ヤバい",
        "その パスタ は おいしく ない",
        "マジ で 眠い 眠い",
    ]

vectorizer = CountVectorizer(token_pattern=r"\S+")
X = vectorizer.fit_transform(sentences)   ### 文のリスト → BoWベクトルの並び（行列）
vocab = vectorizer.get_feature_names_out() ### 各次元に対応する単語

print(f"語彙（{len(vocab)}語、この順番でベクトルの次元に対応する）:")
for j, word in enumerate(vocab):
    print(f"  {j:2d}次元目: {word}")

print()
print("各文のBoWベクトル（各次元の数字 = その単語が文中に何回出てきたか）:")
for sentence, row in zip(sentences, X.toarray()):
    print(f"  {row}  ← 「{sentence}」")

print()
print("ポイント:")
print("  - 単語の順番の情報は失われる（「パスタ マジ」も「マジ パスタ」も同じベクトルになる）")
print("  - 実際のデータでは語彙が数万語になるので、ほとんどの次元が 0 の長いベクトルになる")
