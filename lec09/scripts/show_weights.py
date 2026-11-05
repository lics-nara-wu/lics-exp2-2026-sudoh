#!/usr/bin/env python3
###
### show_weights.py
### 学習したモデルが、各ラベルについて「どの特徴量（単語）を重視しているか」を表示する（変更不要）
###
### 使い方:
###   python3 show_weights.py -m wrime2.model
###   python3 show_weights.py -m wrime2.model -n 30     # 上位30個を表示
###
### 線形分類器は「特徴量ごとの重み」の足し算でスコアを計算し、スコアが最大のラベルを選ぶ。
### 重みが大きい特徴量ほど、そのラベルらしさを強く表していると解釈できる。
###

import pickle
from argparse import ArgumentParser

parser = ArgumentParser(description="学習したモデルの重みが大きい特徴量を表示する")
parser.add_argument("-m", "--model", type=str, required=True, help="学習済みモデルファイル")
parser.add_argument("-n", "--num", type=int, default=20, help="ラベルごとに表示する特徴量の数 (既定値: 20)")
args = parser.parse_args()

with open(args.model, 'rb') as rh:
    model_pipeline = pickle.load(rh)

vectorizer = model_pipeline[0]    ### パイプラインの1段目: 特徴量抽出 (CountVectorizer など)
classifier = model_pipeline[-1]   ### パイプラインの最後: 分類器 (LinearSVC など)

if not hasattr(classifier, "coef_"):
    raise SystemExit("ERROR: この分類器には重み (coef_) がありません（線形分類器ではない可能性があります）")

feature_names = vectorizer.get_feature_names_out()
print(f"特徴量の数: {len(feature_names)}")

for label, weights in zip(classifier.classes_, classifier.coef_):
    print()
    print(f"=== ラベル {label} の重みが大きい特徴量 上位{args.num}個 ===")
    top = weights.argsort()[::-1][:args.num]
    print("  " + "  ".join(f"{feature_names[j]}({weights[j]:+.2f})" for j in top))
