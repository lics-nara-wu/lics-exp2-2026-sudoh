#!/usr/bin/env python3
###
### show_features.py
### 文の各分割候補点で、自作の extract_features がどんな特徴量を抽出しているかを表示する（変更不要）
###
### 使い方:
###   python3 show_features.py "私は奈良女の学生です"
###   python3 show_features.py -l mylib_wordseg2 "私は奈良女の学生です"
###   python3 show_features.py -m wordseg.model "私は奈良女の学生です"   # 学習済みモデルの予測と特徴量の重みも表示
###

import sys
import pickle
import importlib
from argparse import ArgumentParser

parser = ArgumentParser(description="分割候補点ごとの特徴量を表示する")
parser.add_argument("-l", "--lib", type=str, default=None, help="自作ライブラリ (既定値: mylib_wordseg、-m を指定したときはモデルに記録されたもの)")
parser.add_argument("-m", "--model", type=str, default=None, help="学習済みモデル（指定すると予測ラベルと重みも表示する）")
parser.add_argument("sentence", type=str, help="分かち書きされていない文")
args = parser.parse_args()

pipeline = None
lib_name = args.lib or "mylib_wordseg"
if args.model:
    with open(args.model, 'rb') as rh:
        saved = pickle.load(rh)
    pipeline = saved["pipeline"]
    lib_name = args.lib or saved["lib"]
lib = importlib.import_module(lib_name)
use_history = getattr(lib, "USE_HISTORY", False)

char_list = [c for c in args.sentence if c != " "]
history = []
if pipeline is not None:
    vocab = pipeline[0].vocabulary_
    weights = pipeline[-1].coef_[0]
    bias = pipeline[-1].intercept_[0]
    pos_label = pipeline[-1].classes_[1]
    print(f"バイアス: {bias:+.3f}（スコアが正なら「{pos_label}」）")

for i in range(len(char_list) - 1):
    X_list = lib.extract_features(char_list, i, history) if use_history else lib.extract_features(char_list, i)
    print(f"[{i}] 「{char_list[i]}」と「{char_list[i + 1]}」の間")
    if pipeline is None:
        print("    " + "  ".join(X_list))
        history.append("|")
    else:
        parts = []
        score = bias
        for f in X_list:
            if f in vocab:
                w = weights[vocab[f]]
                score += w
                parts.append(f"{f}({w:+.2f})")
            else:
                parts.append(f"{f}(未知)")
        label = pos_label if score > 0 else pipeline[-1].classes_[0]
        history.append(label)
        print("    " + "  ".join(parts))
        print(f"    => スコア {score:+.3f} → 予測ラベル「{label}」")
