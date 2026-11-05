#!/usr/bin/env python3
###
### check_lec09.py
### mylib_wrime2.py の関数が正しく書けているかを確認するためのプログラム（変更不要）
###
### 使い方（mylib_wrime2.py と同じディレクトリで実行する）:
###   python3 check_lec09.py
###

import sys
import traceback

try:
    import mylib_wrime2 as lib
except Exception:
    print("NG: mylib_wrime2.py を読み込めませんでした。以下のエラーを確認してください。")
    print("    （よくある原因: 字下げ(インデント)のずれ、かっこの閉じ忘れ、同じディレクトリに mylib_wrime2.py がない）")
    traceback.print_exc()
    sys.exit(1)

n_ok = 0
n_ng = 0


def check(name, func, args, expected, hint=""):
    """ func(*args) の結果が expected と一致するかを確認して表示する """
    global n_ok, n_ng
    call = f"{name}({', '.join(repr(a) for a in args)})"
    try:
        result = func(*args)
    except Exception as e:
        n_ng += 1
        print(f"NG: {call} でエラーが発生しました: {type(e).__name__}: {e}")
        if hint:
            print(f"    ヒント: {hint}")
        return
    if result == expected:
        n_ok += 1
        print(f"OK: {call} => {result!r}")
    else:
        n_ng += 1
        print(f"NG: {call}")
        print(f"    期待される結果: {expected!r}")
        print(f"    実際の結果    : {result!r}")
        if result is None:
            print("    ヒント: 結果が None のときは、return を書き忘れているか、pass が残っている可能性があります")
        elif hint:
            print(f"    ヒント: {hint}")


print("=== TODO 1: polarity3 ===")
for score, expected in [(2, 1), (1, 1), (0, 0), (-1, -1), (-2, -1)]:
    check("polarity3", lib.polarity3, [score], expected, "0より大きいときは1、0より小さいときは-1、それ以外は0を返します")

print()
print("=== TODO 2: extract_wrime2 ===")
toy_dataset = {
    'train': [
        {'Sentence': '今日 は 楽しかっ た', 'Writer_Sentiment': 2},
        {'Sentence': '雨 が 降っ て いる', 'Writer_Sentiment': 0},
        {'Sentence': '少し 疲れ た', 'Writer_Sentiment': -1},
    ],
    'dev': [
        {'Sentence': 'ケーキ おいしい', 'Writer_Sentiment': 1},
    ],
    'test': [],
}
check("extract_wrime2", lib.extract_wrime2, [toy_dataset, 'train'],
      (['今日 は 楽しかっ た', '雨 が 降っ て いる', '少し 疲れ た'], [1, 0, -1]),
      "data['Sentence'] を X_str に、polarity3(data['Writer_Sentiment']) を y に append します")
check("extract_wrime2", lib.extract_wrime2, [toy_dataset, 'dev'],
      (['ケーキ おいしい'], [1]),
      "key で指定された部分 (dataset[key]) だけを使います")

print()
print("=== TODO 3: compute_accuracy ===")
check("compute_accuracy", lib.compute_accuracy, [[1, 0, -1, 1], [1, 1, -1, 1]], 0.75,
      "一致した個数 n_correct を数えて、全体の個数で割ります")
check("compute_accuracy", lib.compute_accuracy, [[1, 0, -1], [1, 0, -1]], 1.0,
      "すべて一致していれば 1.0 になります")
check("compute_accuracy", lib.compute_accuracy, [[1, 0, -1], [0, 1, 0]], 0.0,
      "1つも一致していなければ 0.0 になります")

print()
if n_ng == 0:
    print(f"すべてのチェックに合格しました ({n_ok}/{n_ok + n_ng})。学習プログラムに進みましょう。")
else:
    print(f"{n_ng}個のチェックが不合格です ({n_ok}/{n_ok + n_ng} 合格)。NG と表示された関数を見直してください。")
    sys.exit(1)
