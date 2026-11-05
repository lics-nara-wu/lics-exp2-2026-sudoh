#!/usr/bin/env python3
###
### check_wordseg.py
### 自作ライブラリの extract_features と apply_wordseg が正しく書けているかを確認する（変更不要）
###
### 使い方（自作ライブラリと同じディレクトリで実行する）:
###   python3 check_wordseg.py                     # mylib_wordseg.py を確認
###   python3 check_wordseg.py -l mylib_wordseg2   # mylib_wordseg2.py を確認
###

import sys
import importlib
import traceback
from argparse import ArgumentParser

parser = ArgumentParser(description="自作ライブラリの関数を確認する")
parser.add_argument("-l", "--lib", type=str, default="mylib_wordseg", help="確認するライブラリ (既定値: mylib_wordseg)")
args = parser.parse_args()

try:
    lib = importlib.import_module(args.lib)
except Exception:
    print(f"NG: {args.lib}.py を読み込めませんでした。以下のエラーを確認してください。")
    print("    （よくある原因: 字下げ(インデント)のずれ、かっこの閉じ忘れ、ファイル名の間違い）")
    traceback.print_exc()
    sys.exit(1)

use_history = getattr(lib, "USE_HISTORY", False)
n_ok = 0
n_ng = 0


class NegativeIndexError(IndexError):
    pass


class StrictList(list):
    """ 負のインデックスで参照されたらエラーにするリスト（範囲外参照のミスを見つけるため） """
    def __getitem__(self, key):
        if isinstance(key, int) and key < 0:
            raise NegativeIndexError(f"char_list[{key}] を参照しました（負のインデックス）")
        if isinstance(key, slice) and ((key.start is not None and key.start < 0) or (key.stop is not None and key.stop < 0)):
            raise NegativeIndexError(f"char_list[{key.start}:{key.stop}] を参照しました（負のインデックスを含むスライス）")
        return list.__getitem__(self, key)


print("=== 課題1: extract_features ===")
sentences = ["私は奈良女の学生です", "Nara女子大2026年", "あ"]
all_features = set()
problem = False
for sentence in sentences:
    char_list = StrictList(sentence)
    for i in range(len(char_list) - 1):
        try:
            if use_history:
                X_list = lib.extract_features(char_list, i, ["|"] * i)
            else:
                X_list = lib.extract_features(char_list, i)
        except NegativeIndexError as e:
            print(f"NG: 「{sentence}」の分割候補点 i={i} で {e}")
            print("    Python では char_list[-1] が「最後の文字」を意味するので、エラーにならずに間違った特徴量になってしまいます。")
            print("    i - 1 >= 0 のときだけ char_list[i - 1] を使う、のように if で確認してください。")
            problem = True
            break
        except IndexError as e:
            print(f"NG: 「{sentence}」の分割候補点 i={i} で IndexError: {e}")
            print("    リストの範囲外を参照しています。i + 2 < len(char_list) のときだけ char_list[i + 2] を使う、のように if で確認してください。")
            problem = True
            break
        except Exception as e:
            print(f"NG: 「{sentence}」の分割候補点 i={i} でエラー: {type(e).__name__}: {e}")
            problem = True
            break
        if not isinstance(X_list, list) or not all(isinstance(x, str) for x in X_list):
            print(f"NG: extract_features は文字列のリストを返す必要があります（実際の結果: {X_list!r}）")
            problem = True
            break
        bad = [x for x in X_list if len(x.split()) != 1]
        if bad:
            print(f"NG: 空白を含む（または空の）特徴量があります: {bad!r}")
            print("    特徴量の文字列に空白が入ると、学習時に別々の特徴量に分かれてしまいます。")
            problem = True
            break
        all_features.update(X_list)
    if problem:
        break

if not problem:
    n_ok += 1
    char_list = StrictList("私は奈良女の学生です")
    X0 = lib.extract_features(char_list, 0, []) if use_history else lib.extract_features(char_list, 0)
    print("OK: どの分割候補点でもエラーなく特徴量を抽出できました")
    print(f"    例: 「私」と「は」の間の特徴量 ({len(X0)}個) => {X0}")
    print(f"    3つの文から抽出された特徴量の種類数: {len(all_features)}")
else:
    n_ng += 1

print()
print("=== 課題2: apply_wordseg ===")
tests = [
    ("私はNara WUの学生です", ['|', '|', '-', '-', '-', '|', '-', '|', '|', '-', '|', '-'], "私 は Nara WU の 学生 です"),
    ("私は学生です", ['|', '|', '-', '|', '-'], "私 は 学生 です"),
    ("奈良女子大学", ['-', '-', '-', '-', '-'], "奈良女子大学"),
    ("奈良女子大学", ['|', '|', '|', '|', '|'], "奈 良 女 子 大 学"),
    ("あ", [], "あ"),
    ("Nara WU", ['-', '-', '-', '-', '-'], "Nara WU"),
    ("私はNara WUです", ['|', '|', '-', '-', '-', '-', '-', '|', '-'], "私 は Nara WU です"),
]
for line, labels, expected in tests:
    try:
        result = lib.apply_wordseg(line, labels)
    except Exception as e:
        n_ng += 1
        print(f"NG: apply_wordseg({line!r}, {labels!r}) でエラー: {type(e).__name__}: {e}")
        continue
    if result == expected:
        n_ok += 1
        print(f"OK: {line!r} => {result!r}")
    else:
        n_ng += 1
        print(f"NG: apply_wordseg({line!r}, {labels!r})")
        print(f"    期待される結果: {expected!r}")
        print(f"    実際の結果    : {result!r}")
        if result == "":
            print("    ヒント: 結果が空です。pass が残っていないか、line_wordseg に文字を追加しているか確認してください")
        elif result.replace(" ", "") != expected.replace(" ", ""):
            print("    ヒント: 空白以外の文字が一致していません。文字の追加漏れや重複がないか確認してください")
        elif "  " in result:
            print("    ヒント: 空白が2つ続いています。もともと空白がある箇所に、さらに空白を追加していないか確認してください")

print()
if n_ng == 0:
    print(f"すべてのチェックに合格しました ({n_ok}/{n_ok + n_ng})。学習に進みましょう。")
else:
    print(f"{n_ng}個のチェックが不合格です ({n_ok}/{n_ok + n_ng} 合格)。NG と表示された部分を見直してください。")
    sys.exit(1)
