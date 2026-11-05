#!/usr/bin/env python3
###
### wordseg-evaluate.py
### 分かち書きの結果を、正解（ラベルつきデータ）と比べて評価する（変更不要）
###
### 使い方:
###   python3 wordseg-evaluate.py -r ${DATADIR}/jawiki-20241201-pages-test.ja.tok.label test.seg
###   python3 wordseg-evaluate.py -r ${DATADIR}/jawiki-20241201-pages-test.ja.tok.label -n 1000 test.seg  # 先頭1000行だけ
###
### 表示される評価値:
###   (1) 境界の正解率 : 分割候補点（もともと空白の箇所を除く）のうち、ラベルが正解と一致した割合
###   (2) 境界の適合率・再現率・F値 : 「分割する(|)」と予測した箇所についての評価
###   (3) 単語の適合率・再現率・F値 : 単語単位で、正解と完全に一致した単語の割合
###

import sys
from argparse import ArgumentParser

parser = ArgumentParser(description="分かち書きの結果を評価する")
parser.add_argument("-r", "--reference", type=str, required=True, help="正解データ (.ja.tok.label 形式)")
parser.add_argument("-n", "--num", type=int, default=None, help="先頭から何行を評価するか (既定値: すべて)")
parser.add_argument("hypothesis", type=str, help="分かち書きの結果 (wordseg-predict.py の出力)")
args = parser.parse_args()


def labels_from_labeled(line):
    """ ラベルつきの行から (文字のリスト, ラベルのリスト) を作る """
    chars = [line[k] for k in range(0, len(line), 2)]
    labels = [line[k] for k in range(1, len(line), 2)]
    return chars, labels


def labels_from_segmented(line):
    """ 分かち書きされた行から (文字のリスト, ラベルのリスト) を作る（空白は "|" とみなす） """
    chars = []
    labels = []
    boundary = False
    for c in line:
        if c == " ":
            boundary = True
            continue
        if chars:
            labels.append("|" if boundary else "-")
        chars.append(c)
        boundary = False
    return chars, labels


def word_spans(labels):
    """ ラベル列から単語の (開始位置, 終了位置) の集合を作る """
    spans = set()
    start = 0
    for k, lab in enumerate(labels):
        if lab != "-":
            spans.add((start, k + 1))
            start = k + 1
    spans.add((start, len(labels) + 1))
    return spans


n_gap = n_gap_correct = 0
tp = fp = fn = 0
n_ref_words = n_hyp_words = n_correct_words = 0
n_lines = 0

with open(args.reference, 'rt', encoding='utf-8') as rh, open(args.hypothesis, 'rt', encoding='utf-8') as hh:
    for lineno, (rline, hline) in enumerate(zip(rh, hh), start=1):
        if args.num is not None and lineno > args.num:
            break
        rchars, rlabels = labels_from_labeled(rline.rstrip("\n"))
        hchars, hlabels = labels_from_segmented(hline.rstrip("\n"))
        if rchars != hchars:
            print(f"ERROR: {lineno}行目の文字が正解データと一致しません。", file=sys.stderr)
            print(f"  正解      : {''.join(rchars)}", file=sys.stderr)
            print(f"  分かち書き: {''.join(hchars)}", file=sys.stderr)
            print("  ヒント: apply_wordseg で文字が抜けたり重複したりしていないか、評価データと正解データの組み合わせが合っているか確認してください。", file=sys.stderr)
            sys.exit(1)
        n_lines += 1

        ### (1)(2) 境界の評価（もともと空白の箇所は除く）
        for r, h in zip(rlabels, hlabels):
            if r == " ":
                continue
            n_gap += 1
            if r == h:
                n_gap_correct += 1
            if h == "|" and r == "|":
                tp += 1
            elif h == "|" and r == "-":
                fp += 1
            elif h == "-" and r == "|":
                fn += 1

        ### (3) 単語の評価
        rspans = word_spans(rlabels)
        hspans = word_spans(hlabels)
        n_ref_words += len(rspans)
        n_hyp_words += len(hspans)
        n_correct_words += len(rspans & hspans)


def prf(n_correct, n_predicted, n_reference):
    p = n_correct / n_predicted if n_predicted else 0.0
    r = n_correct / n_reference if n_reference else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


print(f"評価した行数: {n_lines}")
print(f"(1) 境界の正解率            : {100 * n_gap_correct / n_gap:.2f} %  ({n_gap_correct}/{n_gap})")
bp, br, bf = prf(tp, tp + fp, tp + fn)
print(f"(2) 境界の適合率/再現率/F値 : {100 * bp:.2f} / {100 * br:.2f} / {100 * bf:.2f}")
wp, wr, wf = prf(n_correct_words, n_hyp_words, n_ref_words)
print(f"(3) 単語の適合率/再現率/F値 : {100 * wp:.2f} / {100 * wr:.2f} / {100 * wf:.2f}  (正解 {n_ref_words}語, 出力 {n_hyp_words}語, 一致 {n_correct_words}語)")
