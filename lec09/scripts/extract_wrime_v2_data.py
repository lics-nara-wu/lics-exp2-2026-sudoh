#!/usr/bin/env python3
###
### extract_wrime_v2_data.py
### WRIME ver.2 から「文」と「書き手の感情極性 (Writer_Sentiment)」だけを取り出し、JSON形式で保存する
### （このファイルは変更不要です）
###
### 使い方:
###   python3 extract_wrime_v2_data.py -t ${EXPDIR}/data/wrime_v2_sentiment.tok.json   # MeCabで分かち書きする
###   python3 extract_wrime_v2_data.py    ${EXPDIR}/data/wrime_v2_sentiment.json       # 分かち書きしない
###
### 出力されるJSONの形式:
###   {"train": [{"Sentence": "文", "Writer_Sentiment": 2}, ...],
###    "dev":   [...],
###    "test":  [...]}
###

import os
import sys
import json
from csv import DictReader
from argparse import ArgumentParser

### WRIME ver.2 データの置き場所
### 環境変数 WRIME_V2 が設定されていればそれを使い、なければ以下のパスを使う
DEFAULT_WRIME_V2 = os.environ.get("WRIME_V2", "/export/unix-files/sudoh/Project/Exp2/2026/wrime/wrime-ver2.tsv")

parser = ArgumentParser(description="WRIME ver.2 から文と感情極性を取り出してJSONで保存する")
parser.add_argument("-f", "--force", action="store_true", help="出力ファイルが既にあっても上書きする")
parser.add_argument("-t", "--tokenize", action="store_true", help="MeCabで分かち書きする (mecab-python3 と unidic-lite が必要)")
parser.add_argument("-w", "--wrime", type=str, default=DEFAULT_WRIME_V2, metavar="TSV", help=f"WRIME ver.2 のTSVファイル (既定値: {DEFAULT_WRIME_V2})")
parser.add_argument("output", type=str, metavar="FILE", help="出力するJSONファイル")
args = parser.parse_args()

if os.path.exists(args.output) and not args.force:
    sys.exit(f"ERROR: {args.output} は既に存在します。上書きするときは -f をつけてください。")

if not os.path.exists(args.wrime):
    sys.exit(f"ERROR: WRIMEのデータ {args.wrime} が見つかりません。")

tagger = None
if args.tokenize:
    from MeCab import Tagger
    tagger = Tagger("-Owakati")

DATA = {'train': [], 'dev': [], 'test': []}
with open(args.wrime, 'rt', encoding='utf-8') as rfp:
    tsvreader = DictReader(rfp, delimiter='\t')
    for row in tsvreader:
        sentence = row['Sentence']
        if tagger is not None:
            sentence = tagger.parse(sentence).strip()
        DATA[row['Train/Dev/Test']].append({'Sentence': sentence, 'Writer_Sentiment': int(row['Writer_Sentiment'])})

with open(args.output, 'wt', encoding='utf-8') as wfp:
    json.dump(DATA, wfp, ensure_ascii=False)

for key in DATA:
    print(f"INFO: {key}: {len(DATA[key])} 文", file=sys.stderr)
print(f"Success! {args.output} に保存しました。", file=sys.stderr)
