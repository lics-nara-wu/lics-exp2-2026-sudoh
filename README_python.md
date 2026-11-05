# この実験で使う Python の機能

質問などで共有が必要になったときには、随時追記します。

- [Python 3.12 ドキュメント](https://docs.python.org/ja/3.12/)
- [Python 3.12 標準ライブラリリファレンス](https://docs.python.org/ja/3.12/library/index.html)

## 目次

- [リスト](#リスト)
- [リストのスライスと範囲](#リストのスライスと範囲)
- [文字列](#文字列)
- [辞書 (dict)](#辞書-dict)
- [JSON ファイルの読み込み](#json-ファイルの読み込み)
- [テキストファイルの読み込み](#テキストファイルの読み込み)
- [for 文の便利な書き方 (zip, enumerate)](#for-文の便利な書き方-zip-enumerate)
- [関数](#関数)
- [argparse（コマンドライン引数）](#argparseコマンドライン引数)
- [pickle（変数をファイルに保存する）](#pickle-を使って変数をファイルに保存する)
- [エラーメッセージ（Traceback）の読み方](#エラーメッセージtracebackの読み方)

## リスト

```python
L = []          # 空のリストを作る
L.append(1)     # 末尾に要素を追加する
L.append(2)
print(L)        # [1, 2]
print(len(L))   # 2（要素の数）
print(L[0])     # 1（0番目の要素。番号は 0 から始まる）
```

## リストのスライスと範囲

```python
l = ['私', 'は', '奈', '良', 'に', 'い', 'ま', 'す']

i = 2
l[i]        # '奈'
l[i:i+2]    # ['奈', '良']      （i番目から i+2番目の「手前」まで）
l[i:i+1]    # ['奈']
l[i-1:i]    # ['は']
l[i-2:i]    # ['私', 'は']
```

### 範囲外の参照に注意

```python
l = ['私', 'は', '学', '生']    # len(l) は 4。使える番号は 0〜3

l[4]     # IndexError（範囲外）
l[-1]    # '生' （エラーにならない！ 負の番号は「後ろから数えた位置」になる）
```

負の番号はエラーにならずに後ろの要素を返すので、**間違いに気づきにくい** です。`i - 1` や `i + 2` のような番号を使うときは、`if` で範囲を確認します。

```python
if i - 1 >= 0:
    # l[i - 1] を使う
if i + 2 < len(l):
    # l[i + 2] を使う
```

スライスでは、範囲外を指定してもエラーにならず、範囲内の部分だけ（または空のリスト）が返ります。

## 文字列

### 1文字ずつ見る

```python
s = "私は奈良女の学生です。"

for c in s:
    print(c)          # 私 → は → 奈 → ... と1文字ずつ表示される

for i in range(len(s)):
    print(i, s[i])    # 番号つきで1文字ずつ表示される
```

### 文字列をつなげる

```python
a = "奈" + "良"                     # "奈良"
s = ""
s += "奈"
s += "良"                           # s は "奈良"
"".join(['奈', '良', '女'])          # "奈良女"（リストの要素をつなげる）
" ".join(['L0:私', 'R0:は'])         # "L0:私 R0:は"（空白をはさんでつなげる）
```

### 空白で区切る

```python
"この パスタ マジ ヤバい".split()    # ['この', 'パスタ', 'マジ', 'ヤバい']
```

### 改行文字を取り除く

```python
line = "私は学生です\n"
line.rstrip("\n")                   # "私は学生です"（右端の改行文字を取り除く）
```

### 変数の値を埋め込んだ文字列（f文字列）

```python
i = 2
s = f"F{i}:奈良"
print(s)       # F2:奈良

acc = 0.4823
print(f"正解率: {100 * acc:.1f} %")   # 正解率: 48.2 %（小数点以下1桁）
```

## 辞書 (dict)

「キー」と「値」の組を保存するデータ型です。

```python
data = {"Sentence": "今日 は 楽しかっ た", "Writer_Sentiment": 2}

data["Sentence"]            # "今日 は 楽しかっ た"
data["Writer_Sentiment"]    # 2
"Sentence" in data          # True（キーがあるかどうか）
data["sentence"]            # KeyError（大文字・小文字は区別される）
```

第9回のデータは「辞書のリスト」を値に持つ辞書になっています。

```python
DATASET = {
    "train": [{"Sentence": "...", "Writer_Sentiment": 0}, {"Sentence": "...", "Writer_Sentiment": 2}, ...],
    "dev":   [...],
    "test":  [...],
}

for data in DATASET["train"]:      # 学習データの1件ずつについて
    print(data["Sentence"])
```

## JSON ファイルの読み込み

```python
import json

with open(filename, 'r', encoding='utf-8') as rh:
    DATASET = json.load(rh)    # ファイルの中身が辞書やリストとして読み込まれる
```

## テキストファイルの読み込み

1行ずつ読み込むときは、読み込んだ行の末尾に改行文字 (`\n`) がついているので、`rstrip` で取り除きます。

```python
with open(filename, 'r', encoding='utf-8') as rh:
    for line in rh:
        line = line.rstrip("\n")
        # line を使った処理
```

ファイルから読み込んだものは **文字列** です。数として使うときは `int()` で変換します。

```python
int("-1")     # -1（整数）
"-1" == -1    # False（文字列と整数は別物）
```

## for 文の便利な書き方 (zip, enumerate)

### zip：2つのリストから同時に1つずつ取り出す

```python
y_true = [1, 0, -1]
y_pred = [1, 1, -1]

for t, p in zip(y_true, y_pred):
    print(t, p)       # 1 1 → 0 1 → -1 -1
```

### enumerate：番号と要素を同時に取り出す

```python
for i, c in enumerate(['私', 'は', '学', '生']):
    print(i, c)       # 0 私 → 1 は → 2 学 → 3 生
```

## 関数

```python
def polarity3(score):
    if score > 0:
        return 1
    elif score < 0:
        return -1
    else:
        return 0

polarity3(2)    # 1
```

- `return` を書き忘れると、関数は `None` を返します。
- 複数の値を返すこともできます：`return X_str, y` → 呼び出し側で `X, y = extract_wrime2(...)`

## argparse（コマンドライン引数）

コマンドライン引数・オプションを処理するためのライブラリです。

```python
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument("-d", "--debug", action="store_true", help="debug mode")
parser.add_argument("-f", "--file", type=str, help="file")
parser.add_argument("-m", "--model", type=str, required=True, help="model file")
parser.add_argument("-s", "--split", type=str, default="dev", help="split")
parser.add_argument("input", type=str, help="input file")
args = parser.parse_args()
```

このように書くと、

- `args.debug` には、`-d` か `--debug` を指定したときは `True`、指定しないときは `False` が入る（`action="store_true"` の効果）
- `args.file` には、`-f name.txt` か `--file name.txt` を指定したときに `"name.txt"` が入る（指定しないときは `None`）
- `args.model` には、`-m name.model` か `--model name.model` で指定した値が入る。指定しないとエラーになる（`required=True` の効果）
- `args.split` には、指定しないときは `"dev"` が入る（`default="dev"` の効果）
- `args.input` には、オプション記号（`-` で始まるもの）がついていない引数が入る。指定しないとエラーになる

例えば

```
python3 foo.py -d -f file1 -m file2 file3
```

を実行すると

```python
args.debug == True
args.file  == "file1"
args.model == "file2"
args.split == "dev"
args.input == "file3"
```

となります。`python3 foo.py -h` で使い方の説明が表示されます。

## pickle を使って変数をファイルに保存する

学習したモデルのような Python の変数を、そのままファイルに保存・読み込みできます。

```python
import pickle

# 保存（'wb' = write binary）
with open("wrime2.model", 'wb') as wh:
    pickle.dump(model_pipeline, wh)

# 読み込み（'rb' = read binary）
with open("wrime2.model", 'rb') as rh:
    model_pipeline = pickle.load(rh)
```

## エラーメッセージ（Traceback）の読み方

```
Traceback (most recent call last):
  File "/home/.../lec09/wrime2-classify-train.py", line 47, in <module>
    X_train_str, y_train = extract_wrime2(DATASET, 'train')
  File "/home/.../lec09/mylib_wrime2.py", line 63, in extract_wrime2
    X_str.append(data["sentence"])
KeyError: 'sentence'
```

1. **一番下の行** に、何が起きたかが書いてある（この例では、辞書に `'sentence'` というキーがない）
2. その上に、どのファイルの何行目で起きたかが書いてある（この例では `mylib_wrime2.py` の 63行目）
3. さらに上は、その関数をどこから呼び出したかの記録

まず一番下の行と、自分が書いたファイルの行番号を確認しましょう。よくあるエラーは [FAQ.md](FAQ.md) にまとめています。
