# よくあるエラーと対処法

エラーが出たら、まず **一番下の行** を読んでください。Python のエラーメッセージ（Traceback）は、一番下に「何が起きたか」、その少し上に「どのファイルの何行目で起きたか」が書いてあります。読み方は [README_python.md](README_python.md#エラーメッセージtracebackの読み方) を参照してください。

## 環境に関するもの

### `ModuleNotFoundError: No module named 'sklearn'`（`MeCab`、`regex` なども同じ）

仮想環境が有効になっていません。プロンプトの先頭に `(.venv)` がついているか確認し、ついていなければ次を実行してください。

```
source ~/exp2_2026_nlp/env.sh
```

それでも出る場合は、ライブラリがインストールされていません。[SETUP.md](SETUP.md) の 1.5 を行ってください。

### `ModuleNotFoundError: No module named 'mylib_wrime2'`（`mylib_wordseg` なども同じ）

自作ライブラリのファイルが、実行しているプログラムと同じディレクトリにありません。`ls` でファイルがあるか、`pwd` で今いるディレクトリが正しいか（例：`~/exp2_2026_nlp/lec09`）を確認してください。

### `error: externally-managed-environment`

仮想環境が有効になっていない状態で `pip install` を実行しています。`source ~/exp2_2026_nlp/env.sh` を実行してから、もう一度 `pip install` してください。

### `python3 -m venv .venv` で `ensurepip is not available` と表示される

演習室の環境の問題の可能性があります。教員・TA に知らせてください。

### 日本語が文字化けする

ターミナルの文字コードが UTF-8 になっているか確認してください。また、`source ~/exp2_2026_nlp/env.sh` を実行すると、Python が UTF-8 を使う設定 (`PYTHONUTF8=1`) になります。

## プログラムの実行に関するもの

### `ERROR: wrime2.model は既に存在します。`

同じ名前のモデルファイルがすでにあります。別の名前にするか、上書きしてよければ `-f` をつけて実行してください。

### `the following arguments are required: ...`

必要な引数やオプションが足りません。`python3 プログラム名 -h` で使い方を確認できます。

### `IndentationError` / `SyntaxError`

字下げ（インデント）がずれているか、かっこ・引用符の閉じ忘れがあります。エラーメッセージに表示された行と、その **1つ上の行** を確認してください。

### `IndexError: list index out of range`

リストの範囲外を参照しています。単語分割の `extract_features` で `char_list[i + 2]` などを使っている場合は、`if i + 2 < len(char_list):` のように範囲を確認してから使ってください（[第11回の予習](lec11/README.md#リストの範囲に注意)）。

### `KeyError: 'sentence'`

辞書のキーの名前が違います。大文字・小文字も区別されます（正しくは `'Sentence'`）。

### 自己チェック（`check_lec09.py`、`check_wordseg.py`）で結果が `None` になる

関数の最後に `return` がないか、`pass` だけが残っています。

### 評価プログラムで「正解と予測の数が違います」と表示される

推論のときの `-s`（dev / test）と、評価のときの `-s` が一致しているか確認してください。また、予測結果のファイルが空でないか `wc -l` で確認してください。

### `wordseg-evaluate.py` で「文字が正解データと一致しません」と表示される

`apply_wordseg` で文字が抜けたり重複したりしている可能性があります。`check_wordseg.py` で確認してください。評価データの行数（`head -n 2000`）と `-n 2000` が揃っているかも確認してください。
