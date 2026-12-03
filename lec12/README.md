# 第12回 2027-01-06（水）単語分割（応用）：特徴量の工夫と評価

## この回で身につけること

- **組み合わせ特徴量** と **辞書（外部知識）に基づく特徴量** の考え方
- 特徴量を追加するごとに評価値がどう変わるかを、表にまとめて比べること
- 学習データの量と性能の関係

> [!IMPORTANT]
> **最低限ここまで（必修）**
> 1. `mylib_wordseg2.py` に組み合わせ特徴量と辞書特徴量を追加し、`check_wordseg.py -l mylib_wordseg2` がすべて OK になる
> 2. 第11回のモデルと、特徴量を追加したモデルを評価して比べる
> 3. `mylib_wordseg2.py` と `report.txt` を LMS に提出する

## 当日の流れ

### 1コマ目
1. [実験の目的と内容](#1-実験の目的と内容)
2. [環境の呼び出しと作業用ディレクトリの準備](#2-環境の呼び出しと作業用ディレクトリの準備)
3. [組み合わせ特徴量](#3-組み合わせ特徴量)
4. [辞書情報に基づく特徴量](#4-辞書情報に基づく特徴量)

### 2コマ目
5. [学習・分かち書き・評価と比較](#5-学習分かち書き評価と比較)
6. [課題提出](#6-課題提出)
7. [発展A：単語分割と文書分類をつなぐ](#7-発展a単語分割と文書分類をつなぐ)
8. [発展B：直前の予測結果を使う（系列ラベリングへ）](#8-発展b直前の予測結果を使う系列ラベリングへ)

---

## 1. 実験の目的と内容

スライドを使って説明します。スライドは LMS で共有します。

## 2. 環境の呼び出しと作業用ディレクトリの準備

第11回で作ったプログラムを `lec12` にコピーし、`mylib_wordseg.py` をさらに `mylib_wordseg2.py` という名前でコピーします。この回は `mylib_wordseg2.py` を編集します。

```
source ~/exp2_2026_nlp/env.sh
git -C ${EXPDIR}/lics-exp2-2026-sudoh pull
mkdir -p ${EXPDIR}/lec12
cp --update=none ${EXPDIR}/lec11/*.py ${EXPDIR}/lec12/
cp --update=none ${EXPDIR}/lics-exp2-2026-sudoh/lec12/scripts/*.py ${EXPDIR}/lec12/
cd ${EXPDIR}/lec12
cp --update=none mylib_wordseg.py mylib_wordseg2.py
```

学習・分かち書き・評価のプログラムは第11回と同じものを使います。`-l mylib_wordseg2` で、どのライブラリの特徴量を使うかを指定します。

| ファイル | 内容 | 編集 |
| --- | --- | --- |
| `mylib_wordseg2.py` | 第11回の `mylib_wordseg.py` のコピー | **課題** |
| `mylib_wordseg.py` | 第11回で作ったもの（比較用） | しない |
| `wordseg-train.py` など | 第11回と同じ | 不要 |
| `segment_wrime.py` | 発展A用 | 不要 |
| `mylib_wordseg_seq.py` | 発展B用 | 発展B |

## 3. 組み合わせ特徴量

第11回では、「左の文字が『私』」「右の文字が『は』」をそれぞれ別の特徴量にしていました。

```
L0:私  R0:は
```

線形分類器は特徴量ごとの重みを足し算するだけなので、この2つが **同時に** 起きていることをうまく使えません。「『私』と『は』の間は切れやすい」という知識を学習させるには、2つを組み合わせた特徴量を作ります。

```
L0:私  R0:は  L0R0:私は
```

- 文字の組み合わせ：左右の文字の2文字・3文字の並び（文字 n-gram）
- 文字種の組み合わせ：例えば `TL0TR0:漢字ひらがな`
- 文字と文字種の組み合わせ

などが考えられます。`mylib_wordseg2.py` の `extract_features` に追加してください。

> [!TIP]
> 文字のリストの一部を文字列にするにはスライスと `"".join()` を使います。
> ```python
> "".join(char_list[i - 1:i + 1])   # 分割候補点の左の2文字
> ```
> スライスでも範囲外に注意してください（`i - 1 >= 0` を確認する）。詳しくは [README_python.md](../README_python.md) を参照。

## 4. 辞書情報に基づく特徴量

「奈良」は1つの単語なので、その両端は切れやすく、内部は切れにくいはずです。この直観を特徴量にするには、どんな単語があるかという **辞書** の情報が必要です。

### 辞書の読み込み

`mylib_wordseg2.py` の冒頭が次のようになるように、`import pickle` と辞書を読み込む3行を書き足してください。

```python
import regex as re

import os
import pickle

with open(os.environ.get("WORDSEG_DICT", "/export/unix-files/sudoh/Project/Exp2/2026/data/unidic.pkl"), 'rb') as rh:
    DICT = pickle.load(rh)
```

辞書に単語が含まれているかは次のように確認できます。

```python
if "奈良" in DICT:
    （"奈良" が辞書に含まれているときの処理）
```

### どのような特徴量にするか

分割候補点 `i` について、例えば次のような特徴量が考えられます（詳しくは末尾の参考論文の4.1節）。

| 特徴量の例 | 意味 |
| --- | --- |
| `DL:2` | 分割候補点の **左側で終わる** 長さ2の単語が辞書にある（例：「奈良\|女」の「奈良」） |
| `DR:2` | 分割候補点の **右側から始まる** 長さ2の単語が辞書にある |
| `DI:3` | 分割候補点を **またぐ** 長さ3の単語が辞書にある |

```
char_list = ['私','は','奈','良','女','の','学','生']、i = 3（「良」と「女」の間）

左側で終わる長さ2の候補: "".join(char_list[2:4]) → "奈良"
右側から始まる長さ2の候補: "".join(char_list[4:6]) → "女の"
```

長い単語ほど数が少ないので、「4文字以上」はまとめて1つの特徴量にするとよいでしょう。

> [!WARNING]
> 長い単語まで辞書を引くと、特徴量の抽出に時間がかかるようになります。まずは長さ4程度までにしておきましょう。

書けたら自己チェックをします。

```
python3 check_wordseg.py -l mylib_wordseg2
python3 show_features.py -l mylib_wordseg2 "私は奈良女の学生です"
```

## 5. 学習・分かち書き・評価と比較

```
python3 wordseg-train.py -l mylib_wordseg2 -m wordseg2.model ${DATADIR}/jawiki-20241201-pages-train-tiny.ja.tok.label
head -n 2000 ${DATADIR}/jawiki-20241201-pages-test.ja | python3 wordseg-predict.py -m wordseg2.model > test2.seg
python3 wordseg-evaluate.py -r ${DATADIR}/jawiki-20241201-pages-test.ja.tok.label -n 2000 test2.seg
```

> [!NOTE]
> 予測時のライブラリは、モデルに記録されたもの（この場合 `mylib_wordseg2`）が自動的に使われます。

第11回のモデルも同じように評価し、結果を表にまとめましょう（`report.txt` に書きます）。特徴量を1種類追加するごとに評価すると、どの特徴量が効いているかが分かります。

| モデル | 特徴量 | 境界F値 | 単語F値 |
| --- | --- | --- | --- |
| wordseg.model | 第11回のもの | | |
| wordseg2a.model | ＋組み合わせ特徴量 | | |
| wordseg2.model | ＋辞書特徴量 | | |

境界F値・単語F値は、評価プログラムの出力の「(2) 境界の適合率/再現率/F値」「(3) 単語の適合率/再現率/F値」の3つ目の値です。`report.txt` には、第9回と同じように1行に1つのモデルを書き、項目の間を空白で区切ってください（[第9回の「report.txt への表の書き方」](../lec09/README.md#10-c-を変えて比べる過学習)を参照）。

> [!TIP]
> 時間があれば、学習データを `jawiki-20241201-pages-train-small` に変えて学習してみましょう。学習データの量で性能はどう変わるでしょうか（学習には時間とメモリが必要です）。

## 6. 課題提出

LMS の「課題（第12回、自然言語処理3）」に、次のファイルを提出してください。

- `mylib_wordseg2.py`
- `report.txt`（次の内容をテキストで書く）
  1. 追加した特徴量の説明
  2. 5 の表（特徴量を追加するごとの評価値）
  3. 結果から気づいたこと
  4. （取り組んだ人のみ）発展課題の内容と結果

> [!IMPORTANT]
> 提出期限は **2027-01-15 (金) 23:59 (日本標準時)** です。
>
> 提出期限後の提出も受け付けますが、減点対象です。

---

## 7. 発展A：単語分割と文書分類をつなぐ

第9回の文書分類では、MeCab で分かち書きしたデータを使いました。これを **自分で作った単語分割器** に置き換えると、文書分類の正解率はどうなるでしょうか。

1. `segment_wrime.py` で、第9回の「分かち書きしていない」データを自分のモデルで分かち書きし直します（数分かかります）。

    ```
    python3 segment_wrime.py -m wordseg2.model ${EXPDIR}/data/wrime_v2_sentiment.json ${EXPDIR}/data/wrime_v2_sentiment.myseg.json
    ```

2. 第9回のプログラムで、学習・推論・評価します。

    ```
    python3 ../lec09/wrime2-classify-train.py -C 0.01 -m wrime2_myseg.model ${EXPDIR}/data/wrime_v2_sentiment.myseg.json
    python3 ../lec09/wrime2-classify-predict.py -m wrime2_myseg.model -s dev ${EXPDIR}/data/wrime_v2_sentiment.myseg.json > dev_myseg.pred
    python3 ../lec09/wrime2-classify-evaluate.py -s dev ${EXPDIR}/data/wrime_v2_sentiment.myseg.json dev_myseg.pred
    ```

3. MeCab で分かち書きした場合、第11回のモデルで分かち書きした場合、1文字ずつ区切った場合（`segment_wrime.py --char`）と比べてみましょう。

考えてみること：

- 単語分割の精度と、文書分類の正解率には関係があるでしょうか。
- 単語分割器は Wikipedia の文で学習しましたが、WRIME は SNS の投稿文です。文の種類（分野）が違うことはどう影響しているでしょうか。`head` で分かち書きの結果を見比べてみましょう。

## 8. 発展B：直前の予測結果を使う（系列ラベリングへ）

これまでの方法では、それぞれの分割候補点を **独立に** 分類していました（点予測）。しかし、「直前で分割したかどうか」も次の判断の手がかりになりそうです（例：直前で分割したばかりなら、1文字の単語は少ないので次は分割しにくい）。

`mylib_wordseg_seq.py` では、`extract_features` に **それまでの分割候補点のラベルの列** `history` が渡されます。

```
char_list = ['私','は','奈','良','女'], i = 3（「良」と「女」の間）
history   = ['|', '|', '-']   （私|は|奈-良 まで決まっている）
```

`TODO` の部分に `history` を使った特徴量を追加し、学習・評価してみましょう。

```
python3 check_wordseg.py -l mylib_wordseg_seq
python3 wordseg-train.py -l mylib_wordseg_seq -m wordseg_seq.model ${DATADIR}/jawiki-20241201-pages-train-tiny.ja.tok.label
head -n 2000 ${DATADIR}/jawiki-20241201-pages-test.ja | python3 wordseg-predict.py -m wordseg_seq.model > test_seq.seg
python3 wordseg-evaluate.py -r ${DATADIR}/jawiki-20241201-pages-test.ja.tok.label -n 2000 test_seq.seg
```

> [!NOTE]
> 予測時には、左から順に1つずつ予測し、予測したラベルを `history` に加えていきます。`wordseg-predict.py` の `predict_greedy` という関数では、scikit-learn の `predict` を使わずに「特徴量の重みの和 + バイアス」を直接計算しています。線形分類器が何を計算しているのかが分かるので、読んでみてください。

考えてみること：

- 学習時の `history` は **正解** のラベルですが、予測時の `history` は **自分が予測した** ラベルです。この違いはどんな問題を起こしうるでしょうか。
- どうすればその問題を小さくできるでしょうか。

---

## 参考論文

Graham Neubig, 中田 陽介, 森 信介,
[点推定と能動学習を用いた自動単語分割器の分野適応（PDF）](https://www.anlp.jp/proceedings/annual_meeting/2010/pdf_dir/C4-3.pdf)
言語処理学会第16回年次大会発表論文集 pp.912-915 (2010)

（4.1節に特徴量の説明があります）
