# 第9回 2026-12-09（水）文書分類：機械学習の基本の流れ

## この回で身につけること

- 文（テキスト）を **特徴量ベクトル**（Bag-of-Words）に変換して、分類器で分類する流れ
- **学習データ (train)・開発データ (dev)・評価データ (test)** の役割の違い
- 正解率を **多数派ベースライン** と比べて、その数字が良いのか悪いのかを判断すること
- **過学習** とは何か、正則化パラメータ `C` を変えて開発データで設定を選ぶ方法

> [!IMPORTANT]
> **最低限ここまで（必修）**
> 1. `mylib_wrime2.py` の3つの関数を完成させ、`check_lec09.py` がすべて OK になる
> 2. 推論用・評価用のプログラムを完成させ、開発データ (dev) で評価できる
> 3. `C` を3通りに変えて開発データで比較し、一番良い設定で評価データ (test) を評価する
> 4. プログラムと `report.txt` を LMS に提出する

## 当日の流れ

自分で分かる人はどんどん先に進めてかまいません。

### 1コマ目
1. [実験の目的と内容](#1-実験の目的と内容)
2. [環境構築](#2-環境構築)
3. [作業用ディレクトリの準備](#3-作業用ディレクトリの準備)
4. [データの前処理](#4-データの前処理)
5. [Bag-of-Words を見てみる](#5-bag-of-words-を見てみる)
6. [mylib_wrime2.py の作成](#6-mylib_wrime2py-の作成)

### 2コマ目
7. [学習（お手本のプログラム）](#7-学習お手本のプログラム)
8. [推論用プログラムの作成](#8-推論用プログラムの作成)
9. [評価用プログラムの作成](#9-評価用プログラムの作成)
10. [C を変えて比べる（過学習）](#10-c-を変えて比べる過学習)
11. [モデルの中身を見る](#11-モデルの中身を見る)
12. [課題提出](#12-課題提出)
13. [発展](#13-発展余力のある人向け)

---

## 1. 実験の目的と内容

スライドを使って説明します。スライドは LMS で共有します。

### 考え方のまとめ（予習・復習用）

| 用語 | この実験では | 例 |
| --- | --- | --- |
| 入力 x | 文 | 「この パスタ マジ ヤバい」 |
| 特徴量 | 文を数値のベクトルにしたもの | 各単語が文に含まれるか (1) 含まれないか (0) |
| ラベル y | 正解のカテゴリ | 1（ポジティブ）, 0（ニュートラル）, -1（ネガティブ） |
| 学習 | 特徴量とラベルの組をたくさん見て、分類のルール（重み）を決める | `model.fit(X, y)` |
| 推論（予測） | 新しい文のラベルを、学習したルールで当てる | `model.predict(X)` |

データは3つに分かれています。

| 名前 | 文の数 | 使い方 |
| --- | --- | --- |
| 学習データ (train) | 30,000 | モデルの学習に使う |
| 開発データ (dev) | 2,500 | 設定（特徴量や `C`）を比べて選ぶのに使う |
| 評価データ (test) | 2,500 | 最後に1回だけ使い、最終的な性能を報告する |

> [!TIP]
> テストデータの結果を見ながら設定を選ぶと、「テストデータに合わせた」設定になってしまい、本当の性能より良い数字が出てしまいます。設定選びには開発データを使います。

## 2. 環境構築

[SETUP.md](../SETUP.md) の「1. 最初の1回だけ行うこと」を行ってください。

終わったら、仮想環境が有効になっていること（プロンプトの先頭に `(.venv)` がついていること）を確認します。

## 3. 作業用ディレクトリの準備

教材からプログラムをコピーして、作業用ディレクトリ `lec09` を作ります。

```
source ~/exp2_2026_nlp/env.sh
mkdir -p ${EXPDIR}/lec09 ${EXPDIR}/data
cp --update=none ${EXPDIR}/lics-exp2-2026-sudoh/lec09/scripts/*.py ${EXPDIR}/lec09/
cd ${EXPDIR}/lec09
ls
```

`--update=none` は「同じ名前のファイルがすでにあれば上書きしない」という指定です（自分で編集したファイルを消さないため）。

以下のファイルが存在するはずです。

| ファイル | 内容 | 編集 |
| --- | --- | --- |
| `extract_wrime_v2_data.py` | データの前処理 | 不要 |
| `show_bow.py` | Bag-of-Words の確認用 | 不要 |
| `mylib_wrime2.py` | 3つのプログラムで共通して使う関数 | **課題** |
| `check_lec09.py` | `mylib_wrime2.py` の自己チェック | 不要 |
| `wrime2-classify-train.py` | 学習（お手本） | 不要 |
| `wrime2-classify-predict.py` | 推論 | **課題** |
| `wrime2-classify-evaluate.py` | 評価 | **課題** |
| `show_weights.py` | 学習したモデルの重みの表示 | 不要 |
| `wrime2-classify-sentence.py` | 自分で入力した文の判定 | 不要 |

> [!NOTE]
> 以下の説明は、すべて `${EXPDIR}/lec09` にいる状態でコマンドを実行することを前提にしています。

## 4. データの前処理

この回では [WRIME: 主観と客観の感情分析データセット](https://github.com/ids-cv/wrime)（ver.2）を使います。SNS への投稿文と、その文を書いた人自身が付けた感情の強さが記録されたデータです。

> [!WARNING]
> WRIME は [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)（表示・非営利・改変禁止）で公開されています。前処理したデータや学習したモデルを他の人に配布することはできないので、各自の環境で前処理を行います。

次のコマンドで、文と「書き手の感情極性 (Writer_Sentiment)」だけを取り出し、MeCab で分かち書きした JSON 形式のファイルを作ります。

```
python3 extract_wrime_v2_data.py -t ${EXPDIR}/data/wrime_v2_sentiment.tok.json
```

次のように表示されれば成功です。

```
INFO: train: 30000 文
INFO: dev: 2500 文
INFO: test: 2500 文
Success! /home/.../exp2_2026_nlp/data/wrime_v2_sentiment.tok.json に保存しました。
```

ファイルの先頭を見てみます。

```
head -c 300 ${EXPDIR}/data/wrime_v2_sentiment.tok.json
```

実行結果は以下のようになるはずです。

```
{"train": [{"Sentence": "ぼけっと し て たら こんな 時間 。 チャリ ある から 食べ に で たい の に …", "Writer_Sentiment": 0}, ...
```

`Writer_Sentiment` は 2（とてもポジティブ）〜 -2（とてもネガティブ）の5段階です。この実験では、これを 1 / 0 / -1 の3段階にして分類します。

発展課題で使うので、分かち書きしないファイルも作っておきます。

```
python3 extract_wrime_v2_data.py ${EXPDIR}/data/wrime_v2_sentiment.json
```

## 5. Bag-of-Words を見てみる

文がどのようなベクトルになるのかを確認します。

```
python3 show_bow.py
```

実行結果は以下のようになるはずです。

```
語彙（10語、この順番でベクトルの次元に対応する）:
   0次元目: おいしく
   1次元目: この
   ...
各文のBoWベクトル（各次元の数字 = その単語が文中に何回出てきたか）:
  [0 1 0 0 0 0 1 1 1 0]  ← 「この パスタ マジ ヤバい」
  [1 0 1 0 1 1 1 0 0 0]  ← 「その パスタ は おいしく ない」
  [0 0 0 1 0 0 0 1 0 2]  ← 「マジ で 眠い 眠い」
```

自分で文を与えることもできます（空白で単語を区切ってください）。

```
python3 show_bow.py "今日 は 楽しかっ た" "今日 は 疲れ た"
```

> [!NOTE]
> 今回の学習プログラムでは、単語の出現回数ではなく「出現したか (1) / しなかったか (0)」を使います（`binary=True`）。

## 6. mylib_wrime2.py の作成

学習・推論・評価の3つのプログラムで共通して使う関数を、`mylib_wrime2.py` に作ります。エディタで開いて、`TODO` と書かれた3つの関数を完成させてください。

| 関数 | すること |
| --- | --- |
| `polarity3(score)` | 5段階の感情極性を3段階 (1, 0, -1) に変換する |
| `extract_wrime2(dataset, key)` | JSONのデータから「文のリスト」と「ラベルのリスト」を取り出す |
| `compute_accuracy(y_true, y_pred)` | 正解率を計算する |

それぞれの関数の説明（`"""` で囲まれた部分）に、入力と出力の例が書いてあります。

書けたら、自己チェックを実行します。

```
python3 check_lec09.py
```

すべて完成していれば、次のように表示されます。

```
=== TODO 1: polarity3 ===
OK: polarity3(2) => 1
...
すべてのチェックに合格しました (10/10)。学習プログラムに進みましょう。
```

`NG` と表示された場合は、表示される「期待される結果」「実際の結果」「ヒント」を手がかりに直してください。

> [!TIP]
> 辞書 (dict) やリストの使い方は [README_python.md](../README_python.md) にまとめています。

## 7. 学習（お手本のプログラム）

`wrime2-classify-train.py` は完成済みのお手本です。中身を読んで、何をしているかを確認してから実行してください。

```
python3 wrime2-classify-train.py -m wrime2.model ${EXPDIR}/data/wrime_v2_sentiment.tok.json
```
実行結果は以下のようになるはずです。

```
INFO: 学習データ 30000 文を読み込みました
INFO: 1文目: ぼけっと し て たら こんな 時間 。 チャリ ある から 食べ に で たい の に … => ラベル 0
INFO: 学習データでの正解率: 94.8 %
Success! 学習したモデルを wrime2.model に保存しました。
```

> [!TIP]
> プログラムの中の `(1)` 〜 `(6)` のコメントの順に、「引数の設定 → データの読み込み → 特徴量とラベルの取り出し → モデルの定義 → 学習 → 保存」が行われています。推論用・評価用のプログラムも同じ流れで作ります。

## 8. 推論用プログラムの作成

`wrime2-classify-predict.py` の `TODO` を完成させてください。学習用プログラムの書き方が参考になります。

完成したら、開発データ (dev) の予測結果をファイルに保存します。`>` はプログラムの出力をファイルに書き込む記号です（リダイレクト）。

```
python3 wrime2-classify-predict.py -m wrime2.model -s dev ${EXPDIR}/data/wrime_v2_sentiment.tok.json > dev.pred
head -n 3 dev.pred
```

実行結果は以下のようになるはずです。

```
-1
0
-1
```

`wc -l dev.pred` で 2500 行あることも確認しましょう。

## 9. 評価用プログラムの作成

`wrime2-classify-evaluate.py` の `TODO` を完成させてください。完成したら実行します。

```
python3 wrime2-classify-evaluate.py -s dev ${EXPDIR}/data/wrime_v2_sentiment.tok.json dev.pred
```

実行結果は以下のようになるはずです。

```
=== dev の評価結果 (2500 文) ===
正解率 (自作の compute_accuracy) : 48.2 %
正解率 (scikit-learn)            : 48.2 %
参考: 多数派ベースライン (学習データで最も多いラベル 1 を常に答えた場合) : 45.1 %

=== 混同行列（行: 正解ラベル、列: 予測ラベル）===
                        ポジティブ(1)       ニュートラル(0)       ネガティブ(-1)
        ポジティブ(1)             597             323             208
       ニュートラル(0)             175             259             213
       ネガティブ(-1)             111             264             350
...
```

自作の `compute_accuracy` と scikit-learn の値が一致していることを確認してください。

### 評価結果の読み方

- **多数派ベースライン**：どんな文にも「ポジティブ」と答え続けるだけで 45.1% 当たります。分類器の正解率は、まずこれと比べます。
- **混同行列**：行が正解、列が予測です。対角線上（左上から右下）が正しく分類できた数で、それ以外は「何を何と間違えたか」を表します。
- **適合率 (precision)**：そのラベルと予測したもののうち、本当にそのラベルだった割合
- **再現率 (recall)**：本当にそのラベルだったもののうち、正しく予測できた割合
- **F値 (f1-score)**：適合率と再現率の調和平均

## 10. C を変えて比べる（過学習）

7 の学習では、学習データでの正解率が 94.8% なのに、開発データでは 48.2% しかありませんでした。学習データに合わせすぎて、新しいデータに対応できていない状態を **過学習** といいます。

`LinearSVC` の **正則化パラメータ `C`** を小さくすると、学習データに合わせすぎないように学習します。学習プログラムの `-C` オプションで値を変えられるので、`C` = 1.0, 0.1, 0.01 の3通りで比べてみましょう。

```
python3 wrime2-classify-train.py -m wrime2_C0.1.model -C 0.1 ${EXPDIR}/data/wrime_v2_sentiment.tok.json
python3 wrime2-classify-predict.py -m wrime2_C0.1.model -s dev ${EXPDIR}/data/wrime_v2_sentiment.tok.json > dev_C0.1.pred
python3 wrime2-classify-evaluate.py -s dev ${EXPDIR}/data/wrime_v2_sentiment.tok.json dev_C0.1.pred
```

（`C` = 0.01 も同じように、ファイル名を変えて行います）

結果を次のような表にまとめてください（`report.txt` に書きます）。

| C | 学習データでの正解率 | 開発データでの正解率 |
| --- | --- | --- |
| 1.0 | 94.8 % | 48.2 % |
| 0.1 | | |
| 0.01 | | |

開発データでの正解率が一番高かった `C` のモデルで、**最後に1回だけ** 評価データ (test) を評価します。

```
python3 wrime2-classify-predict.py -m （一番良かったモデル） -s test ${EXPDIR}/data/wrime_v2_sentiment.tok.json > test.pred
python3 wrime2-classify-evaluate.py -s test ${EXPDIR}/data/wrime_v2_sentiment.tok.json test.pred
```

## 11. モデルの中身を見る

線形分類器は「特徴量（単語）ごとの重み」を足し合わせてスコアを計算し、スコアが最も大きいラベルを選びます。どの単語に大きな重みがついているかを見てみましょう。

```
python3 show_weights.py -m wrime2_C0.01.model -n 12
```

```
=== ラベル -1 の重みが大きい特徴量 上位12個 ===
  つらい(+0.58)  悲しい(+0.43)  怖い(+0.36)  くそ(+0.36)  ...
=== ラベル 1 の重みが大きい特徴量 上位12個 ===
  ♪(+0.53)  かわいい(+0.49)  楽しみ(+0.48)  最高(+0.47)  ...
```

`C` = 1.0 のモデル (`wrime2.model`) でも同じことをして、比べてみてください。どんな単語が上位に来ているでしょうか。過学習との関係を考えてみましょう。

自分で入力した文を判定することもできます（終わるときは Ctrl-D）。

```
python3 wrime2-classify-sentence.py -m wrime2_C0.01.model
```

## 12. 課題提出

LMS の「課題（第9回、自然言語処理1）」に、次のファイルを提出してください。

- `mylib_wrime2.py`
- `wrime2-classify-predict.py`
- `wrime2-classify-evaluate.py`
- `report.txt`（次の内容をテキストで書く）
  1. 各プログラムの使い方（どのプログラムにどの引数・オプションを与えて実行するか）
  2. 10 の表（`C` ごとの学習データ・開発データでの正解率）
  3. 評価データ (test) での正解率と、多数派ベースラインの正解率
  4. 混同行列や重みを見て気づいたことを1つ以上
  5. （取り組んだ人のみ）発展課題の内容と結果

> [!IMPORTANT]
> 提出期限は **2026-12-16 (水) 23:59 (日本標準時)** です。
>
> 提出期限後の提出も受け付けますが、減点対象です。

## 13. 発展（余力のある人向け）

> [!NOTE]
> 発展課題は任意です。取り組んだ場合は、`report.txt` に「何を変えて、開発データでの結果がどうなったか」を書いてください。評価データ (test) は、最も良かった設定で最後に1回だけ評価すること。

### 13.1 特徴量の設定を変える

`wrime2-classify-train.py` をコピーして別名で保存し、`model_pipeline` の部分を変えてみましょう。

```
cp wrime2-classify-train.py my-train.py
```

- `CountVectorizer` のオプション（[ドキュメント](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html)）
  - `ngram_range=(1, 2)`：連続する2単語の組も特徴量にする
  - `binary=False`：出現回数を使う
  - `min_df=2`：学習データに2回以上出てきた単語だけを使う
- `TfidfVectorizer`：単語の重要度で重みづけした特徴量（`CountVectorizer` と同じように使える）

### 13.2 分類器を変える

- `LinearSVC` の `class_weight="balanced"`：ラベルごとのデータ数の偏りを補正する（[ドキュメント](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)）
- `LogisticRegression`：別の線形分類器（[ドキュメント](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)）

### 13.3 単語ではなく文字で分類する

分かち書きしないデータ (`wrime_v2_sentiment.json`) を使い、`CountVectorizer(analyzer="char", ngram_range=(1, 3))` とすると、1〜3文字の並びが特徴量になります。分かち書きした場合と比べて、結果はどうなるでしょうか。

> [!TIP]
> この結果は、第11回・第12回の「単語分割」で考える「そもそも単語に分割する必要はあるのか？」という問いにつながります。

### 13.4 分かち書きの結果を見る

`wrime2-classify-sentence.py` で「このパスタマジヤバい」と入力してみてください。分かち書きの結果はどうなっているでしょうか。これも第11回への伏線です。
