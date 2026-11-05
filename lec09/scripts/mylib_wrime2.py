###
### mylib_wrime2.py
### 第9回の課題で使う関数をまとめたファイル
###
### 【課題】このファイルの TODO と書かれた3つの関数の中身を完成させてください。
###   学習・推論・評価の3つのプログラムはどれもこのファイルの関数を呼び出して使います。
###   （同じ処理を3つのファイルにコピーしなくて済むように、1か所にまとめています）
###
### 完成したかどうかは、次のコマンドで確認できます。
###   python3 check_lec09.py
###


##### TODO 1
def polarity3(score):
    """ 5段階の感情極性 (2, 1, 0, -1, -2) を 3段階 (1, 0, -1) に変換する

        入力例と出力例:
        polarity3(2)  => 1     （ポジティブ）
        polarity3(1)  => 1     （ポジティブ）
        polarity3(0)  => 0     （ニュートラル）
        polarity3(-1) => -1    （ネガティブ）
        polarity3(-2) => -1    （ネガティブ）

        ヒント: if / elif / else を使って、score が 0 より大きいか・小さいか・それ以外か で場合分けする
    """
    ##### ここから書く（次の行の pass は消すこと）
    pass


##### TODO 2
def extract_wrime2(dataset, key='train'):
    """ JSON形式に変換された WRIME ver.2 のデータから文とラベルのリストを抽出する

        dataset['train'] には 学習データ
        dataset['dev']   には 開発データ（検証データ）
        dataset['test']  には 評価データ（テストデータ）
        がそれぞれ格納されていて、その中身は辞書 (dict) のリストになっている。

        リストに格納された各要素 (data とする) は
        data["Sentence"]         には 文（文字列）
        data["Writer_Sentiment"] には 書き手の感情極性を表す数値 (2, 1, 0, -1, -2)
        が入っている辞書である。

        これらを取り出して、
        ・文を X_str というリストに、
        ・感情極性を polarity3() で 3段階 (1, 0, -1) にしたものを y というリストに
        それぞれ順番に追加し、最後に2つを返すこと。

        出力例:
        X_str = ["文1", "文2", ...]
        y     = [1, -1, ...]
    """
    X_str = []
    y = []

    if key not in dataset:
        raise RuntimeError(f"ERROR: {key} is not found in the dataset.")

    for data in dataset[key]:
        ##### ここから書く（次の行の pass は消すこと）
        ##### ヒント: リストに要素を追加するには X_str.append(...) のようにする
        pass

    return X_str, y


##### TODO 3
def compute_accuracy(y_true, y_pred):
    """ 正解ラベルのリスト y_true と 予測ラベルのリスト y_pred から 正解率 (0.0〜1.0) を計算する

        入力例:
        y_true = [1, 0, -1, 1]
        y_pred = [1, 1, -1, 1]
        出力例:
        0.75    （4個中3個が一致）

        ヒント: zip() を使うと2つのリストから要素を1つずつ同時に取り出せる
            for t, p in zip(y_true, y_pred):
                ...
    """
    if len(y_true) != len(y_pred):
        raise RuntimeError(f"ERROR: 正解 ({len(y_true)}個) と予測 ({len(y_pred)}個) の数が違います")

    n_correct = 0   ### 一致した個数を数えるための変数

    ##### ここから書く

    return n_correct / len(y_true)
