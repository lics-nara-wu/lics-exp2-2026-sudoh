###
### mylib_wordseg_seq.py
### 【発展課題B】直前の分割候補点のラベル（分割した/しなかった）も特徴量に使う単語分割
###
### 使い方:
###   python3 check_wordseg.py -l mylib_wordseg_seq
###   python3 wordseg-train.py -l mylib_wordseg_seq -m wordseg_seq.model ${DATADIR}/jawiki-20241201-pages-train-tiny.ja.tok.label
###   head -n 2000 ${DATADIR}/jawiki-20241201-pages-test.ja | python3 wordseg-predict.py -m wordseg_seq.model > test_seq.seg
###
### これまでの方法（点予測）では、各分割候補点を「独立に」分類していた。
### ここでは、左から順に予測していき、すでに予測したラベルを次の予測の特徴量に使う。
###
###   学習時: history には「正解」のラベルが入る
###   予測時: history には「自分が予測した」ラベルが入る（間違っているかもしれない）
###
### この違いがどんな影響を与えるか、考えながら実験してみてください。
###

### 第12回で作った特徴量抽出・分かち書きの関数を読み込んで使う
from mylib_wordseg2 import extract_features as extract_features_base
from mylib_wordseg2 import apply_wordseg, chartype

### この変数が True のライブラリは、extract_features に history が渡される
USE_HISTORY = True


def extract_features(char_list, i, history):
    """ 分割候補点 i の特徴量を抽出する

        history[k] は分割候補点 k (< i) のラベル（"|" か "-"）
        history の長さは i（分割候補点 0 〜 i-1 のラベルが入っている）

        例: char_list = ['私','は','奈','良','女'], i = 3（「良」と「女」の間）
            history   = ['|', '|', '-']  （私|は|奈-良 まで決まっている）
    """
    X_list = extract_features_base(char_list, i)

    ##### TODO: history を使った特徴量を追加する
    ##### 例1: 直前の分割候補点のラベル            "H1:" + history[i - 1]   （i >= 1 のとき）
    ##### 例2: 直前2つの分割候補点のラベルの組み合わせ "H2:" + history[i - 2] + history[i - 1]
    ##### 例3: 直前のラベルと文字の組み合わせ       "H1C0:" + history[i - 1] + char_list[i]
    ##### 例4: 今の単語が何文字続いているか（直前の "|" から数える）

    return X_list
