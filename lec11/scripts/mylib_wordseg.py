###
### mylib_wordseg.py
### 単語分割のための自作ライブラリ
###
### 【課題】次の2つの関数を完成させてください。
###   課題1: extract_features  ... 分割候補点（文字と文字の間）の特徴量を抽出する
###   課題2: apply_wordseg     ... 分割する/しないのラベルを使って、分かち書きした文字列を作る
###
### できたかどうかは、次のコマンドで確認できます。
###   python3 check_wordseg.py
###

import regex as re


##### 課題1
def extract_features(char_list, i):
    """ 文字のリスト char_list と 分割候補点の番号 i から、その分割候補点の特徴量を抽出する

        分割候補点 i とは「char_list[i] と char_list[i+1] の間」のこと。
        i は 0 から len(char_list)-2 までの値をとる。

        入力例:
            char_list = ['私', 'は', '学', '生', 'で', 'す']
            i = 0                 （「私」と「は」の間）
        出力例:
            ['L0:私', 'R0:は']

        「私」と「は」の間が分割されるかどうかを判断する特徴量として
            - 分割候補点のすぐ左にある文字が「私」 → "L0:私"
            - 分割候補点のすぐ右にある文字が「は」 → "R0:は"
        の2つを抽出した場合の例。

        注意: 特徴量の文字列の中に空白を入れないこと（空白で区切られて別の特徴量になってしまう）
    """
    X_list = []   ### 特徴量のリスト

    ##### 特徴量抽出部 はじまり
    X_list.append("L0:" + char_list[i])
    X_list.append("R0:" + char_list[i + 1])

    ##### ↑他にどういう特徴量が取り出せるか考えて、ここに追加してみてください
    ##### 例1: 文字の種類 … このファイルの末尾にある chartype という関数を使う
    #####   chartype('私') => '漢字'
    #####   chartype('は') => 'ひらがな'
    #####   chartype('ワ') => 'カタカナ'
    #####   chartype('1')  => '数字'
    #####   chartype('A')  => '欧字'
    #####   chartype('（') => 'その他'
    ##### 例2: もう少し離れた文字 … char_list[i - 1] や char_list[i + 2]
    #####   ※ リストの範囲外を参照しないように if で確認すること（README の「リストの範囲」を参照）

    ##### 特徴量抽出部 おわり

    return X_list


##### 課題2
def apply_wordseg(line, label_list):
    """ 分かち書きされていない文字列 line と、分割ラベルのリスト label_list から、
        分かち書きされた文字列を返す

        label_list[j] は「(空白を除いて数えて) j番目の文字 と j+1番目の文字 の間」のラベル
            "|" : 分割する（空白を入れる）
            "-" : 分割しない

        入力例:
            line       = "私はNara WUの学生です"
            label_list = ['|', '|', '-', '-', '-', '|', '-', '|', '|', '-', '|', '-']
        望まれる出力:
            "私 は Nara WU の 学生 です"

        注意:
            - label_list の数は「空白を除いた文字数 - 1」（この例では 13文字なので 12個）
            - line にもともと入っている空白（「Nara」と「WU」の間）はそのまま残すこと
              その箇所のラベル（この例では label_list[5]）は "|" でも "-" でも無視してよい

        ヒント:
            - 文字列の末尾に文字を追加するには line_wordseg += c とする
            - 空白を追加するときは line_wordseg += " " とする
    """
    line_wordseg = ""
    j = 0   ### これまでに追加した「空白以外の文字」の数（label_list の何番目を見るかに使う）

    for c in line:
        ##### このfor文の中身を作成する（編集するときは次の行の pass を削除すること）
        ##### 考え方の一例:
        #####   (a) c が空白なら、そのまま line_wordseg に追加して次の文字へ進む（continue）
        #####   (b) そうでなく、1文字目でもなく、直前の文字との間のラベル label_list[j-1] が "|" なら、
        #####       c の前に空白を追加する
        #####   (c) c を追加して、j を1増やす
        pass

    return line_wordseg


##### これ以下の部分は変更不要
def chartype(char):
    """ 文字の種類を返す """
    if re.match(r'\p{Han}', char):
        return "漢字"
    elif re.match(r'\p{Hiragana}', char):
        return "ひらがな"
    elif re.match(r'\p{Katakana}', char) or char == "ー":
        return "カタカナ"
    elif char.isdigit():
        return "数字"
    elif char.isalpha():
        return "欧字"
    else:
        return "その他"
