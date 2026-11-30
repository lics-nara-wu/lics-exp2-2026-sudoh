# 計算機実験II（須藤担当分）の環境設定
#
# 作業を始めるときに、毎回次のコマンドで読み込んでください。
#   source ~/exp2_2026_nlp/env.sh
#
# 読み込むと、作業ディレクトリへの移動と Python の仮想環境の有効化が行われ、
# 以下の変数が使えるようになります。
#   ${EXPDIR}  : 自分の作業ディレクトリ
#   ${DATADIR} : 単語分割の実験用データ（教員が用意したもの）の場所

export EXPDIR=${HOME}/exp2_2026_nlp

### 教員が用意したデータの場所
export SHAREDIR=/export/unix-files/sudoh/Project/Exp2/2026
export DATADIR=${SHAREDIR}/data
export WRIME_V2=${SHAREDIR}/wrime/wrime-ver2.tsv
export WORDSEG_DICT=${DATADIR}/unidic.pkl

### Python が日本語（UTF-8）を正しく扱えるようにする
export PYTHONUTF8=1

### Python の仮想環境を有効にして、作業ディレクトリに移動する
if [ -f "${EXPDIR}/.venv/bin/activate" ]; then
    source "${EXPDIR}/.venv/bin/activate"
else
    echo "WARNING: 仮想環境 ${EXPDIR}/.venv が見つかりません。SETUP.md の手順で作成してください。"
fi
cd "${EXPDIR}"
