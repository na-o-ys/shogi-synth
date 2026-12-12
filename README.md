# shogi-synth

スマホで対局中の盤を撮った状況を Blender Cycles で合成し、JPEG と正解 JSON を同時に出力します。Python 3.11 と依存パッケージは uv で取得します。Blender アプリの起動は不要です。Apple Silicon の macOS で動作確認しました。

## 生成

このディレクトリで実行します。初回は bpy などのダウンロードが発生します。

```sh
uv run python generate.py --out out/train --seed 1000 --count 100 --full
uv run python validate.py out/train --full
```

- 画像名は seed の9桁ゼロ埋めです。上の例は 1000〜1099 を生成します。次は 1100 から続けられます。既存ファイルがあれば上書きせず停止します。
- 通常は盤を画面に収めます。持ち駒が切れる構図も含みます。持ち駒認識には `--full` を推奨します。画面内でも斜めから見て他の物体に隠れる場合があります。
- `--stands auto` で駒台の有無を抽選します。`yes` または `no` で固定できます。
- `--width 1280 --height 960 --samples 12` が既定値です。縦長も指定できます。試作には 4 samples、細線や影を重視する場合は 24 samples 以上が目安です。
- `--plies 0` で初期局面、正整数で指定手数まで進めます。終局や千日手で早く止まる場合があります。未指定時は初期局面から終盤相当まで混ぜます。
- `--sfen '局面文字列'` で局面を固定できます。`--sfen-file positions.txt` は1行1局面の SFEN を先頭から順に読み、行数を超えると先頭に戻ります。生成枚数は常に `--count` で指定します。入力局面の合法性は呼び出し側で確認してください。
- 同じ設定、同じ入力順、同じ seed で配置を再現できます。描画環境によるピクセル差はあり得ます。

既定の局面は python-shogi の合法手から、駒取りや成りを優先しつつランダムに選びます。実戦の指し手分布とは異なります。実戦らしさを重視する場合は棋譜から切り出した SFEN を与えてください。評価用の分割は元の対局単位で行い、実写でも検証してください。手指、人物、部屋全体は描画していません。

## 撮影と駒のバリエーション

指定しなければ各条件を抽選します。成駒や持ち駒の有無は局面で決まります。

| 引数 | 効果 |
|---|---|
| `--lens-k` | -0.12〜0.30。負で糸巻き型、正で樽型、0 で湾曲なし。未指定時は湾曲なしを含めて抽選 |
| `--fold yes/no/auto` | 中央が浮いた二つ折り盤。左右の辺が五段目で折れ、片面の傾斜は1.5〜6度 |
| `--stand-layout messy/ordered/auto` | 駒台の上で持ち駒をランダムに散らすか、整列させるかを指定。明示すると駒台ありになる |
| `--script cursive/regular/auto` | cursive は毛筆系3書体から選び、「と」を独自の連綿した筆跡で描く。regular はフォントの字形をそのまま使う |
| `--promoted black/red/auto` | 成駒の文字色。auto は約37%が黒 |

## ラベル

座標はすべて左上原点で右向きが x、下向きが y のピクセル値です。

| 項目 | 意味 |
|---|---|
| sfen | 手番、持ち駒、手数を含む局面 |
| board / grid | 盤の外縁 / 罫線外周。先手から見た左上、右上、右下、左下の順（9a、1a、1i、9i 側） |
| intersections | 10×10 の罫線交点。先手から見た上から下の行、左から右の列 |
| pieces[].square | USI の升名。持ち駒は null |
| owner / symbol / text | b は先手、w は後手。SFEN 駒記号、実際に描いた文字 |
| top | 面取り前の駒上面の五角形。駒の持ち主から見た左下、右下、右肩、先端、左肩の順 |
| inside_frame | 上面5点がすべて画面内かどうか。遮蔽は判定しません |
| style | 背景、盤材、盤の寸法（升の横幅を1とする）、駒台、駒の素材・書体など |

折りたたみ盤の board_seam は折れ目の奥側と手前側の順に、各板の左右端を記録します。grid_seam は同じ順で縦罫線10本と折れ目の交点を記録します。平面なら両方とも空配列です。style.fold_deg は片面の傾斜角です。

全座標にはレンズ歪みを適用済みです。lens_k は画像中心を原点、半対角長を1として、出力座標 p から元の座標へ p × (1 + k |p|²) / (1 + max(k, 0)) で戻す係数です。湾曲や折れ目があると四隅だけの射影変換では盤全体を補正できません。

validate.py は画像の読み込み、寸法、SFEN と全駒ラベルの一致、交点配列の形と四隅、画角を検査します。画像を認識して文字を検証する機能はありません。

## 追加サンプルの再生成

```sh
uv run python generate.py --fold yes --stand-layout messy --script cursive --promoted black --lens-k .23 --full --seed 0 --out out/variants --samples 10
uv run python generate.py --fold yes --stands no --script cursive --promoted red --lens-k -.1 --seed 3 --out out/variants --samples 10
uv run python generate.py --fold yes --stand-layout messy --script cursive --promoted black --lens-k .3 --seed 11 --out out/variants --samples 10
uv run python validate.py out/variants
uv run python -m unittest
```

## 初版サンプルの再生成

samples の12枚は初版 582310f で生成しました。現在の版は抽選順が変わっています。

```sh
uv run python generate.py --out out/demo --width 1200 --height 960 --count 6 --samples 10 --full
uv run python generate.py --out out/demo --width 1200 --height 960 --count 6 --samples 8 --seed 6
uv run python validate.py out/demo
```

## 同梱素材

- [Poly Haven](https://polyhaven.com/license) の CC0 テクスチャ。assets の各 JPG の拡張子を除いた名前が素材 ID です。取得元は https://polyhaven.com/a/ に ID を続けたページです。
- [Google Fonts](https://github.com/google/fonts/tree/main/ofl) の Yuji Boku、Yuji Mai、Yuji Syuku、Shippori Mincho。各書体の SIL Open Font License と著作権表記を assets に同梱しています。
