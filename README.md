# shogi-synth

スマホで対局中の盤を撮った状況を Blender Cycles で合成し、JPEG と正解 JSON を同時に出力します。
盤駒・大盤・アプリを同一局面で比較する場合は [合成 v2](V2.md) と [共通認識の実験案](RECOGNITION.md) を参照してください。


## 生成サンプル

同梱の `samples` と `variants` は旧版で生成した画像です。成銀・成桂・成香に「成桂」「圭」などの表記が残っているため、学習用には現行版で新しく生成してください。

<table>
  <tr>
    <td width="50%" align="center">
      <a href="samples/000000001.jpg"><img src="samples/000000001.jpg" alt="木のテーブルに置いた将棋盤を斜めから撮影した局面"></a>
      木のテーブル・一文字駒 · <a href="samples/000000001.json">正解JSON</a>
    </td>
    <td width="50%" align="center">
      <a href="samples/000000008.jpg"><img src="samples/000000008.jpg" alt="畳の上の厚い将棋盤と左右の駒台"></a>
      畳・厚い将棋盤 · <a href="samples/000000008.json">正解JSON</a>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="samples/000000003.jpg"><img src="samples/000000003.jpg" alt="布の上に持ち駒が散らばり、盤上に朱色の成駒がある局面"></a>
      駒台なし・朱色の成駒 · <a href="samples/000000003.json">正解JSON</a>
    </td>
    <td width="50%" align="center">
      <a href="variants/000000000.jpg"><img src="variants/000000000.jpg" alt="二つ折り盤を上から撮影し、駒台の持ち駒がさまざまな方向を向いた局面"></a>
      二つ折り盤・黒い成駒 · <a href="variants/000000000.json">正解JSON</a>
    </td>
  </tr>
</table>

## 使い方

Python 3.11 と依存パッケージは uv で取得します。Blender アプリの起動は不要です。Apple Silicon の macOS で動作確認しました。

プロジェクトのディレクトリで実行します。初回は依存パッケージをダウンロードします。

```sh
uv run shogi-synth fonts
uv run shogi-synth generate out/train -n 100 --seed 1000 --full
uv run shogi-synth validate out/train --full
```

上の例ではシード1000〜1099を使い、各シードを9桁にゼロ埋めした名前で JPEG と JSON を保存します。次は `--seed 1100` から続けられます。既存ファイルにぶつかると上書きせず停止します。全オプションは `uv run shogi-synth generate --help` で確認できます。

## 書体

画像ごとに13書体から各1/13の確率で1つ選び、盤上と両者の持ち駒に共通で使います。抽選は独立しているため、生成枚数が書体ごとに揃うとは限りません。

- 写真由来の9書体は錦旗、水無瀬、菱湖、源兵衛清安、金龍、鵞堂、淇洲、昇龍、一字駒です。
- TTF の4書体は ShipporiMincho、YujiBoku、YujiMai、YujiSyuku です。

```sh
# 錦旗に固定
uv run shogi-synth generate out/kinki --font 錦旗

# 指定した2書体を各1/2で抽選
uv run shogi-synth generate out/pair -n 20 --font 錦旗 --font YujiMai

# 写真由来の9書体だけを抽選
uv run shogi-synth generate out/photo -n 20 --font-source photo
```

`--font` は重複指定しても重みが増えません。`--font-source` は `photo` または `ttf` で候補を絞ります。両オプションは排他です。選んだ書体と由来を JSON の `style.font` と `style.font_source` に記録します。

成銀・成桂・成香には、写真から抽出した駒種ごとに異なる「金」の崩し字を使います。写真書体では同じ駒セット、TTF 書体ではシードから選んだ写真書体1組の字形を使い、出典を `style.gold_set` に記録します。一文字駒・二文字駒ともに `pieces[].text` は「金」です。駒種と向きの判別には `pieces[].symbol` を使ってください。

駒尻の厚みは各駒の横幅の33.5%で、駒の上面は底面に対して先端へ10度傾きます。盤上と駒台で同じ形状を使います。

## 局面

- `--plies 0` は初期局面、正整数なら最大で指定手数まで進めます。未指定時は初期局面から終盤相当まで混ぜます。
- `--sfen '局面文字列'` は局面を固定します。`--sfen-file positions.txt` は空行を除いて1行1局面を順に使います。
- `-n` または `--count` の既定値は1枚です。SFENファイルを渡した場合は各局面を1枚ずつ生成します。局面数を超える枚数を指定すると先頭に戻ります。

自動生成では python-shogi の合法手から駒取りや成りを優先して選びます。実戦の分布を重視する場合は棋譜から切り出した SFEN を使ってください。入力局面の合法性は呼び出し側で確認してください。

## 盤・駒と撮影条件

| 引数 | 効果 |
|---|---|
| `--board flat` / `folding` | 平盤または中央が浮いた二つ折り盤。未指定なら抽選 |
| `--stands none` / `present` / `ordered` / `messy` / `dense` | 駒台なし、整列と乱雑から抽選、整列、乱雑、密集。未指定なら有無から抽選 |
| `--stand-style block` / `legged` / `pedestal` / `varied` | 板状（既定）、四本足、一本足、3形状から抽選。板状以外の指定では濃い木目も抽選 |
| `--tokin original` / `cursive` | 「と」に書体本来の字形または手描きの崩し字を使用。未指定なら Yuji 系でのみ手描きも抽選 |
| `--promoted-color black` / `red` | 成駒の色。未指定なら写真は黒、TTF は黒または朱を抽選 |
| `--full` | 持ち駒まで画角に収める。未指定なら持ち駒が切れることがある。物体による遮蔽は別途発生しうる |
| `--low-angle` | 仰角14〜22度、方位0〜360度を一様に抽選。26mm相当の画角で床・壁・柱・幅木を描画 |
| `--elevation 14` | 仰角を固定（14〜22度）。低位置撮影が有効になる |
| `--azimuth 90` | 方位を固定（0度以上360度未満）。先手側が0度、先手から見て右が90度、後手側が180度。低位置撮影が有効になる |
| `--size 1280x960` | 幅×高さ。縦長にも対応 |
| `--samples 12` | Cycles のサンプル数。試作は4、細線や影の品質を重視する場合は24以上が目安 |
| `--lens-k` | -0.12〜0.30。負で糸巻き型、正で樽型、0で湾曲なし。低位置撮影の既定値は0、それ以外は抽選 |

```sh
uv run shogi-synth generate out/dense --stands dense --stand-style varied --full
uv run shogi-synth generate out/low --low-angle --full -n 20
uv run shogi-synth generate out/right --elevation 14 --azimuth 90 --full
```

`--stands dense` では、駒種順に詰めた横列（`rows`）、扇形（`fan`）、一部の駒を重ねた配置（`overlap`）から画像ごとに選びます。`--stand-style legged`、`pedestal`、`varied` を単独で指定すると駒台を置きます。`--stands none` があればそちらを優先します。JSON の `style.stand_layout`、`style.dense_pattern`、`style.stand_style` に配置、密集パターン、実際の形状を記録します。該当しない項目は null です。

低位置撮影では同じシードで角度を変えても局面・照明・背景は共通です。盤を画角に収めるため、カメラの距離は構図に合わせて変わります。手指や人物は描画していません。成駒と持ち駒の有無は局面で決まります。

## ラベル

座標はすべて左上原点で右向きが x、下向きが y のピクセル値です。

| 項目 | 意味 |
|---|---|
| elevation_deg / azimuth_deg | 盤面からの仰角 / 盤の中心から見たカメラの方位（度） |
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

`validate` は画像の読み込み、寸法、SFEN と全駒ラベルの一致、交点配列の形と四隅、画角を検査します。画像を認識して文字を検証する機能はありません。

## 同梱素材

駒の9書体は、写真から抽出した字形を1ビットの白黒マスクとして同梱しています。元写真は含みません。`shogi_synth/assets/pieces` の各 PNG は左上から横5面ずつ、王・玉・飛・角・金／銀・桂・香・歩・龍／馬・成銀・成桂・成香・と の順です。`sizes.json` に駒の相対寸法を収録し、木目・照明・背景は描画時に合成します。

- [Poly Haven](https://polyhaven.com/license) の CC0 テクスチャ。assets の各 JPG の拡張子を除いた名前が素材 ID です。取得元は https://polyhaven.com/a/ に ID を続けたページです。
- [Google Fonts](https://github.com/google/fonts/tree/main/ofl) の Yuji Boku、Yuji Mai、Yuji Syuku、Shippori Mincho。各書体の SIL Open Font License と著作権表記を assets に同梱しています。
