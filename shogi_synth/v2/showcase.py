"""Render a matched contact sheet and leave the JPEG/JSON pairs in place."""

import argparse
from pathlib import Path

from .cli import main

CASES = [
    ("physical", "木製盤・錦旗", "木駒を1枚ずつ駒台に配置", "--preset physical"),
    (
        "tagged",
        "木製盤 × 数字タグ",
        "同じ駒台で複数枚を赤い数字に集約",
        "--preset tagged",
    ),
    (
        "display",
        "解説大盤・丸ゴシック",
        "盤シート、磁石駒、左右2列",
        "--preset display --font rounded",
    ),
    (
        "cursive",
        "画面 × 立体木駒・草書",
        "青い盤面に木駒と左右の数字タグ",
        "--preset app --piece wood --font cursive --hands sides --theme ice --elevation 64 --tag black",
    ),
    (
        "app",
        "アプリ・ゴシック",
        "正投影、上下の持ち駒欄と時計",
        "--preset app --theme mint",
    ),
    (
        "seal",
        "大盤 × アプリ表示・篆書",
        "磁石駒と上下バー、1枚にも倍率を表示",
        "--preset display --font seal --hands bars --tag-one --counts badge --tag times",
    ),
]


HAND_CASES = [
    (
        "messy-bars",
        "上下バー・非整列",
        "後手は反転、数字だけ正立",
        "--preset app --hand-layout messy --tag-orientation upright --tag-one --theme mint",
    ),
    (
        "separate",
        "上下バー・個別",
        "後手も正立、駒種順に1枚ずつ",
        "--preset app --counts individual --gote-orientation upright --hand-layout line",
    ),
    (
        "sides",
        "左右余白・非整列",
        "後手の向きと並び順をランダム化",
        "--preset display --hand-layout messy --gote-orientation random --hand-order shuffle --columns 3 --font rounded",
    ),
    (
        "line",
        "左右余白・一列",
        "両側とも1枚ずつ縦並び",
        "--preset display --hand-layout line --font rounded",
    ),
    (
        "fan",
        "木製駒台・扇形",
        "駒に追従する数字タグ",
        "--preset tagged --hand-layout fan --tag-one --font gothic --elevation 64",
    ),
    (
        "stack",
        "木製駒台・積み重ね",
        "同種をまとめて積む。後手の歩は4枚",
        "--preset physical --counts stack --hand-layout grid --elevation 31 --font 一字駒",
    ),
    (
        "fixed",
        "上下バー・固定7種",
        "飛・角・金・銀・桂・香・歩の空き欄を維持",
        "--preset app --hand-order fixed --hand-layout line --gote-orientation upright --theme ice --tag black",
    ),
    (
        "columns",
        "上下バー・複数列",
        "4列、順番を混ぜて位置と角度を揺らす",
        "--preset app --hand-layout columns --columns 4 --hand-order shuffle --hand-jitter .12 --hand-rotation 12 --tag-one --tag times",
    ),
]


def gallery(directory, cases=CASES):
    cards = []
    for name, title, desc, flags in cases:
        main([str(directory / name), "--seed", "6", "--plies", "115", *flags.split()])
        cards.append(
            f'<figure><figcaption><b>{title}</b><br>{desc}</figcaption><img alt="{title}" src="{name}/000000006.jpg"></figure>'
        )
    html = (
        """<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>同一局面の合成比較</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;color:inherit}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px 12px}
figure{margin:0}figcaption{font-size:12px;line-height:1.6;margin-bottom:6px}
b{font-size:14px}img{width:100%;display:block;border-radius:8px;cursor:zoom-in}
figure.large{grid-column:1/-1}figure.large img{cursor:zoom-out}
@media(max-width:530px){main{display:block}figure{margin-bottom:20px}}
</style><main>"""
        + "".join(cards)
        + """</main><script>
for(const img of document.images)img.onclick=()=>{img.parentElement.classList.toggle('large');img.scrollIntoView({block:'nearest'})}
</script></html>"""
    )
    (directory / "index.html").write_text(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--hands", action="store_true")
    args = parser.parse_args()
    gallery(args.directory, HAND_CASES if args.hands else CASES)
