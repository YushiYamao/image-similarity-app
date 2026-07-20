from __future__ import annotations

import io
import math
import os
from pathlib import Path

import numpy as np
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_file,
)
from PIL import (
    Image,
    ImageOps,
    UnidentifiedImageError,
)


# =========================================================
# 基本設定
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

REFERENCE_IMAGE_PATH = (
    BASE_DIR
    / "reference"
    / "reference.jpg"
)

ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "webp",
}

MAX_FILE_SIZE = 10 * 1024 * 1024

# 画像比較時のサイズ
COMPARE_WIDTH = 256
COMPARE_HEIGHT = 256

# MSEを類似度へ変換するときの調整値
#
# 大きくする:
#   異なる画像でも類似度が高くなりやすい
#
# 小さくする:
#   少しの違いでも類似度が低くなりやすい
MSE_SCALE = 15000.0


# =========================================================
# 類似度に応じて表示する文章
# =========================================================
#
# 別の文章へ変更する場合は、
# 以下のFULL_TEXTを書き換えてください。
# =========================================================

FULL_TEXT = (
    "『VOICEROID2 結月ゆかり』は、大人の女性の情感あふれる声を"
    "ベースとした入力文字読み上げソフトです。"
    "あなたのお好みの文章や言葉をテキストで入力するだけで、"
    "簡単に読み上げさせることができます。"
)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE


# =========================================================
# 共通処理
# =========================================================

def clamp(
    value: float,
    minimum: float,
    maximum: float,
) -> float:
    """
    数値を指定した範囲内に収める。
    """
    return max(
        minimum,
        min(maximum, value),
    )


def allowed_file(filename: str) -> bool:
    """
    ファイルの拡張子が許可されているか確認する。
    """
    if "." not in filename:
        return False

    extension = filename.rsplit(
        ".",
        1,
    )[1].lower()

    return extension in ALLOWED_EXTENSIONS


def prepare_image(
    image: Image.Image,
) -> Image.Image:
    """
    画像の向き、カラーモード、サイズを統一する。
    """
    # スマートフォン画像などの回転情報を反映
    image = ImageOps.exif_transpose(image)

    # RGB形式へ統一
    image = image.convert("RGB")

    # 中央を基準に比較用サイズへ変換
    image = ImageOps.fit(
        image,
        (COMPARE_WIDTH, COMPARE_HEIGHT),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )

    return image


def image_to_array(
    image: Image.Image,
) -> np.ndarray:
    """
    PIL画像をNumPy配列へ変換する。
    """
    prepared_image = prepare_image(image)

    return np.asarray(
        prepared_image,
        dtype=np.float32,
    )


# =========================================================
# 二乗誤差による類似度計算
# =========================================================

def calculate_mse_similarity(
    reference_array: np.ndarray,
    uploaded_array: np.ndarray,
) -> dict[str, float]:
    """
    2枚の画像のRGB画素を比較し、
    平均二乗誤差から類似度を算出する。

    MSE:
        各画素の差を二乗した値の平均

    RMSE:
        MSEの平方根

    similarity:
        MSEを0～100%へ変換した値
    """
    if reference_array.shape != uploaded_array.shape:
        raise ValueError(
            "比較する画像の配列サイズが一致していません。"
        )

    # 各画素・各RGBチャンネルの差
    difference = (
        reference_array
        - uploaded_array
    )

    # 平均二乗誤差
    mse = float(
        np.mean(
            np.square(difference)
        )
    )

    # 二乗平均平方根誤差
    rmse = math.sqrt(mse)

    # RGB画素の最大二乗誤差
    max_mse = float(255 ** 2)

    # 最大誤差に対するMSEの割合
    normalized_mse = mse / max_mse

    # MSEが0なら100%
    # MSEが増えるほど0%へ近づく
    similarity = (
        math.exp(
            -mse / MSE_SCALE
        )
        * 100.0
    )

    similarity = clamp(
        similarity,
        0.0,
        100.0,
    )

    return {
        "similarity": similarity,
        "mse": mse,
        "rmse": rmse,
        "normalized_mse": normalized_mse,
    }


def get_similarity_label(
    similarity: float,
) -> str:
    """
    類似度に応じた判定文を返す。
    """
    if similarity >= 95:
        return "ほぼ結月ゆかり"

    if similarity >= 80:
        return "結月ゆかりに似てる"

    if similarity >= 60:
        return "結月ゆかりっぽい"

    if similarity >= 40:
        return "ちょっとだけ結月ゆかりに似てる"

    if similarity >= 20:
        return "結月ゆかりじゃない"

    return "結月ゆかりじゃねぇな誰だお前！"


# =========================================================
# 文章解放処理
# =========================================================

def get_partial_text(
    full_text: str,
    similarity: float,
) -> tuple[str, int]:
    """
    類似度と同じ割合だけ、
    文章の先頭から文字を取り出す。

    例:
        類似度100% → 全文
        類似度50%  → 全体の約半分
        類似度0%   → 0文字
    """
    similarity = clamp(
        similarity,
        0.0,
        100.0,
    )

    total_length = len(full_text)

    visible_length = round(
        total_length
        * similarity
        / 100.0
    )

    visible_length = max(
        0,
        min(
            total_length,
            visible_length,
        ),
    )

    partial_text = full_text[
        :visible_length
    ]

    return (
        partial_text,
        visible_length,
    )


# =========================================================
# 基準画像の読み込み
# =========================================================

def load_reference_array() -> np.ndarray:
    """
    基準画像を読み込み、比較用配列へ変換する。
    """
    if not REFERENCE_IMAGE_PATH.exists():
        raise FileNotFoundError(
            "\n基準画像が見つかりません。\n"
            "次の場所に画像を配置してください。\n"
            f"{REFERENCE_IMAGE_PATH}\n"
        )

    try:
        with Image.open(
            REFERENCE_IMAGE_PATH
        ) as image:
            reference_array = image_to_array(
                image
            )

        print("基準画像を読み込みました。")
        print(REFERENCE_IMAGE_PATH)
        print(
            "比較サイズ:"
            f" {COMPARE_WIDTH}×{COMPARE_HEIGHT}"
        )

        return reference_array

    except UnidentifiedImageError as error:
        raise ValueError(
            "基準画像を画像ファイルとして"
            "読み込めませんでした。"
        ) from error


# 起動時に基準画像を読み込む
reference_array = load_reference_array()


# =========================================================
# Flaskルート
# =========================================================

@app.route("/", methods=["GET"])
def index():
    """
    メイン画面を表示する。
    """
    return render_template(
        "index.html"
    )


@app.route(
    "/reference-image",
    methods=["GET"],
)
def reference_image():
    """
    基準画像をブラウザへ送信する。
    """
    if not REFERENCE_IMAGE_PATH.exists():
        return jsonify({
            "success": False,
            "message": "基準画像が見つかりません。",
        }), 404

    return send_file(
        REFERENCE_IMAGE_PATH
    )


@app.route(
    "/compare",
    methods=["POST"],
)
def compare():
    """
    アップロード画像と基準画像を比較する。
    """
    if "image" not in request.files:
        return jsonify({
            "success": False,
            "message": "画像が送信されていません。",
        }), 400

    uploaded_file = request.files["image"]

    if uploaded_file.filename == "":
        return jsonify({
            "success": False,
            "message": "画像を選択してください。",
        }), 400

    if not allowed_file(
        uploaded_file.filename
    ):
        return jsonify({
            "success": False,
            "message": (
                "対応していないファイル形式です。"
                "JPG、PNG、WebPを使用してください。"
            ),
        }), 400

    try:
        file_data = uploaded_file.read()

        if not file_data:
            return jsonify({
                "success": False,
                "message": (
                    "画像ファイルの内容が空です。"
                ),
            }), 400

        with Image.open(
            io.BytesIO(file_data)
        ) as uploaded_image:
            uploaded_array = image_to_array(
                uploaded_image
            )

        result = calculate_mse_similarity(
            reference_array,
            uploaded_array,
        )

        similarity = result["similarity"]
        mse = result["mse"]
        rmse = result["rmse"]
        normalized_mse = result[
            "normalized_mse"
        ]

        rounded_similarity = round(
            similarity,
            1,
        )

        (
            partial_text,
            visible_character_count,
        ) = get_partial_text(
            FULL_TEXT,
            similarity,
        )

        total_character_count = len(
            FULL_TEXT
        )

        return jsonify({
            "success": True,

            # 類似度
            "similarity": rounded_similarity,

            # 二乗誤差
            "mse": round(
                mse,
                2,
            ),
            "rmse": round(
                rmse,
                2,
            ),
            "normalized_mse": round(
                normalized_mse,
                6,
            ),

            # 比較画像サイズ
            "comparison_width": (
                COMPARE_WIDTH
            ),
            "comparison_height": (
                COMPARE_HEIGHT
            ),

            # 判定文
            "label": get_similarity_label(
                similarity
            ),

            "message": (
                "2枚の画像の画素を比較した結果、"
                f"類似度は{rounded_similarity:.1f}%です。"
            ),

            # 類似度に応じて解放された文章
            "partial_text": partial_text,
            "visible_character_count": (
                visible_character_count
            ),
            "total_character_count": (
                total_character_count
            ),
            "unlock_rate": rounded_similarity,
        })

    except UnidentifiedImageError:
        return jsonify({
            "success": False,
            "message": (
                "画像ファイルとして"
                "読み込めませんでした。"
            ),
        }), 400

    except Image.DecompressionBombError:
        return jsonify({
            "success": False,
            "message": (
                "画像の解像度が大きすぎます。"
            ),
        }), 400

    except Exception:
        app.logger.exception(
            "画像比較中にエラーが発生しました"
        )

        return jsonify({
            "success": False,
            "message": (
                "画像の解析中に"
                "エラーが発生しました。"
            ),
        }), 500


# =========================================================
# エラーハンドリング
# =========================================================

@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({
        "success": False,
        "message": (
            "ファイルサイズは"
            "10MB以下にしてください。"
        ),
    }), 413


@app.errorhandler(404)
def page_not_found(_error):
    return jsonify({
        "success": False,
        "message": (
            "指定されたページは"
            "見つかりませんでした。"
        ),
    }), 404


# =========================================================
# アプリ起動
# =========================================================

if __name__ == "__main__":
    print("画像類似度判定アプリを起動します。")
    print(f"MSE_SCALE: {MSE_SCALE}")
    print(
        "解放文章の文字数:"
        f" {len(FULL_TEXT)}文字"
    )

    app.run(
        host="0.0.0.0",
        port=int(
            os.environ.get(
                "PORT",
                5000,
            )
        ),
        debug=True,
        use_reloader=False,
    )