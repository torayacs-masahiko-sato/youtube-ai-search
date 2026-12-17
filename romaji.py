"""
ローマ字 → かな の読み替え（お客様向け検索で使用）

目的:
  日本語入力をオンにし忘れて「gure-dhinngu」「me-ru」のようにローマ字のまま検索されると、
  結果が0件になりやすい。そこで、ローマ字として最後まで読める綴りだけを、かなに読み替えて検索し直す。

方針（誤って読み替えないための条件）:
  - 英小文字・長音の「-」・アポストロフィ・空白だけでできた検索語に限る（数字・記号・全角文字が入れば対象外）
  - 全体で3文字以上
  - すべての語がローマ字として最後まで読めること（「bakk」「printer」のように読み残しが出る語があれば対象外）
  - 判定に使う辞書・コーパスの扱いは main.py 側（FAQ・動画にその英字の語がそのまま出てくる場合は読み替えない）

ローマ字の綴りは Microsoft IME とおおむね同じ（例: dhi=でぃ, li/xi=ぃ, nn=ん, 子音の重ね=っ, -=ー）。
外部ライブラリは使わない。
"""
import re
from typing import Optional

# 長い綴りから順に当てはめる
_TABLE = {
    # 母音
    "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お",
    # か行
    "ka": "か", "ki": "き", "ku": "く", "ke": "け", "ko": "こ",
    "kya": "きゃ", "kyi": "きぃ", "kyu": "きゅ", "kye": "きぇ", "kyo": "きょ",
    "ca": "か", "ci": "し", "cu": "く", "ce": "せ", "co": "こ",
    "qa": "くぁ", "qi": "くぃ", "qu": "く", "qe": "くぇ", "qo": "くぉ",
    "kwa": "くぁ", "kwi": "くぃ", "kwu": "くぅ", "kwe": "くぇ", "kwo": "くぉ",
    # が行
    "ga": "が", "gi": "ぎ", "gu": "ぐ", "ge": "げ", "go": "ご",
    "gya": "ぎゃ", "gyi": "ぎぃ", "gyu": "ぎゅ", "gye": "ぎぇ", "gyo": "ぎょ",
    "gwa": "ぐぁ", "gwi": "ぐぃ", "gwu": "ぐぅ", "gwe": "ぐぇ", "gwo": "ぐぉ",
    # さ行
    "sa": "さ", "si": "し", "su": "す", "se": "せ", "so": "そ",
    "shi": "し", "sha": "しゃ", "shu": "しゅ", "she": "しぇ", "sho": "しょ",
    "sya": "しゃ", "syi": "しぃ", "syu": "しゅ", "sye": "しぇ", "syo": "しょ",
    "swa": "すぁ", "swi": "すぃ", "swu": "すぅ", "swe": "すぇ", "swo": "すぉ",
    # ざ行
    "za": "ざ", "zi": "じ", "zu": "ず", "ze": "ぜ", "zo": "ぞ",
    "ji": "じ", "ja": "じゃ", "ju": "じゅ", "je": "じぇ", "jo": "じょ",
    "jya": "じゃ", "jyi": "じぃ", "jyu": "じゅ", "jye": "じぇ", "jyo": "じょ",
    "zya": "じゃ", "zyi": "じぃ", "zyu": "じゅ", "zye": "じぇ", "zyo": "じょ",
    # た行
    "ta": "た", "ti": "ち", "tu": "つ", "te": "て", "to": "と",
    "chi": "ち", "cha": "ちゃ", "chu": "ちゅ", "che": "ちぇ", "cho": "ちょ",
    "tya": "ちゃ", "tyi": "ちぃ", "tyu": "ちゅ", "tye": "ちぇ", "tyo": "ちょ",
    "cya": "ちゃ", "cyi": "ちぃ", "cyu": "ちゅ", "cye": "ちぇ", "cyo": "ちょ",
    "tsu": "つ", "tsa": "つぁ", "tsi": "つぃ", "tse": "つぇ", "tso": "つぉ",
    "tha": "てゃ", "thi": "てぃ", "thu": "てゅ", "the": "てぇ", "tho": "てょ",
    "twa": "とぁ", "twi": "とぃ", "twu": "とぅ", "twe": "とぇ", "two": "とぉ",
    # だ行
    "da": "だ", "di": "ぢ", "du": "づ", "de": "で", "do": "ど",
    "dya": "ぢゃ", "dyi": "ぢぃ", "dyu": "ぢゅ", "dye": "ぢぇ", "dyo": "ぢょ",
    "dha": "でゃ", "dhi": "でぃ", "dhu": "でゅ", "dhe": "でぇ", "dho": "でょ",
    "dwa": "どぁ", "dwi": "どぃ", "dwu": "どぅ", "dwe": "どぇ", "dwo": "どぉ",
    # な行
    "na": "な", "ni": "に", "nu": "ぬ", "ne": "ね", "no": "の",
    "nya": "にゃ", "nyi": "にぃ", "nyu": "にゅ", "nye": "にぇ", "nyo": "にょ",
    # は行
    "ha": "は", "hi": "ひ", "hu": "ふ", "he": "へ", "ho": "ほ",
    "hya": "ひゃ", "hyi": "ひぃ", "hyu": "ひゅ", "hye": "ひぇ", "hyo": "ひょ",
    "fa": "ふぁ", "fi": "ふぃ", "fu": "ふ", "fe": "ふぇ", "fo": "ふぉ",
    "fya": "ふゃ", "fyu": "ふゅ", "fyo": "ふょ",
    # ば行・ぱ行・ヴ
    "ba": "ば", "bi": "び", "bu": "ぶ", "be": "べ", "bo": "ぼ",
    "bya": "びゃ", "byi": "びぃ", "byu": "びゅ", "bye": "びぇ", "byo": "びょ",
    "pa": "ぱ", "pi": "ぴ", "pu": "ぷ", "pe": "ぺ", "po": "ぽ",
    "pya": "ぴゃ", "pyi": "ぴぃ", "pyu": "ぴゅ", "pye": "ぴぇ", "pyo": "ぴょ",
    "va": "ゔぁ", "vi": "ゔぃ", "vu": "ゔ", "ve": "ゔぇ", "vo": "ゔぉ",
    "vya": "ゔゃ", "vyu": "ゔゅ", "vyo": "ゔょ",
    # ま行
    "ma": "ま", "mi": "み", "mu": "む", "me": "め", "mo": "も",
    "mya": "みゃ", "myi": "みぃ", "myu": "みゅ", "mye": "みぇ", "myo": "みょ",
    # や行
    "ya": "や", "yu": "ゆ", "ye": "いぇ", "yo": "よ",
    # ら行
    "ra": "ら", "ri": "り", "ru": "る", "re": "れ", "ro": "ろ",
    "rya": "りゃ", "ryi": "りぃ", "ryu": "りゅ", "rye": "りぇ", "ryo": "りょ",
    # わ行
    "wa": "わ", "wi": "うぃ", "wu": "う", "we": "うぇ", "wo": "を",
    "wha": "うぁ", "whi": "うぃ", "whu": "う", "whe": "うぇ", "who": "うぉ",
    # ん
    "nn": "ん", "n'": "ん", "xn": "ん",
    # 小さい文字
    "la": "ぁ", "li": "ぃ", "lu": "ぅ", "le": "ぇ", "lo": "ぉ",
    "xa": "ぁ", "xi": "ぃ", "xu": "ぅ", "xe": "ぇ", "xo": "ぉ",
    "lya": "ゃ", "lyu": "ゅ", "lyo": "ょ", "xya": "ゃ", "xyu": "ゅ", "xyo": "ょ",
    "ltu": "っ", "xtu": "っ", "ltsu": "っ", "xtsu": "っ",
    "lwa": "ゎ", "xwa": "ゎ", "lka": "ゕ", "xka": "ゕ", "lke": "ゖ", "xke": "ゖ",
    # 長音
    "-": "ー",
}
_MAX_KEY = max(len(k) for k in _TABLE)
_VOWELS = set("aeiou")
_ALLOWED = re.compile(r"^[a-z\-' ]+$")


def to_hiragana(word: str) -> Optional[str]:
    """1語（空白を含まない）をひらがなにする。最後まで読めなければ None。"""
    out = []
    i, n = 0, len(word)
    while i < n:
        c = word[i]
        # 子音の重ね（kk, tt, pp …）は「っ」。n は「nn=ん」なので除く
        if i + 1 < n and c == word[i + 1] and c not in _VOWELS and c not in "n-'":
            out.append("っ")
            i += 1
            continue
        # 子音の前の n（例: "kanji" の n）と、語末の n は「ん」
        if c == "n" and (i + 1 == n or (word[i + 1] not in _VOWELS and word[i + 1] not in "yn'")):
            out.append("ん")
            i += 1
            continue
        for size in range(min(_MAX_KEY, n - i), 0, -1):
            kana = _TABLE.get(word[i:i + size])
            if kana is not None:
                out.append(kana)
                i += size
                break
        else:
            return None   # 読めない綴り（例: "bakk" の末尾、"printer" の "r"）
    return "".join(out)


def to_katakana(hira: str) -> str:
    return "".join(chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch for ch in hira)


def romaji_words(query: str) -> Optional[list]:
    """読み替えの対象になる検索語なら、各語の (元の綴り, ひらがな) の一覧を返す。対象外なら None。"""
    q = re.sub(r"\s+", " ", (query or "").strip().lower())
    if len(q.replace(" ", "")) < 3 or not _ALLOWED.match(q) or not re.search(r"[a-z]", q):
        return None
    pairs = []
    for w in q.split(" "):
        hira = to_hiragana(w)
        if not hira or not re.search(r"[ぁ-ゖ]", hira):
            return None
        pairs.append((w, hira))
    return pairs
