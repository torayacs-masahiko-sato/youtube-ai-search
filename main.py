"""
æœ€é©åŒ–ã•ã‚ŒãŸFastAPI ã‚µãƒãƒ¼ãƒˆæ¤œç´¢ã‚·ã‚¹ãƒ†ãƒ  (Render.comå¯¾å¿œç‰ˆ)
- èµ·å‹•æ™‚é–“å‰Šæ¸› (lazy loading)
- FAISS ã‚¤ãƒ³ãƒ‡ãƒƒã‚¯ã‚¹æœ€é©åŒ–
- æ—¢å­˜ã®é™çš„ãƒ•ã‚¡ã‚¤ãƒ«æ§‹æˆã¨ã®äº’æ›æ€§ç¶­æŒ
"""

from fastapi import FastAPI, Query, HTTPException, Depends, BackgroundTasks, UploadFile, File, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool   # boto3など処理が止まる関数を別スレッドで実行する
from fastapi.staticfiles import StaticFiles
import auth_utils as au  # 管理画面の多要素認証・パスワードハッシュ等（auth_utils.py）
from contextlib import asynccontextmanager
from functools import lru_cache

from sentence_transformers import SentenceTransformer
import faiss
import json
import os
import pathlib
import csv
import secrets
import hashlib
from datetime import datetime, timezone, timedelta
from datetime import date as _date   # 別名にして、既存コードやクエリ引数の名前とぶつからないようにする
import threading
import ipaddress   # 社内／社外の区別（IPアドレス範囲の判定）
import asyncio
import video_keywords   # 動画キーワードの自動生成（video_keywords.py参照）
import file_storage as fs   # 配布ファイルの保存先（Disk / Cloudflare R2）。file_storage.py参照
import geo_ip   # IPアドレス→国・都道府県（検索分析の「利用地域」用。geo_ip.py参照）
import ja_text  # 日本語解析（形態素解析）。未インストールでも起動できる作り（ja_text.py参照）
import romaji   # ローマ字→かなの読み替え（お客様向け検索。romaji.py参照）
import io
import time
from typing import List, Dict, Any, Optional
import re
import numpy as np
from collections import Counter
import unicodedata

# ============================================
# è¨­å®š
# ============================================

APP_TITLE = "ã‚µãƒãƒ¼ãƒˆæ¤œç´¢ï¼ˆå‹•ç”» + FAQï¼‰æœ€é©åŒ–ç‰ˆ"
DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL_NAME)

# --- 埋め込みモデルごとの前処理 ---
# multilingual-e5 系は「検索語の先頭に query: 」「文書の先頭に passage: 」を付ける前提で学習されているため、
# 付けないと精度が大きく落ちる。現行モデル(MiniLM)は付けない（＝従来と完全に同じ動き）。
# 他のモデルで必要な場合は環境変数 EMBEDDING_QUERY_PREFIX / EMBEDDING_PASSAGE_PREFIX で上書きできる。
_IS_E5 = "e5" in EMBEDDING_MODEL.lower().rsplit("/", 1)[-1]
QUERY_PREFIX = os.getenv("EMBEDDING_QUERY_PREFIX", "query: " if _IS_E5 else "")
PASSAGE_PREFIX = os.getenv("EMBEDDING_PASSAGE_PREFIX", "passage: " if _IS_E5 else "")

DEFAULT_TOP_K = 10
DEFAULT_PAGE_LIMIT = 10
MAX_PAGE_LIMIT = 50
DEFAULT_SIMILARITY_THRESHOLD = 0.3  # 類似度スコアのしきい値（0.0-1.0）
SEMANTIC_WEIGHT = 0.6  # セマンティック検索の重み（デフォルト: 60%）
TITLE_WEIGHT = 0.4     # タイトル一致の重み（デフォルト: 40%）

# FAQ検索: キーワード一致度がこの値以上であれば、セマンティックスコアが
# 閾値未満でも検索結果に含める（質問・回答・手順・キーワードへの直接一致を優先）
FAQ_KEYWORD_MATCH_MIN_SCORE = 0.3

# ログ閲覧のランキング（人気キーワード・クリックランキング）で取得する最大順位
RANKING_MAX = 100

# 動画検索: タイトル・説明文・キーワード・文字起こしに検索語がそのまま含まれる時の一致度
# （タイトル完全一致=1.0 と、語の一部だけの一致の間）
TEXT_EXACT_MATCH_SCORE = 0.7

# 動画transcriptのチャンク分割設定
# 使用モデル(paraphrase-multilingual-MiniLM-L12-v2)の最大シーケンス長は128トークン。
# 日本語は概ね1トークン=1〜1.5文字のため、安全マージンを見て1チャンクを180文字以内に収める。
# これによりtranscriptが長い動画でも全体を検索対象にできる（チャンク単位でベクトル化）。
VIDEO_CHUNK_MAX_CHARS = 180   # 1チャンクあたりの最大文字数
VIDEO_CHUNK_OVERLAP = 30      # チャンク間の重複文字数（文の境界をまたぐ内容の検索漏れを防ぐ）


BASE_DIR = pathlib.Path(__file__).parent

# Persistent Disk対応: 環境変数 DATA_DIR が設定されている場合はそちらを使用
# Render.comでは DATA_DIR=/data を環境変数に設定する
_DATA_DIR_ENV = os.getenv("DATA_DIR", "")
DATA_DIR = pathlib.Path(_DATA_DIR_ENV) if _DATA_DIR_ENV else BASE_DIR

# データファイルパス（Disk上に保持）
DATA_PATH        = DATA_DIR / "data.json"
SYNONYMS_PATH    = DATA_DIR / "synonyms.json"
FAQ_PATH         = DATA_DIR / "faq.json"
CONFIG_PATH      = DATA_DIR / "config.json"
USERS_PATH       = DATA_DIR / "users.json"
SEARCH_LOG_PATH  = DATA_DIR / "search_logs.csv"
API_KEYS_PATH    = DATA_DIR / "api_keys.json"      # 外部システム連携用APIキー
FAQ_HISTORY_PATH = DATA_DIR / "faq_history.json"   # FAQ変更履歴
SEARCH_EVENTS_PATH = DATA_DIR / "search_events.jsonl"  # 検索実行ログ（追記専用）
FEEDBACK_PATH = DATA_DIR / "feedback.jsonl"            # 「参考になった／ならなかった」の回答（追記専用）
INTERNAL_NETWORKS_PATH = DATA_DIR / "internal_networks.json"  # 社内ネットワークのIPアドレス範囲（管理画面から設定）
EVAL_CASES_PATH = DATA_DIR / "eval_cases.json"        # 精度計測: 手動で登録したテスト問題
EVAL_HISTORY_PATH = DATA_DIR / "eval_history.json"    # 精度計測: 計測結果の履歴

# アップロードファイルパス（Disk上に保持）
FILES_DIR        = DATA_DIR / "files"
FILES_MANUALS    = FILES_DIR / "manuals"
FILES_TOOLS      = FILES_DIR / "tools"
FILES_INSTALLERS = FILES_DIR / "installers"
FILES_OTHER      = FILES_DIR / "other"

# 動画embeddingキャッシュパス（Disk上に保持）
# data.jsonの内容が変わらない限り、起動のたびに重いembedding計算を
# 繰り返さずに済むよう、チャンクのベクトルをファイルとして保存しておく。
CACHE_DIR                  = DATA_DIR / "cache"
# モデルごとにキャッシュファイルを分ける（モデルを切り替えて戻した時に再計算不要にするため）。
# 現行モデルは従来どおりのファイル名（既存キャッシュをそのまま使う）。
_MODEL_SUFFIX = "" if EMBEDDING_MODEL == DEFAULT_MODEL_NAME else "__" + re.sub(r"[^A-Za-z0-9_.-]+", "_", EMBEDDING_MODEL)
VIDEO_EMBEDDINGS_CACHE_PATH = CACHE_DIR / f"video_embeddings{_MODEL_SUFFIX}.npy"
VIDEO_CHUNK_META_CACHE_PATH = CACHE_DIR / f"video_chunks_meta{_MODEL_SUFFIX}.json"
# 区切り（チャンク）ごとの計算結果キャッシュ。文章が同じ区切りは再計算しない。
# 動画を1本更新しても、変わった区切りだけを計算すれば済むようにするため。
VIDEO_CHUNK_VEC_CACHE_PATH = CACHE_DIR / f"video_chunk_vectors{_MODEL_SUFFIX}.npy"
VIDEO_CHUNK_KEY_CACHE_PATH = CACHE_DIR / f"video_chunk_keys{_MODEL_SUFFIX}.json"
# FAQごとの計算結果キャッシュ（内容が変わったFAQだけ計算し直すため）
FAQ_VEC_CACHE_PATH = CACHE_DIR / f"faq_vectors{_MODEL_SUFFIX}.npy"
FAQ_KEY_CACHE_PATH = CACHE_DIR / f"faq_keys{_MODEL_SUFFIX}.json"
# 埋め込み計算の設定
#  ENCODE_BATCH_SIZE: 一度に計算する件数。大きいほど速いがメモリを使う。e5系は長い文章(最大512トークン)を
#                     扱うため、64件まとめるとメモリが1GB以上一時的に増えることがあり、小さめにする。
#  ENCODE_CHECKPOINT: この件数ごとに途中経過を保存（再起動しても続きから再開できるように）。
ENCODE_BATCH_SIZE = int(os.getenv("ENCODE_BATCH_SIZE", "16"))
ENCODE_CHECKPOINT = int(os.getenv("ENCODE_CHECKPOINT", "256"))
# 動画検索で、準備（初回計算）が終わるまで待つ最大秒数。超えたら「準備中」として空の結果を返す。
VIDEO_PREPARE_WAIT_SECONDS = float(os.getenv("VIDEO_PREPARE_WAIT_SECONDS", "20"))

# 埋め込み計算の排他。検索用データの作り直し（別スレッド）とお客様の検索（本体）が同じモデルを
# 同時に使わないようにする。作り直しは小分け（ENCODE_BATCH_SIZE件ずつ）でロックを取るので、
# お客様の検索が待つのは長くても小分け1回分（数秒以内）で済む。
_encode_lock = threading.Lock()

# 検索語の意味の計算（AIモデル）の結果を、少しの間覚えて使い回す。
# なぜ: FAQ検索と動画検索は同じ検索語を同じ形で計算しているため、1回の検索でモデルが2回動いていた。
#       「次へ」でページを送る時も同じ計算をやり直していた。モデルの計算が検索でいちばん時間がかかる。
# 最大 QUERY_EMBED_CACHE_SIZE 件（1件 数KB）。モデルを入れ替えた時は別物として扱う。
from collections import OrderedDict
QUERY_EMBED_CACHE_SIZE = 512
_query_embed_cache: "OrderedDict[Any, np.ndarray]" = OrderedDict()

def encode_query(text: str) -> np.ndarray:
    """検索語1件を計算し、長さをそろえたベクトル（1×次元）を返す。同じ検索語は前回の結果を使う。"""
    key = (id(state.model), text)
    with _encode_lock:
        vec = _query_embed_cache.get(key)
        if vec is None:
            vec = state.model.encode([text], convert_to_numpy=True).astype(np.float32)
            faiss.normalize_L2(vec)
            _query_embed_cache[key] = vec
            if len(_query_embed_cache) > QUERY_EMBED_CACHE_SIZE:
                _query_embed_cache.popitem(last=False)
        else:
            _query_embed_cache.move_to_end(key)
        return vec.copy()   # 呼び出し側で書き換えても、覚えている値が変わらないように

# 静的ファイルパス（コードと同梱、デプロイ毎にリセットされる）
frontend_path = BASE_DIR / "frontend"
admin_path    = BASE_DIR / "admin_ui"

# ============================================
# ã‚°ãƒ­ãƒ¼ãƒãƒ«çŠ¶æ…‹ç®¡ç†
# ============================================

class AppState:
    """ã‚¢ãƒ—ãƒªã‚±ãƒ¼ã‚·ãƒ§ãƒ³çŠ¶æ…‹ã®ä¸€å…ƒç®¡ç†"""
    def __init__(self):
        # å‹•ç”»æ¤œç´¢ç”¨
        self.videos: List[Dict[str, Any]] = []
        self.text_corpus: List[str] = []
        self.synonyms: Dict[str, List[str]] = {}
        self.model: Optional[SentenceTransformer] = None
        self.video_index: Optional[faiss.Index] = None
        self.video_embeddings: Optional[np.ndarray] = None
        self.video_chunk_map: List[int] = []  # チャンクindex -> videosのインデックス（チャンク分割検索用）
        
        # FAQæ¤œç´¢ç”¨
        self.faq_data: Dict[str, Any] = {}
        self.faq_items_flat: List[Dict[str, Any]] = []
        self.faq_corpus: List[str] = []
        self.faq_index: Optional[faiss.Index] = None
        self.faq_embeddings: Optional[np.ndarray] = None
        
        # åˆæœŸåŒ–çŠ¶æ…‹
        self.video_loaded = False
        self.faq_loaded = False
        self.model_loaded = False
        self.model_load_seconds: Optional[float] = None
        # 動画データの再計算要求（インポート・削除・編集のたびにTrue）。計算中に要求が来ても取りこぼさないため
        self.video_dirty = False
        self.video_loading = False
        # 検索が使う動画データ一式（動画一覧・区切り→動画の対応・索引）を1つにまとめたもの。
        # 再計算中に別スレッドで差し替わっても、検索が「新旧が混ざった状態」を見ないようにするため
        self.video_snapshot = ([], [], None)
        self.video_progress: Dict[str, Any] = {}
        # FAQも動画と同じく「作り直し中は直前のデータで検索を続ける」ための状態
        self.faq_dirty = False
        self.faq_loading = False
        self.faq_snapshot = ([], None)   # (FAQ一覧, 索引) を1つにまとめたもの
        
    # ------------------------------------------------------------
    # 読み込み処理（モデル・動画・FAQ）
    # なぜ別スレッドか: モデルの読み込みや埋め込み計算は数十秒〜数分かかる（1CPU・モデル切替直後）。
    # 本体の処理（イベントループ）で実行すると、その間ヘルスチェックや他のお客様の検索まで止まるため、
    # 別スレッドで実行し、待っている検索は完了を待つだけにする。同時に2回読み込まないようロックする。
    # ロックはモデル・動画・FAQで別々にする（以前は共通だったため、動画の長い再計算中に
    # FAQの更新が順番待ちになり、FAQ検索が数十分止まることがあった）。
    # ------------------------------------------------------------
    _model_lock = threading.Lock()
    _video_lock = threading.RLock()
    _faq_lock = threading.RLock()

    def _load_model_sync(self):
        with self._model_lock:
            if not self.model_loaded:
                t0 = time.time()
                print(f"🔄 Loading model: {EMBEDDING_MODEL} (query prefix={QUERY_PREFIX!r}, passage prefix={PASSAGE_PREFIX!r})")
                self.model = SentenceTransformer(EMBEDDING_MODEL)
                self.model_loaded = True
                self.model_load_seconds = round(time.time() - t0, 1)
                print(f"✅ Model loaded ({self.model_load_seconds}s)")

    async def ensure_model_loaded(self):
        if not self.model_loaded:
            await asyncio.to_thread(self._load_model_sync)

    def _load_video_sync(self):
        with self._video_lock:
            self._load_video_locked()

    async def ensure_video_loaded(self):
        if not self.video_loaded:
            await asyncio.to_thread(self._load_video_sync)

    def _load_faq_sync(self):
        with self._faq_lock:
            self._load_faq_locked()

    async def ensure_faq_loaded(self):
        if not self.faq_loaded:
            await asyncio.to_thread(self._load_faq_sync)

    def _load_video_locked(self):
        """動画データの読み込みと検索用データの作成 ※ロック取得済みで呼ぶこと

        ・区切りごとの計算結果をキャッシュし、文章が変わった区切りだけを計算する
        ・計算の途中経過も保存するので、再起動しても続きから再開できる
        ・計算中も、検索は直前のデータ（video_snapshot）で続けられる。完成したら一度に差し替える
        ・計算中に新しい変更が入った場合（video_dirty）は、終わった後にもう一度作り直す
        """
        if self.video_loaded and not self.video_dirty:
            return
        self._load_model_sync()
        self.video_loading = True
        try:
            while True:
                self.video_dirty = False
                self._build_video_index()
                if not self.video_dirty:
                    break
                print("🔁 Video data changed during rebuild; rebuilding again with the latest data")
        finally:
            self.video_loading = False

    def _build_video_index(self):
        t0 = time.time()
        print("🔄 Loading video data...")
        videos = []
        if DATA_PATH.exists():
            with open(DATA_PATH, "r", encoding="utf-8") as f:
                videos = json.load(f)
        if SYNONYMS_PATH.exists():
            try:
                with open(SYNONYMS_PATH, "r", encoding="utf-8") as f:
                    self.synonyms = json.load(f)
            except Exception as e:
                print(f"⚠️ Failed to read synonyms (keeping previous): {e}")

        # ------------------------------------------------------------
        # コーパス構築（チャンク分割対応）
        # transcriptが長い動画でも全体を検索対象にするため、タイトル+説明文+transcriptチャンクの単位で
        # 複数ベクトルを生成する。同じ動画の複数チャンクは chunk_map で動画インデックスに紐付け、
        # 検索時にスコアを集約する。
        # ------------------------------------------------------------
        corpus: List[str] = []
        chunk_map: List[int] = []
        for v_idx, v in enumerate(videos):
            title = v.get("title", "") or ""
            description = v.get("description", "") or ""
            transcript = v.get("transcript", "") or ""
            base = f"{title} {description}".strip()
            if transcript:
                text_chunks = chunk_text(transcript) or [""]
                for tc in text_chunks:
                    corpus.append(normalize_text(f"{base} {tc}".strip()))
                    chunk_map.append(v_idx)
            else:
                corpus.append(normalize_text(base))
                chunk_map.append(v_idx)

        embeddings = self._encode_with_chunk_cache(corpus) if corpus else None
        # 動画は全チャンクを正確に比べる索引（IndexFlatIP）にする。
        # 1000チャンクを超えると使っていた近似索引（IVF）は全体の約1割しか調べず、
        # タイトルやキーワードが一致する動画でも候補に入らないことがあったため。
        # 1万チャンク程度なら全件比較でも数ミリ秒で終わる。
        if embeddings is not None and len(embeddings) > 0:
            index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(embeddings)
        else:
            index = None

        # まとめて差し替え（検索は video_snapshot を1回読むだけなので、新旧が混ざらない）
        self.video_snapshot = (videos, chunk_map, index)
        self.videos = videos
        start_romaji_corpus_build()   # ローマ字読み替え用の下準備を、検索の前に済ませておく
        self.text_corpus = corpus
        self.video_chunk_map = chunk_map
        self.video_embeddings = embeddings
        self.video_index = index
        self.video_loaded = True
        print(f"✅ Video data loaded: {len(videos)} videos, {len(corpus)} chunks ({time.time() - t0:.1f}s)")

    # ---------------- 区切りごとの計算結果キャッシュ ----------------
    def _chunk_key(self, text: str) -> str:
        return hashlib.sha1((PASSAGE_PREFIX + "\x1f" + text).encode("utf-8")).hexdigest()

    def _load_chunk_cache(self) -> Dict[str, np.ndarray]:
        cache: Dict[str, np.ndarray] = {}
        try:
            if VIDEO_CHUNK_VEC_CACHE_PATH.exists() and VIDEO_CHUNK_KEY_CACHE_PATH.exists():
                with open(VIDEO_CHUNK_KEY_CACHE_PATH, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                vecs = np.load(VIDEO_CHUNK_VEC_CACHE_PATH)
                keys = meta.get("keys", [])
                if meta.get("model") == EMBEDDING_MODEL and len(keys) == len(vecs):
                    cache = {k: vecs[i] for i, k in enumerate(keys)}
                else:
                    print("♻️ Chunk cache ignored (model changed or file mismatch)")
        except Exception as e:
            print(f"⚠️ Failed to read chunk cache (will recompute): {e}")
            cache = {}
        # 旧形式のキャッシュ（data.json全体で1つ）があれば取り込む。今回の更新で全件の再計算が起きないように
        if VIDEO_EMBEDDINGS_CACHE_PATH.exists() and VIDEO_CHUNK_META_CACHE_PATH.exists():
            try:
                with open(VIDEO_CHUNK_META_CACHE_PATH, "r", encoding="utf-8") as f:
                    old = json.load(f)
                if (old.get("model") == EMBEDDING_MODEL and old.get("passage_prefix", "") == PASSAGE_PREFIX):
                    old_vecs = np.load(VIDEO_EMBEDDINGS_CACHE_PATH)
                    old_corpus = old.get("text_corpus", [])
                    if len(old_corpus) == len(old_vecs):
                        n = 0
                        for t, vec in zip(old_corpus, old_vecs):
                            k = self._chunk_key(t)
                            if k not in cache:
                                cache[k] = vec
                                n += 1
                        if n:
                            print(f"📦 Imported {n} vectors from legacy video cache")
            except Exception as e:
                print(f"⚠️ Failed to import legacy video cache: {e}")
        return cache

    def _save_chunk_cache(self, cache: Dict[str, np.ndarray], keep: Optional[set] = None) -> None:
        """キャッシュを保存（一時ファイルに書いてから置き換えるので、途中で落ちても壊れない）"""
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            keys = [k for k in cache if keep is None or k in keep]
            if not keys:
                return
            vecs = np.stack([cache[k] for k in keys]).astype("float32")
            tmp_v = VIDEO_CHUNK_VEC_CACHE_PATH.with_suffix(".tmp.npy")
            tmp_k = VIDEO_CHUNK_KEY_CACHE_PATH.with_suffix(".tmp.json")
            np.save(tmp_v, vecs)
            with open(tmp_k, "w", encoding="utf-8") as f:
                json.dump({"model": EMBEDDING_MODEL, "passage_prefix": PASSAGE_PREFIX, "keys": keys,
                           "updated_at": datetime.now(timezone.utc).isoformat()}, f)
            # ベクトル→キーの順に置き換え。間で落ちても件数不一致として読み捨てられ、再計算になるだけ
            os.replace(tmp_v, VIDEO_CHUNK_VEC_CACHE_PATH)
            os.replace(tmp_k, VIDEO_CHUNK_KEY_CACHE_PATH)
        except Exception as e:
            print(f"⚠️ Failed to save chunk cache: {e}")

    def _encode_with_chunk_cache(self, corpus: List[str]) -> np.ndarray:
        cache = self._load_chunk_cache()
        keys = [self._chunk_key(t) for t in corpus]
        missing: Dict[str, str] = {}
        for k, t in zip(keys, corpus):
            if k not in cache and k not in missing:
                missing[k] = t
        total = len(missing)
        print(f"🧮 Video chunks: {len(corpus)} total, {sum(1 for k in keys if k in cache)} from cache, {total} unique to compute")
        if total:
            items = sorted(missing.items(), key=lambda kv: len(kv[1]))
            done = 0
            t0 = time.time()
            for start in range(0, total, ENCODE_CHECKPOINT):
                block = items[start:start + ENCODE_CHECKPOINT]
                vecs = encode_passages([t for _, t in block])
                faiss.normalize_L2(vecs)
                for (k, _), vec in zip(block, vecs):
                    cache[k] = vec
                done += len(block)
                elapsed = time.time() - t0
                eta = elapsed / done * (total - done)
                self.video_progress = {"done": done, "total": total, "eta_seconds": round(eta)}
                print(f"   … {done}/{total} chunks computed ({elapsed:.0f}s elapsed, ~{eta:.0f}s left)")
                self._save_chunk_cache(cache)          # 途中経過の保存（再起動しても続きから）
        # 今のデータに無い区切りは削除して保存（ファイルが際限なく大きくならないように）
        self._save_chunk_cache(cache, keep=set(keys))
        self.video_progress = {}
        return np.stack([cache[k] for k in keys]).astype("float32")

    def _load_faq_locked(self):
        """FAQの読み込みと検索用データの作成 ※ロック取得済みで呼ぶこと
        ・FAQごとの計算結果をキャッシュし、内容が変わったFAQだけを計算する
        ・作り直しの間も、検索は直前のデータ（faq_snapshot）で続ける。完成したら一度に差し替える
        ・作り直し中に新しい変更が入った場合（faq_dirty）は、終わった後にもう一度作り直す
        """
        if self.faq_loaded and not self.faq_dirty:
            return
        self._load_model_sync()
        self.faq_loading = True
        try:
            while True:
                self.faq_dirty = False
                self._build_faq_index()
                if not self.faq_dirty:
                    break
                print("🔁 FAQ data changed during rebuild; rebuilding again with the latest data")
        finally:
            self.faq_loading = False

    def _build_faq_index(self):
        t0 = time.time()
        faq_data: Dict[str, Any] = {}
        items: List[Dict[str, Any]] = []
        corpus: List[str] = []
        print("ðŸ”„ Loading FAQ data...")
        
        if FAQ_PATH.exists():
            print(f"✅ FAQ file found: {FAQ_PATH}")
            try:
                # UTF-8で読み込み試行
                with open(FAQ_PATH, "r", encoding="utf-8") as f:
                    faq_data = json.load(f)
                print(f"✅ FAQ file loaded (UTF-8), keys: {list(faq_data.keys())}")
            except UnicodeDecodeError:
                # UTF-8で失敗した場合、Shift-JIS (cp932) を試行
                print(f"⚠️ UTF-8 decode failed, trying cp932...")
                try:
                    with open(FAQ_PATH, "r", encoding="cp932") as f:
                        faq_data = json.load(f)
                    print(f"✅ FAQ file loaded (cp932), keys: {list(faq_data.keys())}")
                except Exception as e:
                    print(f"❌ Failed to load FAQ file with cp932: {e}")
                    faq_data = {}
            except Exception as e:
                print(f"❌ Failed to load FAQ file: {e}")
                faq_data = {}
        else:
            print(f"❌ FAQ file not found: {FAQ_PATH}")
            print(f"   BASE_DIR: {BASE_DIR}")
            faq_data = {}
        
        # FAQを1件ずつの一覧にする（ファイル形式の違いを吸収）
        items = flatten_faq_data(faq_data)

        # コーパス構築（question / utterances / steps / answer / keywords / note を統合）
        # FAQ items合計のログ出力
        print(f"📊 Total FAQ items loaded: {len(items)}")
        
        corpus = []
        for item in items:
            text_parts = [
                item.get("question", ""),
                " ".join(item.get("utterances", [])),
                " ".join(item.get("steps", [])),
                item.get("answer", ""),          # steps正規化されなかった場合の回答本文も対象に
                " ".join(item.get("keywords", [])),
                " ".join(item.get("tags", [])),  # tags も検索対象に
                item.get("note", ""),            # ヒント・補足情報も検索対象に
                item.get("intent", ""),
                item.get("category", ""),
                item.get("legacy_category", ""),  # ID一括変換の前のカテゴリ（例「グレーディング」）も検索対象に残す
            ]
            combined = " ".join(filter(None, text_parts))
            corpus.append(normalize_text(combined))
        
        embeddings = self._faq_encode_with_cache(corpus) if corpus else None
        index = build_optimized_index(embeddings) if embeddings is not None and len(embeddings) > 0 else None

        # まとめて差し替え
        self.faq_snapshot = (items, index)
        start_romaji_corpus_build()   # ローマ字読み替え用の下準備を、検索の前に済ませておく
        self.faq_corpus = corpus
        self.faq_embeddings = embeddings
        self.faq_index = index
        if not self.faq_loaded:
            # 起動時の初回だけ、管理画面用のデータもここで設定する。
            # 2回目以降は、管理画面の保存処理が即座に更新している（_save_faq_file）ので上書きしない
            # （作り直しの途中で行われた保存を、古い内容で戻してしまわないため）
            self.faq_data = faq_data
            self.faq_items_flat = items
        self.faq_loaded = True
        print(f"✅ FAQ data loaded: {len(items)} items ({time.time() - t0:.1f}s)")

    def _faq_encode_with_cache(self, corpus: List[str]) -> np.ndarray:
        """FAQの埋め込み計算。前回と文章が同じFAQは保存済みの結果を使う"""
        cache: Dict[str, np.ndarray] = {}
        try:
            if FAQ_VEC_CACHE_PATH.exists() and FAQ_KEY_CACHE_PATH.exists():
                with open(FAQ_KEY_CACHE_PATH, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                vecs = np.load(FAQ_VEC_CACHE_PATH)
                if meta.get("model") == EMBEDDING_MODEL and len(meta.get("keys", [])) == len(vecs):
                    cache = {k: vecs[n] for n, k in enumerate(meta["keys"])}
        except Exception as e:
            print(f"⚠️ Failed to read FAQ cache (will recompute): {e}")
            cache = {}
        keys = [self._chunk_key(t) for t in corpus]
        missing = {}
        for k, t in zip(keys, corpus):
            if k not in cache and k not in missing:
                missing[k] = t
        print(f"🧮 FAQ items: {len(corpus)} total, {sum(1 for k in keys if k in cache)} from cache, {len(missing)} to compute")
        if missing:
            todo = list(missing.items())
            vecs = encode_passages([t for _, t in todo])
            faiss.normalize_L2(vecs)
            for (k, _), vec in zip(todo, vecs):
                cache[k] = vec
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                keep = list(dict.fromkeys(keys))
                tmp_v = FAQ_VEC_CACHE_PATH.with_suffix(".tmp.npy")
                tmp_k = FAQ_KEY_CACHE_PATH.with_suffix(".tmp.json")
                np.save(tmp_v, np.stack([cache[k] for k in keep]).astype("float32"))
                with open(tmp_k, "w", encoding="utf-8") as f:
                    json.dump({"model": EMBEDDING_MODEL, "passage_prefix": PASSAGE_PREFIX, "keys": keep}, f)
                os.replace(tmp_v, FAQ_VEC_CACHE_PATH)
                os.replace(tmp_k, FAQ_KEY_CACHE_PATH)
            except Exception as e:
                print(f"⚠️ Failed to save FAQ cache: {e}")
        return np.stack([cache[k] for k in keys]).astype("float32")

state = AppState()

# ============================================
# ãƒ¦ãƒ¼ãƒ†ã‚£ãƒªãƒ†ã‚£é–¢æ•°
# ============================================

def flatten_faq_data(faq_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """faq.json の中身を、FAQ1件ずつの一覧（項目名をそろえたもの）にする。
    対応形式:
      A) {"faqs": [...], "meta": {...}}   ← faqs配列
      B) {"カテゴリ名": [...], ...}        ← カテゴリごとの辞書
    検索用データの作成と、管理画面の保存直後の一覧更新の両方で使う。"""
    items: List[Dict[str, Any]] = []
    if not isinstance(faq_data, dict):
        return items
    if "faqs" in faq_data and isinstance(faq_data["faqs"], list):
        for item in faq_data["faqs"]:
            if isinstance(item, dict):
                # フィールド正規化: faq_id → id, answer_steps → steps
                normalized_item = item.copy()
                if "faq_id" in normalized_item and "id" not in normalized_item:
                    normalized_item["id"] = normalized_item.pop("faq_id")
                if "answer_steps" in normalized_item and "steps" not in normalized_item:
                    normalized_item["steps"] = normalized_item.pop("answer_steps")
                # 不要なフィールドを削除
                for field in ["manual_ref", "confidence", "support_based"]:
                    if field in normalized_item:
                        del normalized_item[field]
                # utterances がない場合は question で代用
                if "utterances" not in normalized_item and "question" in normalized_item:
                    normalized_item["utterances"] = [normalized_item["question"]]
                items.append(normalized_item)
    else:
        for category_key, cat_items in faq_data.items():
            if isinstance(cat_items, list):
                for item in cat_items:
                    if isinstance(item, dict):
                        if "category" not in item:
                            item["category"] = category_key
                        items.append(item)
    return items


def save_faq_file(data: Dict[str, Any]) -> None:
    """faq.json を保存し、管理画面用のFAQ一覧をすぐに更新する。
    ・一時ファイルに書いてから置き換えるので、検索用データの作り直し（別スレッド）が
      書きかけのファイルを読むことがない
    ・検索用データの作り直しは、この後 reload_faq_data() で行う（その間も検索は直前のデータで動く）"""
    tmp = FAQ_PATH.with_suffix(FAQ_PATH.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, FAQ_PATH)
    state.faq_data = data
    state.faq_items_flat = flatten_faq_data(data)


def encode_passages(texts: List[str]) -> np.ndarray:
    """文書側（動画の区切り・FAQ）の埋め込み計算。小分けにしてロックを取り、検索を長く待たせない。
    e5系の場合は先頭に "passage: " を付ける（PASSAGE_PREFIX）。"""
    out = []
    for i in range(0, len(texts), ENCODE_BATCH_SIZE):
        batch = [PASSAGE_PREFIX + t for t in texts[i:i + ENCODE_BATCH_SIZE]]
        with _encode_lock:
            out.append(state.model.encode(batch, show_progress_bar=False, convert_to_numpy=True,
                                          batch_size=ENCODE_BATCH_SIZE))
    return np.vstack(out).astype("float32") if out else np.zeros((0, 1), dtype="float32")


@lru_cache(maxsize=1000)
def normalize_text(text: str) -> str:
    """ãƒ†ã‚­ã‚¹ãƒˆæ­£è¦åŒ–ï¼ˆã‚­ãƒ£ãƒƒã‚·ãƒ¥ä»˜ãï¼‰"""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def chunk_text(text: str, max_chars: int = VIDEO_CHUNK_MAX_CHARS, overlap: int = VIDEO_CHUNK_OVERLAP) -> List[str]:
    """
    長いテキスト（動画のtranscript等）を、モデルの最大トークン長に収まる
    サイズのチャンクに分割する。

    句点（。！？）を優先した自然な区切りで分割し、1文がmax_charsを超える
    場合は文字数で強制分割する。チャンク間にoverlap文字分の重複を持たせ、
    文の境界をまたぐ内容が検索から漏れるのを防ぐ。

    Args:
        text: 分割対象のテキスト
        max_chars: 1チャンクあたりの最大文字数
        overlap: チャンク間の重複文字数

    Returns:
        チャンク文字列のリスト（textが空ならば空リスト）
    """
    if not text:
        return []
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    # 句点等で分割（区切り文字自体は各文の末尾に残す）
    sentences = re.split(r'(?<=[。！？\n])', text)
    sentences = [s for s in sentences if s.strip()]
    if not sentences:
        sentences = [text]

    chunks = []
    current = ""

    for sent in sentences:
        # 1文自体がmax_charsを超える場合は文字数で強制分割
        while len(sent) > max_chars:
            if current:
                chunks.append(current)
                current = current[-overlap:] if len(current) > overlap else ""
            chunks.append(sent[:max_chars])
            sent = sent[max(max_chars - overlap, 1):]

        if len(current) + len(sent) <= max_chars:
            current += sent
        else:
            if current:
                chunks.append(current)
                current = current[-overlap:] if len(current) > overlap else ""
            current += sent

    if current.strip():
        chunks.append(current)

    return chunks if chunks else [text[:max_chars]]

def _compute_file_hash(file_path: pathlib.Path) -> str:
    """
    ファイルの内容からSHA-256ハッシュ値を計算する。
    embeddingキャッシュがdata.jsonの内容と一致しているかを判定するために使う。
    """
    if not file_path.exists():
        return ""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()



def expand_with_synonyms(query: str, synonyms: Dict[str, Any], language: str = "ja") -> str:
    """
    同義語展開（言語別対応）
    
    Args:
        query: 検索クエリ
        synonyms: 言語別同義語辞書 {"ja": {...}, "en": {...}}
        language: 言語コード（"ja", "en"）
    
    Returns:
        展開されたクエリ
    """
    expanded_terms = [query]
    
    # 言語別の同義語辞書を取得
    lang_synonyms = synonyms.get(language, {}) if isinstance(synonyms, dict) else {}
    
    # 同義語展開（両方向）
    #  ・検索語に「登録語」が含まれる → その同義語を追加（例: プリンタ → プリンター）
    #  ・検索語に「同義語」が含まれる → 登録語を追加（例: プリンター → プリンタ）
    # 以前はお客様画面(JavaScript)でも同じ展開をしていたが、辞書の読み込みに失敗していたため、
    # サーバー側に一本化した。展開後の文字列は「意味検索」にだけ使い、
    # キーワード一致・完全一致の判定には元の検索語を使う（同義語が混ざると完全一致が効かなくなるため）。
    q_lower = query.lower()
    for term, syns in lang_synonyms.items():
        if not isinstance(syns, list):
            continue
        if term and term.lower() in q_lower:
            for s_ in syns:
                if s_ and s_ not in expanded_terms:
                    expanded_terms.append(s_)
        for s_ in syns:
            if s_ and s_.lower() in q_lower and term not in expanded_terms:
                expanded_terms.append(term)
    
    return " ".join(expanded_terms)

def _char_bigrams(text: str) -> list:
    """文字bi-gram（2文字の連続組）のリストを生成する。
    日本語は分かち書きされないため、単語分割の代わりに
    文字N-gramで部分一致度を評価するのに用いる。"""
    if len(text) < 2:
        return [text] if text else []
    return [text[i:i+2] for i in range(len(text) - 1)]


def title_match_score(query: str, title: str) -> float:
    """
    タイトルへのキーワード一致度を計算（0.0～1.0）

    日本語クエリはスペース区切りなしで入力されることが多いため、
    単語分割（str.split）だけでは複合語（例:「パスワード変更方法」）が
    一致していても正しく評価できない。
    そのため、以下の2種類のスコアのうち高い方を採用する:
      1) スペース区切りの単語一致率（分かち書き入力・英語クエリ向け）
      2) 文字bi-gramの一致率（日本語の複合語向け）

    Args:
        query: 検索クエリ
        title: 動画タイトル / FAQ質問文

    Returns:
        一致度スコア（0.0～1.0）
    """
    if not query or not title:
        return 0.0

    query_norm = normalize_text(query)
    title_norm = normalize_text(title)

    if not query_norm:
        return 0.0

    # クエリ全体がタイトルにそのまま含まれる場合は満点
    if query_norm in title_norm:
        return 1.0

    # 1) スペース区切りの単語一致率
    query_words = query_norm.split()
    if len(query_words) > 1:
        matched_words = sum(1 for w in query_words if w and w in title_norm)
        word_score = matched_words / len(query_words)
    else:
        word_score = 0.0

    # 2) 文字bi-gramの一致率（日本語の複合語に対応）
    bigrams = _char_bigrams(query_norm.replace(' ', ''))
    if bigrams:
        matched_bigrams = sum(1 for bg in bigrams if bg in title_norm)
        bigram_score = matched_bigrams / len(bigrams)
    else:
        bigram_score = 0.0

    return max(word_score, bigram_score)
def semantic_for_ranking(semantic_score: float, config: Dict[str, Any]) -> float:
    """並び順の計算に使う「意味の近さ」。
    semantic_normalize が有効なときは、しきい値〜1.0 の範囲を 0〜1 に引き伸ばす。
    なぜ必要か: e5系のモデルは点数が 0.8〜0.9 のような狭い範囲に固まるため、そのまま
    「意味×0.6＋キーワード×0.4」で合算すると意味の差がほとんど順位に効かず、実質キーワードだけで
    並んでしまう。引き伸ばすことで、意味の近さの差がきちんと順位に反映される。
    しきい値（表示する/しないの判定）は従来どおり元の点数で行う。"""
    if not config.get("semantic_normalize", False):
        return semantic_score
    th = float(config.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD))
    if th >= 0.999:
        return semantic_score
    return max(0.0, min(1.0, (semantic_score - th) / (1.0 - th)))


def keyword_match_score(query: str, text: str, use_ja: bool = False) -> float:
    """キーワード一致度（0.0〜1.0）。
    use_ja=False: 従来の title_match_score と完全に同じ。
    use_ja=True : 日本語解析（単語単位の一致率）を主に、文字bi-gramを補助に使う。
                  例「プリンタ 印刷できない」→ 語「プリンター」「印刷」がいくつ含まれるか。
                  bi-gramだけだと「印刷」と無関係な「刷で」等の一致でも点が入るため、それを抑える。"""
    base = title_match_score(query, text)
    if not use_ja or base >= 1.0 or not query or not text:
        return base
    cov = ja_text.token_coverage(query, text)
    if cov is None:          # 内容語が取れない・解析不可 → 従来どおり
        return base
    q = normalize_text(query)
    t = normalize_text(text)
    words = q.split()
    word_score = (sum(1 for w in words if w and w in t) / len(words)) if len(words) > 1 else 0.0
    bigrams = _char_bigrams(q.replace(" ", ""))
    bigram_score = (sum(1 for bg in bigrams if bg in t) / len(bigrams)) if bigrams else 0.0
    return max(word_score, 0.7 * cov + 0.3 * bigram_score)


def faq_keyword_match_score(query: str, item: Dict[str, Any], use_ja: bool = False) -> float:
    """
    FAQ項目全体（質問・回答・手順・キーワード・タグ・補足）に対する
    クエリの一致度を計算する。

    embeddingによる意味検索だけでは、専門用語やキーワードの
    完全一致・部分一致を拾いきれないことがあるため、
    質問文だけでなく回答・手順・キーワード等も含めた全文をtitle_match_scoreと
    同じロジック（単語一致 / 文字bi-gram一致の複合判定）で評価する。

    Args:
        query: 検索クエリ
        item: FAQ項目（question/answer/steps/keywords/tags/noteを含む辞書）

    Returns:
        一致度スコア（0.0～1.0）
    """
    search_text_parts = [
        item.get("question", "") or "",
        item.get("answer", "") or "",
        " ".join(item.get("steps", []) or []),
        " ".join(item.get("utterances", []) or []),
        " ".join(item.get("keywords", []) or []),
        " ".join(item.get("tags", []) or []),
        item.get("note", "") or "",
    ]
    combined_text = " ".join(filter(None, search_text_parts))
    return keyword_match_score(query, combined_text, use_ja)




def build_optimized_index(embeddings: np.ndarray) -> faiss.Index:
    """æœ€é©åŒ–ã•ã‚ŒãŸFAISSã‚¤ãƒ³ãƒ‡ãƒƒã‚¯ã‚¹æ§‹ç¯‰"""
    n, dim = embeddings.shape
    
    if n <= 1000:
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
    else:
        nlist = min(100, n // 10)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
        index.add(embeddings)
        index.nprobe = 10
    
    return index

def parse_logs() -> List[Dict[str, Any]]:
    """
    ログパース（管理画面用）
    CSVフォーマット: timestamp, type, query, result_id
    ヘッダー行は自動スキップ
    """
    if not SEARCH_LOG_PATH.exists():
        print(f"⚠️ Log file not found: {SEARCH_LOG_PATH}")
        return []

    rows = []
    skipped = 0
    try:
        with open(SEARCH_LOG_PATH, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                # ヘッダー行スキップ
                if i == 0 and len(row) >= 1 and row[0].strip().lower() == "timestamp":
                    continue
                if len(row) < 1:
                    continue
                try:
                    timestamp_str = row[0].strip()
                    result_type   = row[1].strip() if len(row) > 1 else ""
                    query         = row[2].strip() if len(row) > 2 else ""
                    result_id     = row[3].strip() if len(row) > 3 else ""

                    if not timestamp_str:
                        skipped += 1
                        continue

                    dt = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
                    rows.append({
                        "dt":          dt,
                        "result_type": result_type,
                        "query":       query,
                        "result_id":   result_id,
                    })
                except Exception:
                    skipped += 1
    except Exception as e:
        print(f"❌ Failed to parse logs: {e}")
        return []

    print(f"📊 Logs parsed: {len(rows)} rows, {skipped} skipped")
    return rows


# ============================================
# èªè¨¼
# ============================================

def _client_ip(request: Request) -> str:
    return (request.client.host if request.client else "unknown")

def verify_admin(authorization: Optional[str] = Header(None)) -> str:
    """
    管理者認証（ログイン済みトークン方式）。
    ログイン（パスワード＋認証アプリのコード）に成功すると発行されるトークンを
    「Authorization: Bearer <token>」で受け取り、ユーザー名を返す。
    パスワード変更・MFAリセットが行われたユーザーの古いトークンは無効になる（token_epoch照合）。
    """
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Login required",
                            headers={"WWW-Authenticate": "Bearer"})
    payload = au.parse_token(authorization[7:].strip(), "session")
    if not payload:
        raise HTTPException(status_code=401, detail="Session expired or invalid",
                            headers={"WWW-Authenticate": "Bearer"})
    user = au.find_user(au.load_users(), payload.get("u", ""))
    if not user or user.get("token_epoch", 1) != payload.get("e"):
        raise HTTPException(status_code=401, detail="Session expired or invalid",
                            headers={"WWW-Authenticate": "Bearer"})
    return user["username"]

# ============================================
# 外部システム連携API - 認証（APIキー方式）
# ============================================
# 管理画面はBasic認証(verify_admin)のまま、
# 外部システムからのアクセスはAPIキー(X-API-Keyヘッダー)で認証する。
# api_keys.json 形式:
#   {"keys": [{"key": "...", "name": "システム名", "enabled": true, "created_at": "..."}]}

def load_api_keys() -> list:
    """api_keys.jsonからキー一覧を読み込む。失敗時は空リスト。"""
    try:
        if not API_KEYS_PATH.exists():
            return []
        with open(API_KEYS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("keys", [])
    except Exception as e:
        print(f"❌ Failed to load api_keys.json: {e}")
        return []

def save_api_keys(keys: list):
    with open(API_KEYS_PATH, "w", encoding="utf-8") as f:
        json.dump({"keys": keys}, f, ensure_ascii=False, indent=2)

def verify_api_key(x_api_key: Optional[str] = Header(None, alias="X-API-Key")) -> str:
    """
    外部システム向けAPI(/api/v1/*)の認証。
    有効なAPIキーが一致した場合、そのキーのname（呼び出し元システム名）を返す。
    """
    if not x_api_key:
        raise HTTPException(status_code=401, detail="X-API-Key header is required")

    for entry in load_api_keys():
        if entry.get("key") == x_api_key:
            if not entry.get("enabled", True):
                raise HTTPException(status_code=403, detail="This API key has been disabled")
            return entry.get("name", "unknown")

    raise HTTPException(status_code=401, detail="Invalid API key")

# ============================================
# 外部システム連携API - FAQ変更履歴
# ============================================

def record_faq_history(faq_id: str, action: str, changed_by: str, before, after):
    """
    FAQの作成・更新・削除を履歴として記録する。
    更新時は差分がある項目のみを保存する。
    """
    try:
        if FAQ_HISTORY_PATH.exists():
            with open(FAQ_HISTORY_PATH, "r", encoding="utf-8") as f:
                history_data = json.load(f)
        else:
            history_data = {"history": []}

        changes = {}
        if action == "update" and before and after:
            keys = set(before.keys()) | set(after.keys())
            for k in keys:
                old_v, new_v = before.get(k), after.get(k)
                if old_v != new_v:
                    changes[k] = {"before": old_v, "after": new_v}
        elif action == "create":
            changes = after or {}
        elif action == "delete":
            changes = before or {}

        entry = {
            "faq_id": faq_id,
            "action": action,           # create / update / delete
            "changed_by": changed_by,   # admin または APIキーのname
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "changes": changes,
        }
        history_data.setdefault("history", []).append(entry)

        with open(FAQ_HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(history_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"⚠️ Failed to record FAQ history: {e}")

def get_faq_history(faq_id: str = None) -> list:
    """FAQ履歴を取得する。faq_id指定時はそのFAQのみに絞り込む。"""
    try:
        if not FAQ_HISTORY_PATH.exists():
            return []
        with open(FAQ_HISTORY_PATH, "r", encoding="utf-8") as f:
            history_data = json.load(f)
        rows = history_data.get("history", [])
        if faq_id:
            rows = [r for r in rows if r.get("faq_id") == faq_id]
        return rows
    except Exception as e:
        print(f"❌ Failed to load faq_history.json: {e}")
        return []


# ============================================
# Lifespanç®¡ç†
# ============================================

# ============================================
# 起動時の初期化処理
# ============================================

def initialize_files():
    """必要なファイルを初期化（Persistent Disk対応）"""
    try:
        # Persistent Disk上のディレクトリを作成
        for d in [DATA_DIR, FILES_DIR, FILES_MANUALS, FILES_TOOLS, FILES_INSTALLERS, FILES_OTHER, CACHE_DIR]:
            if not d.exists():
                d.mkdir(parents=True, exist_ok=True)
                print(f"📁 Created directory: {d}")
        
        print(f"📂 Data directory: {DATA_DIR}")
        print(f"📂 Files directory: {FILES_DIR}")

        # ------------------------------------------------------------
        # Persistent Disk導入時の既存データ移行
        # DATA_DIR がソースコードと異なる場合（Disk使用時）、
        # ソースコードに同梱されている既存のデータファイルが存在し、
        # かつ Disk側にまだファイルが無い場合は、初回のみコピーする。
        # これにより、Disk導入前に蓄積していたデータが失われない。
        # ------------------------------------------------------------
        if DATA_DIR != BASE_DIR:
            migration_targets = [
                ("data.json",      BASE_DIR / "data.json",      DATA_PATH),
                ("faq.json",       BASE_DIR / "faq.json",       FAQ_PATH),
                ("synonyms.json",  BASE_DIR / "synonyms.json",  SYNONYMS_PATH),
                ("config.json",    BASE_DIR / "config.json",    CONFIG_PATH),
                ("users.json",     BASE_DIR / "users.json",     USERS_PATH),
                ("search_logs.csv", BASE_DIR / "search_logs.csv", SEARCH_LOG_PATH),
            ]
            for label, src, dst in migration_targets:
                try:
                    if src.exists() and src.is_file():
                        # Disk側が未作成、または空/デフォルトのままの場合のみコピー
                        should_copy = False
                        if not dst.exists():
                            should_copy = True
                        else:
                            # Disk側が極端に小さい（空配列やデフォルトのみ）場合も移行対象とする
                            try:
                                if dst.stat().st_size <= 4 and src.stat().st_size > 4:
                                    should_copy = True
                            except Exception:
                                pass

                        if should_copy:
                            import shutil
                            shutil.copy2(src, dst)
                            print(f"📦 Migrated existing {label} from source to Disk ({src} → {dst})")
                except Exception as e:
                    print(f"⚠️ Migration check failed for {label}: {e}")

        # config.json の初期化
        if not CONFIG_PATH.exists():
            print("📁 Creating config.json...")
            default_config = {
                "faq_search_enabled": True,
                "similarity_threshold": 0.3,
                "semantic_weight": 0.6,
                "title_weight": 0.4,
                "language_switcher_enabled": False
            }
            with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
                json.dump(default_config, f, ensure_ascii=False, indent=2)
            print("✅ config.json created")
        
        # data.json の初期化
        if not DATA_PATH.exists():
            print("📁 Creating data.json...")
            with open(DATA_PATH, 'w', encoding='utf-8') as f:
                json.dump([], f)
            print("✅ data.json created")
        
        # synonyms.json の初期化（言語別構造）
        if not SYNONYMS_PATH.exists():
            print("📁 Creating synonyms.json...")
            default_synonyms = {
                "ja": {
                    "プロッタ": ["プロッター", "大判プリンタ"],
                    "パスワード": ["PW", "pass"]
                },
                "en": {
                    "plotter": ["large format printer"],
                    "password": ["pw", "pass"]
                }
            }
            with open(SYNONYMS_PATH, 'w', encoding='utf-8') as f:
                json.dump(default_synonyms, f, ensure_ascii=False, indent=2)
            print("✅ synonyms.json created")
        
        # faq.json の初期化
        if not FAQ_PATH.exists():
            print("📁 Creating faq.json...")
            default_faq = {
                "meta": {"version": "1.0", "count": 0},
                "faqs": []
            }
            with open(FAQ_PATH, 'w', encoding='utf-8') as f:
                json.dump(default_faq, f, ensure_ascii=False, indent=2)
            print("✅ faq.json created")
        
        # users.json の初期化
        # 新規環境のみ初期管理者(admin/admin)を作成する。
        # 初回ログイン時に多要素認証の登録とパスワード変更が必須となる。
        if not USERS_PATH.exists():
            print("📁 Creating users.json...")
            au.save_users({"users": [au.new_user_record("admin", "admin", must_change_password=True)]})
            print("✅ users.json created")
        # 旧形式（平文パスワード・秘密の質問）を新形式へ移行
        au.migrate_users_file()

        # api_keys.json の初期化（外部システム連携用）
        if not API_KEYS_PATH.exists():
            print("📁 Creating api_keys.json...")
            default_api_keys = {"keys": []}
            with open(API_KEYS_PATH, 'w', encoding='utf-8') as f:
                json.dump(default_api_keys, f, ensure_ascii=False, indent=2)
            print("✅ api_keys.json created")

        # faq_history.json の初期化（FAQ変更履歴）
        if not FAQ_HISTORY_PATH.exists():
            print("📁 Creating faq_history.json...")
            default_faq_history = {"history": []}
            with open(FAQ_HISTORY_PATH, 'w', encoding='utf-8') as f:
                json.dump(default_faq_history, f, ensure_ascii=False, indent=2)
            print("✅ faq_history.json created")

        print("✅ File initialization completed")
        
    except Exception as e:
        print(f"❌ File initialization error: {e}")
        import traceback
        traceback.print_exc()

# 起動時に初期化を実行
initialize_files()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """èµ·å‹•æ™‚ã¯æœ€å°é™ã®åˆæœŸåŒ–ã®ã¿"""
    print("ðŸš€ Application starting...")
    
    # ãƒ­ã‚°ãƒ•ã‚¡ã‚¤ãƒ«åˆæœŸåŒ–
    if not SEARCH_LOG_PATH.exists():
        with open(SEARCH_LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "type", "query", "result_id"])
    
    # ãƒ‡ã‚£ãƒ¬ã‚¯ãƒˆãƒªä½œæˆ
    admin_path.mkdir(parents=True, exist_ok=True)
    
    print("âœ… Application ready (lazy loading enabled)")
    # 検索モデル・データを裏で先に読み込む（最初のお客様が数十秒〜数分待たされるのを防ぐ。
    # モデル切り替え直後は埋め込みの再計算に数分かかるため特に重要）。
    # 別スレッドで動くので、起動完了・ヘルスチェックは待たせない。WARMUP_ON_START=0 で無効化できる。
    reload_synonyms()
    geo_ip.start(DATA_DIR)   # 位置データの用意（別スレッド。失敗しても検索には影響しない）
    if os.getenv("WARMUP_ON_START", "1") != "0":
        async def _warmup():
            try:
                await state.ensure_faq_loaded()
                await state.ensure_video_loaded()
                print(f"🔥 Warmup finished (memory {_rss_mb()} MB)")
            except Exception as e:
                print(f"⚠️ Warmup failed (will retry on first search): {e}")
        app.state.warmup_task = asyncio.create_task(_warmup())
    yield
    print("ðŸ›‘ Application shutting down...")

# ============================================
# FastAPI ã‚¢ãƒ—ãƒªã‚±ãƒ¼ã‚·ãƒ§ãƒ³
# ============================================

app = FastAPI(title=APP_TITLE, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------
# 応答の圧縮（gzip）【段階0: 通信量の削減 2026-12】
# --------------------------------------------
# JSON・HTML・CSS・JSを圧縮して返し、Renderの外向き通信量を減らす。
# ブラウザが自動で元に戻すため、画面の見た目や動きは変わらない。
# ただし /files/（マニュアル・ツール・インストーラーの配布）は対象外にする。
#   - ZIP・EXE・PDFなどは元々圧縮されていて、ほとんど小さくならない
#   - 大きいファイルを毎回圧縮するとCPUを使い、検索が遅くなる恐れがある
GZIP_MINIMUM_SIZE = 1000              # これより小さい応答は圧縮しない（圧縮の手間の方が大きいため）
GZIP_EXCLUDE_PREFIXES = ("/files/",)  # 圧縮しないURLの先頭部分


class SelectiveGZipMiddleware:
    """指定したURL以外の応答をgzip圧縮するミドルウェア。

    FastAPI標準のGZipMiddlewareには「除外するURL」の指定がないため、
    URLを見て、圧縮するときだけ標準のGZipMiddlewareに渡す。
    """

    def __init__(self, app, minimum_size: int = GZIP_MINIMUM_SIZE,
                 exclude_prefixes: tuple = GZIP_EXCLUDE_PREFIXES):
        self.app = app
        # compresslevel=6: 圧縮率と処理の軽さのバランスがよい値（標準の9はCPU負荷が高い）
        self.gzip_app = GZipMiddleware(app, minimum_size=minimum_size, compresslevel=6)
        self.exclude_prefixes = exclude_prefixes

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and str(scope.get("path", "")).startswith(self.exclude_prefixes):
            await self.app(scope, receive, send)        # 圧縮せずにそのまま返す
        else:
            await self.gzip_app(scope, receive, send)   # 圧縮して返す（ブラウザがgzip対応の場合のみ）


app.add_middleware(SelectiveGZipMiddleware)

# ============================================
# ãƒ˜ãƒ«ã‚¹ãƒã‚§ãƒƒã‚¯
# ============================================

@app.get("/health")
async def health_check():
    """ãƒ˜ãƒ«ã‚¹ãƒã‚§ãƒƒã‚¯ï¼ˆRender.comç”¨ï¼‰"""
    return {
        "status": "healthy",
        "model_loaded": state.model_loaded,
        "video_loaded": state.video_loaded,
        "faq_loaded": state.faq_loaded,
        "faq_items_count": len(state.faq_items_flat),
        "faq_corpus_count": len(state.faq_corpus),
        "faq_index_available": state.faq_index is not None,
        "video_items_count": len(state.videos),
    }

# ============================================
# å‹•ç”»æ¤œç´¢ã‚¨ãƒ³ãƒ‰ãƒã‚¤ãƒ³ãƒˆ
# ============================================

def _video_contains(query: str, video: Dict[str, Any]) -> bool:
    """検索語（空白区切りなら全部の語）が、動画のタイトル・説明文・キーワード・文字起こしの
    どこかにそのまま含まれるか（語ごとに別の場所でもよい）。
    1文字の語は、ほとんどの動画に含まれてしまうので判定に使わない。"""
    words = [re.sub(r"\s+", "", w) for w in normalize_text(query).split() if len(w) >= 2]
    if not words:
        return False
    kws = video.get("keywords") or []
    parts = [video.get("title"), video.get("description"),
             " ".join(k for k in kws if isinstance(k, str)) if isinstance(kws, list) else "", video.get("transcript")]
    text = _normalized_transcript("\x1f".join(p for p in parts if isinstance(p, str) and p))
    return all(w in text for w in words)

@lru_cache(maxsize=4096)
def _normalized_transcript(transcript: str) -> str:
    # 文字起こしの正規化は検索のたびに行うと重いので、同じ文字起こしは結果を使い回す。
    # 自動字幕は語の途中に空白が入ることがある（「カット 速度」）ため、空白は取り除いて比べる。
    # normalize_text は使わない（長い文字起こしで、検索語用のキャッシュを押し出さないため）
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", transcript).lower())

def video_search_core(query: str, language: Optional[str], config: Dict[str, Any], offset_limit: int = MAX_PAGE_LIMIT,
                      include_rejected: bool = False, verbose: bool = True) -> List[Dict[str, Any]]:
    """動画検索の本体（並び順まで確定した全件を返す）。/search と精度計測の両方から使う。
    include_rejected=True の時は、しきい値で落ちた動画も "_passed": False を付けて返す（精度計測のしきい値分析用）。"""
    normalized_query = normalize_text(query)
    expanded_query = expand_with_synonyms(normalized_query, state.synonyms, language or "ja")

    threshold = config.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD)
    use_ja = bool(config.get("ja_tokenizer_enabled", False)) and ja_text.available()
    if verbose:
        print(f"🔍 Video search: query='{query}', threshold={threshold}, config={config}")

    query_embedding = encode_query(QUERY_PREFIX + expanded_query)   # 同じ検索語は計算結果を使い回す

    # チャンク単位で検索するため、動画数ではなく総チャンク数を基準に取得件数を決定。
    # 同一動画の複数チャンクがヒットしても動画単位に集約するため、多めに取得する。
    videos, chunk_map, video_index = state.video_snapshot   # 再計算中の差し替えと混ざらないよう、1回だけ読む
    total_chunks = len(chunk_map)
    if video_index is None or total_chunks == 0:
        return []
    # 全チャンクを対象にする。上位の一部だけに絞ると、意味の近さでは候補に入らない動画が
    # タイトル・キーワード・文字起こしの一致を判定される前に落ちてしまうため。
    k = total_chunks
    distances, indices = video_index.search(query_embedding, k)

    semantic_weight = config.get("semantic_weight", SEMANTIC_WEIGHT)
    title_weight = config.get("title_weight", TITLE_WEIGHT)

    # チャンク単位のスコアを動画単位に集約（同じ動画は最も高いチャンクのスコアを採用）
    best_score_per_video = {}
    all_scores = []
    for chunk_idx, score in zip(indices[0], distances[0]):
        if 0 <= chunk_idx < len(chunk_map):
            all_scores.append(float(score))
            v_idx = chunk_map[chunk_idx]
            s_ = float(score)
            if v_idx not in best_score_per_video or s_ > best_score_per_video[v_idx]:
                best_score_per_video[v_idx] = s_

    results = []
    for v_idx, semantic_score in best_score_per_video.items():
        if not (0 <= v_idx < len(videos)):
            continue
        video = videos[v_idx].copy()
        video_lang = video.get("language") or "ja"   # 言語未設定（空欄）は日本語として扱う（マニュアル記載の仕様どおり）
        if language != "all" and video_lang != language:
            continue
        # キーワード一致度: タイトル＋キーワード（キーワードが無い動画は従来どおりタイトルだけ）
        kws = video.get("keywords") or []
        kw_text = " ".join(k for k in kws if isinstance(k, str)) if isinstance(kws, list) else ""
        title_bonus = keyword_match_score(query, (video.get("title", "") or "") + (" " + kw_text if kw_text else ""), use_ja)
        kw_only = keyword_match_score(query, kw_text, use_ja) if kw_text else 0.0
        # タイトル・説明文・キーワード・文字起こしのどこかに検索語がそのまま含まれる動画は、
        # 一致度を TEXT_EXACT_MATCH_SCORE（0.7）まで引き上げる。
        # タイトルに完全一致（1.0）よりは下、語の一部だけが一致する動画よりは上に並べるため
        exact_hit = _video_contains(query, video)
        if exact_hit:
            title_bonus = max(title_bonus, TEXT_EXACT_MATCH_SCORE)
        hybrid_score = semantic_for_ranking(semantic_score, config) * semantic_weight + title_bonus * title_weight
        video["score"] = hybrid_score
        video["semantic_score"] = semantic_score
        video["title_score"] = title_bonus
        # 閾値チェック（セマンティックスコアで判定）。次の動画は閾値未満でも表示する
        #  - キーワードと検索語がよく一致する（FAQのキーワードと同じ扱い）
        #  - タイトル・説明文・キーワード・文字起こしのどこかに検索語がそのまま含まれる
        #    （語の一部だけの一致では通さない。通すと無関係な動画まで大量に出るため）
        passed = semantic_score >= threshold or kw_only >= FAQ_KEYWORD_MATCH_MIN_SCORE or exact_hit
        if passed:
            results.append(video)
        elif include_rejected:
            video["_passed"] = False
            results.append(video)

    if verbose and all_scores:
        print(f"  Total candidate chunks: {len(all_scores)} (from {total_chunks} total chunks)")
        print(f"  Unique videos matched: {len(best_score_per_video)}")
        print(f"  Score range: {min(all_scores):.3f} - {max(all_scores):.3f}")
        print(f"  Top 5 scores: {[f'{x:.3f}' for x in sorted(all_scores, reverse=True)[:5]]}")
        print(f"  Passed threshold ({threshold}): {sum(1 for r in results if r.get('_passed', True))} items")

    # タイトル完全一致を最優先、次点でハイブリッドスコアでソート
    query_norm = normalize_text(query)
    results.sort(key=lambda v: (
        -int(query_norm in normalize_text(v.get("title", ""))),
        -v["score"]
    ))
    return results



# ============================================
# ローマ字の読み替え（お客様向け検索のみ）
# ============================================
# 日本語入力をオンにし忘れた検索（例:「gure-dhinngu」「me-ru」）を、かなに読み替えて検索し直す。
# 対象: ローマ字として最後まで読める英字だけの検索語で、その英字の語が FAQ・動画のどこにも出てこない時だけ。
#   → 「PD2」「IP」「PC」（読み切れない）や、FAQ・動画に実際に出てくる英単語は読み替えない。
# かな・カタカナのどちらにするかは、FAQ・動画に出てくる方を選ぶ（どちらも無ければ「ー」入りはカタカナ）。
# 管理画面の検索テスト・精度計測は faq_search_core / video_search_core を直接使うので、読み替えの影響を受けない。
_romaji_corpus_cache: Dict[str, Any] = {"key": None, "ascii_words": frozenset(), "packed": ""}
_romaji_build_lock = threading.Lock()
_romaji_result_cache: "OrderedDict[Any, Optional[str]]" = OrderedDict()   # 判定結果（FAQ検索と動画検索で共有）

def _romaji_corpus_key():
    faq_items = state.faq_snapshot[0]
    videos = state.video_snapshot[0]
    return (id(faq_items), len(faq_items or ()), id(videos), len(videos or ()))

def _build_romaji_corpus():
    """FAQ・動画の文章から、読み替えの判定に使う下準備を作る（データが変わった時だけ）。
    ascii_words: 文章に出てくる英単語の一覧（「-」でつながった語も含む） / packed: かなの有無を見るため空白を除いた全文"""
    with _romaji_build_lock:
        key = _romaji_corpus_key()
        if _romaji_corpus_cache["key"] == key:
            return
        try:
            parts = []
            for it in (state.faq_snapshot[0] or []):
                parts += [it.get("question"), it.get("answer"), it.get("note"), it.get("category")]
                for f in ("utterances", "steps", "keywords", "tags"):
                    v = it.get(f)
                    if isinstance(v, list):
                        parts += [x for x in v if isinstance(x, str)]
            for v in (state.video_snapshot[0] or []):
                parts += [v.get("title"), v.get("description"), v.get("transcript")]
                kws = v.get("keywords")
                if isinstance(kws, list):
                    parts += [x for x in kws if isinstance(x, str)]
            text = unicodedata.normalize("NFKC", "\n".join(p for p in parts if isinstance(p, str) and p)).lower()
            words = set(re.findall(r"[a-z]+", text))
            words.update(w.strip("-'") for w in re.findall(r"[a-z][a-z'\-]*[a-z]", text))
            _romaji_corpus_cache.update(key=key, ascii_words=frozenset(words), packed=re.sub(r"\s+", "", text))
            _romaji_result_cache.clear()
            print(f"🔤 Romaji corpus ready: {len(words)} words")
        except Exception as e:
            print(f"⚠️ Romaji corpus build failed: {e}")

def start_romaji_corpus_build():
    """データを読み込んだ直後に、別スレッドで下準備を作る（検索の応答を待たせないため）"""
    threading.Thread(target=_build_romaji_corpus, daemon=True).start()

def romaji_fallback_query(query: str, language: Optional[str]) -> Optional[str]:
    """読み替えて検索すべき時は、読み替え後の検索語を返す。読み替えない時は None。
    下準備ができていない間（データ読み込みの直後の数秒）は読み替えない。失敗しても検索自体は止めない。"""
    try:
        if (language or "ja") != "ja":
            return None
        pairs = romaji.romaji_words(query)
        if not pairs:
            return None
        c = _romaji_corpus_cache
        if c["key"] != _romaji_corpus_key():
            start_romaji_corpus_build()
            return None
        ck = (c["key"], query)
        if ck in _romaji_result_cache:
            return _romaji_result_cache[ck]
        ascii_words, packed = c["ascii_words"], c["packed"]
        converted = None
        if packed:
            out = []
            for word, hira in pairs:
                # その英字の語が FAQ・動画に単語として出てくるなら、お客様はその英字で探している可能性があるので読み替えない
                if word.strip("-'") in ascii_words:
                    out = None
                    break
                kata = romaji.to_katakana(hira)
                k_in, h_in = kata in packed, hira in packed
                if k_in and not h_in:
                    out.append(kata)
                elif h_in and not k_in:
                    out.append(hira)
                else:
                    out.append(kata if "ー" in hira else hira)
            if out:
                converted = " ".join(out)
                print(f"🔤 Romaji fallback: '{query}' -> '{converted}'")
        _romaji_result_cache[ck] = converted
        if len(_romaji_result_cache) > 512:
            _romaji_result_cache.popitem(last=False)
        return converted
    except Exception as e:
        print(f"⚠️ Romaji fallback skipped: {e}")
        return None


def _without_transcript(video: Dict[str, Any]) -> Dict[str, Any]:
    """検索結果として返す動画データから、文字起こしの全文（transcript）を除く。
    元のデータ（state上の動画データ）は変更しない（コピーを返す）。"""
    return {k: v for k, v in video.items() if k != "transcript"}


@app.get("/search")
async def search_videos(
    query: str = Query(..., min_length=1),
    offset: int = Query(0, ge=0),
    limit: int = Query(DEFAULT_PAGE_LIMIT, ge=1, le=MAX_PAGE_LIMIT),
    paged: int = Query(0),
    language: str = Query(None)
):
    """動画検索（ページング対応）"""
    if not state.video_loaded:
        # 起動直後など、まだ検索用データが無い場合。計算に時間がかかることがあるので、
        # 一定時間だけ待ち、間に合わなければ「準備中」として空の結果を返す（お客様を長時間待たせない）
        task = getattr(state, "_video_prepare_task", None)
        if task is None or task.done():
            task = asyncio.ensure_future(state.ensure_video_loaded())
            state._video_prepare_task = task
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=VIDEO_PREPARE_WAIT_SECONDS)
        except asyncio.TimeoutError:
            print(f"⏳ Video search requested while preparing (progress: {state.video_progress})")
            return {"items": [], "has_more": False, "total_visible": 0, "preparing": True}

    if not state.video_snapshot[2]:
        return {"items": [], "has_more": False, "total_visible": 0}

    config = await get_config()
    threshold = config.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD)
    converted = romaji_fallback_query(query, language)   # ローマ字のままの検索は、かなに読み替えて検索する
    if converted:
        query = converted
    results = video_search_core(query, language, config, offset_limit=offset + limit)

    total = len(results)
    # 【段階0: 通信量の削減 2026-12】
    # 文字起こしの全文（transcript）は検索の計算にだけ使い、画面では表示しないため返さない。
    # 1件で数千〜数万文字あり、1回の検索で最大50件分を送っていたため通信量の大きな原因になっていた。
    # （お客様画面・管理画面の検索テストとも transcript は使っていないことを確認済み）
    items = [_without_transcript(v) for v in results[offset:offset + limit]]
    has_more = (offset + limit) < total

    if results:
        scores = [r["score"] for r in results[:10]]
        print(f"🎬 Video search results: query='{query}', total={total}, items={len(items)}, threshold={threshold}")
        print(f"   Top 10 scores: {scores}")
    else:
        print(f"🎬 Video search results: query='{query}', total=0, items=0, threshold={threshold}")

    if paged:
        return {
            "items": items,
            "has_more": has_more,
            "total_visible": total,
            "offset": offset,
            "limit": limit,
            "converted_query": converted,   # 読み替えた時だけ値が入る（画面に「〜で検索しました」と出すため）
        }

    return {"items": items, "converted_query": converted}

# ============================================
# FAQæ¤œç´¢ã‚¨ãƒ³ãƒ‰ãƒã‚¤ãƒ³ãƒˆ
# ============================================

@app.get("/faq/search")
async def search_faq(
    query: str = Query(..., min_length=1),
    offset: int = Query(0, ge=0),
    limit: int = Query(DEFAULT_PAGE_LIMIT, ge=1, le=MAX_PAGE_LIMIT),
    paged: int = Query(0),
    language: str = Query(None)
):
    """FAQæ¤œç´¢ï¼ˆãƒšãƒ¼ã‚¸ãƒ³ã‚°å¯¾å¿œï¼‰"""
    await state.ensure_faq_loaded()
    converted = romaji_fallback_query(query, language)   # ローマ字のままの検索は、かなに読み替えて検索する
    if converted:
        query = converted
    
    if not state.faq_index:
        # FAISSインデックスが使用できない場合のフォールバック検索（簡易テキストマッチング）
        print(f"⚠️ FAQ index not available, using fallback text search")
        print(f"   FAQ items available: {len(state.faq_items_flat)}")
        print(f"   Query: '{query}'")
        
        normalized_query = normalize_text(query)
        expanded_query = expand_with_synonyms(normalized_query, state.synonyms, language or "ja")
        print(f"   Normalized/expanded query: '{expanded_query}'")
        
        # クエリを単語に分割（分かち書き入力・英語クエリ向け）
        query_words = expanded_query.lower().split()
        # クエリの文字bi-gram（日本語の複合語向け。スペースは除去して連結evaluate）
        query_bigrams = _char_bigrams(expanded_query.lower().replace(' ', ''))
        print(f"   Query words: {query_words}, bigrams: {len(query_bigrams)}")
        
        # 各FAQアイテムとのマッチングスコアを計算
        scored_items = []
        for item in state.faq_items_flat:
            # 検索対象テキストを構築
            search_text = " ".join([
                item.get("question", "") or "",
                item.get("answer", "") or "",
                " ".join(item.get("utterances", []) or []),
                " ".join(item.get("steps", []) or []),
                " ".join(item.get("keywords", []) or []),
                " ".join(item.get("tags", []) or []),
                item.get("note", "") or "",
                item.get("category", "") or "",
                item.get("legacy_category", "") or "",   # ID一括変換の前のカテゴリも検索対象に残す
            ]).lower()
            
            # マッチングスコアを計算
            # 1) 単語一致数（スペース区切り入力向け）
            word_matches = sum(1 for word in query_words if word and word in search_text)
            # 2) bi-gram一致率（日本語の複合語向け、0〜1に正規化してから重み付け）
            bigram_ratio = 0.0
            if query_bigrams:
                bigram_matches = sum(1 for bg in query_bigrams if bg in search_text)
                bigram_ratio = bigram_matches / len(query_bigrams)
            # bi-gram一致率をおおよそ単語一致と同程度のスケールに合わせて加算
            score = word_matches + bigram_ratio * max(len(query_words), 1)
            
            if score > 0:
                item_copy = item.copy()
                item_copy["score"] = float(score)
                scored_items.append(item_copy)
        
        print(f"   Matched items: {len(scored_items)}")
        
        # スコア順にソート（降順）
        scored_items.sort(key=lambda x: x["score"], reverse=True)
        
        total = len(scored_items)
        items = scored_items[offset:offset + limit]
        has_more = (offset + limit) < total
        
        if paged:
            return {
                "items": items,
                "has_more": has_more,
                "total_visible": total,
                "offset": offset,
                "limit": limit,
                "fallback": True,
                "converted_query": converted,
            }
        
        return {"items": items, "fallback": True, "converted_query": converted}
    
    config = await get_config()
    threshold = config.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD)
    results = faq_search_core(query, language, config, offset_limit=offset + limit)

    total = len(results)
    items = results[offset:offset + limit]
    has_more = (offset + limit) < total

    if results:
        scores = [r["score"] for r in results[:10]]
        print(f"📋 FAQ search results: query='{query}', total={total}, items={len(items)}, threshold={threshold}")
        print(f"   Top 10 scores: {scores}")
    else:
        print(f"📋 FAQ search results: query='{query}', total=0, items=0, threshold={threshold}")

    if paged:
        return {
            "items": items,
            "has_more": has_more,
            "total_visible": total,
            "offset": offset,
            "limit": limit,
            "converted_query": converted,   # 読み替えた時だけ値が入る（画面に「〜で検索しました」と出すため）
        }

    return {"items": items, "converted_query": converted}


def faq_search_core(query: str, language: Optional[str], config: Dict[str, Any], offset_limit: int = MAX_PAGE_LIMIT,
                    include_rejected: bool = False, verbose: bool = True) -> List[Dict[str, Any]]:
    """FAQ検索の本体（意味検索＋キーワード一致。並び順まで確定した全件）。/faq/search と精度計測から使う。"""
    threshold = config.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD)
    use_ja = bool(config.get("ja_tokenizer_enabled", False)) and ja_text.available()
    if verbose:
        print(f"🔍 FAQ search: query='{query}', threshold={threshold}, config={config}")

    normalized_query = normalize_text(query)
    expanded_query = expand_with_synonyms(normalized_query, state.synonyms, language or "ja")
    query_embedding = encode_query(QUERY_PREFIX + expanded_query)   # 同じ検索語は計算結果を使い回す

    faq_items, faq_index = state.faq_snapshot   # 作り直し中の差し替えと混ざらないよう、1回だけ読む
    if faq_index is None or not faq_items:
        return []
    k = min(offset_limit + 100, len(faq_items))
    distances, indices = faq_index.search(query_embedding, k)

    semantic_weight = config.get("semantic_weight", SEMANTIC_WEIGHT)
    title_weight = config.get("title_weight", TITLE_WEIGHT)

    results = []
    all_scores = []
    for idx, score in zip(indices[0], distances[0]):
        if 0 <= idx < len(faq_items):
            all_scores.append(float(score))
            item = faq_items[idx].copy()
            item_lang = item.get("language", "ja")
            if language != "all" and item_lang != language:
                continue
            # 質問・回答・手順・キーワード等の全文一致度で、意味検索が拾いきれない専門用語を補完
            semantic_score = float(score)
            keyword_bonus = faq_keyword_match_score(query, item, use_ja)
            item["score"] = semantic_for_ranking(semantic_score, config) * semantic_weight + keyword_bonus * title_weight
            item["semantic_score"] = semantic_score
            item["title_score"] = keyword_bonus
            # 意味検索のスコアが閾値以上、またはキーワード一致度が高ければ結果に含める
            passed = semantic_score >= threshold or keyword_bonus >= FAQ_KEYWORD_MATCH_MIN_SCORE
            if passed:
                results.append(item)
            elif include_rejected:
                item["_passed"] = False
                results.append(item)

    if verbose and all_scores:
        print(f"  Total candidates: {len(all_scores)}")
        print(f"  Score range: {min(all_scores):.3f} - {max(all_scores):.3f}")
        print(f"  Top 5 scores: {[f'{x:.3f}' for x in sorted(all_scores, reverse=True)[:5]]}")
        print(f"  Passed threshold ({threshold}): {sum(1 for r in results if r.get('_passed', True))} items")

    # 質問文完全一致を最優先、次点でハイブリッドスコアでソート
    query_norm = normalize_text(query)
    results.sort(key=lambda v: (
        -int(query_norm in normalize_text(v.get("question", ""))),
        -v["score"]
    ))
    return results

# ============================================
# ç®¡ç†API - ãƒ‡ãƒ¼ã‚¿ç·¨é›†
# ============================================

def reload_synonyms() -> None:
    """同義語辞書をファイルから読み直し、検索に即反映する（動画・FAQの再計算は不要）"""
    try:
        if SYNONYMS_PATH.exists():
            with open(SYNONYMS_PATH, "r", encoding="utf-8") as f:
                state.synonyms = json.load(f)
        else:
            state.synonyms = {}
        print("🔁 Synonyms reloaded")
    except Exception as e:
        # 読み直しに失敗しても、直前の辞書のまま検索は続ける
        print(f"⚠️ Failed to reload synonyms (keeping previous): {e}")


@app.get("/admin/api/synonyms", dependencies=[Depends(verify_admin)])
async def get_synonyms():
    """åŒç¾©èªžè¾žæ›¸å–å¾—"""
    if SYNONYMS_PATH.exists():
        with open(SYNONYMS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@app.put("/admin/api/synonyms", dependencies=[Depends(verify_admin)])
async def update_synonyms(data: dict):
    """同義語辞書更新"""
    print(f"💾 Saving synonyms: {len(data)} terms")
    with open(SYNONYMS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    reload_synonyms()
    print(f"✅ Synonyms saved successfully")
    return {"status": "ok", "count": len(data)}

async def reload_video_data():
    """å‹•ç”»ãƒ‡ãƒ¼ã‚¿ã®ãƒªãƒ­ãƒ¼ãƒ‰"""
    # 「作り直してほしい」という印だけ付けて、別スレッドで作り直す。
    # 作り直しの間も、検索は直前のデータで続ける（以前は完了まで検索を止めていたため、
    # 計算に時間がかかると検索全体が長時間待たされていた）。
    state.video_dirty = True
    try:
        await asyncio.to_thread(state._load_video_sync)
    except Exception as e:
        print(f"❌ Video reload failed (search keeps using previous data): {e}")

@app.post("/admin/api/synonyms/generate", dependencies=[Depends(verify_admin)])
async def generate_synonyms(background_tasks: BackgroundTasks):
    """data.jsonã‹ã‚‰åŒç¾©èªžã‚’ç”Ÿæˆ"""
    await state.ensure_video_loaded()
    
    synonym_map = {}
    for v in state.videos:
        title = v.get("title", "")
        desc = v.get("description", "")
        
        # ã‚¿ã‚¤ãƒˆãƒ«ã‹ã‚‰ä¸»è¦ã‚­ãƒ¼ãƒ¯ãƒ¼ãƒ‰æŠ½å‡ºï¼ˆç°¡æ˜“ç‰ˆï¼‰
        words = re.findall(r'[\w]+', title + " " + desc)
        for word in words:
            if len(word) > 2:
                if word not in synonym_map:
                    synonym_map[word] = []
    
    with open(SYNONYMS_PATH, "w", encoding="utf-8") as f:
        json.dump(synonym_map, f, ensure_ascii=False, indent=2)
    reload_synonyms()
    background_tasks.add_task(reload_video_data)
    return {"status": "ok", "count": len(synonym_map)}

@app.patch("/admin/api/synonyms/{term}", dependencies=[Depends(verify_admin)])
async def update_synonym_term(term: str, values: List[str], background_tasks: BackgroundTasks):
    """åŒç¾©èªžã®å€‹åˆ¥æ›´æ–°"""
    synonyms = {}
    if SYNONYMS_PATH.exists():
        with open(SYNONYMS_PATH, "r", encoding="utf-8") as f:
            synonyms = json.load(f)
    
    synonyms[term] = values
    
    with open(SYNONYMS_PATH, "w", encoding="utf-8") as f:
        json.dump(synonyms, f, ensure_ascii=False, indent=2)
    reload_synonyms()
    
    background_tasks.add_task(reload_video_data)
    return {"status": "ok", "term": term}

@app.delete("/admin/api/synonyms/{term}", dependencies=[Depends(verify_admin)])
async def delete_synonym_term(term: str):
    """同義語の個別削除"""
    print(f"🗑️ Deleting synonym: {term}")
    synonyms = {}
    if SYNONYMS_PATH.exists():
        with open(SYNONYMS_PATH, "r", encoding="utf-8") as f:
            synonyms = json.load(f)
    
    if term in synonyms:
        del synonyms[term]
    
    with open(SYNONYMS_PATH, "w", encoding="utf-8") as f:
        json.dump(synonyms, f, ensure_ascii=False, indent=2)
    reload_synonyms()
    print(f"✅ Synonym deleted successfully")
    return {"status": "ok", "term": term}

@app.get("/admin/api/faq", dependencies=[Depends(verify_admin)])
async def get_faq():
    """FAQå…¨ä½“å–å¾—"""
    if FAQ_PATH.exists():
        with open(FAQ_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@app.put("/admin/api/faq", dependencies=[Depends(verify_admin)])
async def update_faq(data: dict, background_tasks: BackgroundTasks):
    """FAQå…¨ä½“æ›´æ–°"""
    save_faq_file(data)
    
    background_tasks.add_task(reload_faq_data)
    return {"status": "ok"}

async def reload_faq_data():
    """FAQãƒ‡ãƒ¼ã‚¿ã®ãƒªãƒ­ãƒ¼ãƒ‰"""
    # 「作り直してほしい」印だけ付けて、別スレッドで作り直す。その間も検索は直前のデータで動く
    # （以前は完了まで FAQ 検索を止めていたため、更新直後の検索が待たされていた）
    state.faq_dirty = True
    try:
        await asyncio.to_thread(state._load_faq_sync)
    except Exception as e:
        print(f"❌ FAQ reload failed (search keeps using previous data): {e}")

# ============================================
# ç®¡ç†API - FAQå€‹åˆ¥ç·¨é›†
# ============================================

@app.get("/admin/api/faq/items", dependencies=[Depends(verify_admin)])
async def list_faq_items(offset: int = 0, limit: int = 50, q: str = ""):
    """FAQä¸€è¦§å–å¾—ï¼ˆæ¤œç´¢ãƒ»ãƒšãƒ¼ã‚¸ãƒ³ã‚°å¯¾å¿œï¼‰"""
    await state.ensure_faq_loaded()
    
    items = state.faq_items_flat
    
    if q:
        q_lower = q.lower()
        items = [
            item for item in items
            if q_lower in item.get("question", "").lower()
            or q_lower in item.get("category", "").lower()
            or q_lower in (item.get("legacy_id") or "").lower()   # ID一括変換の前のIDでも探せるように
            or any(q_lower in kw.lower() for kw in item.get("keywords", []))
        ]
    
    total = len(items)
    page_items = items[offset:offset + limit]

    # 画面上部の件数表示用（絞り込みに関係なく、登録されている全FAQの言語別件数）
    all_items = state.faq_items_flat
    lang_counts = {
        "total": len(all_items),
        "ja": sum(1 for it in all_items if it.get("language") == "ja"),
        "en": sum(1 for it in all_items if it.get("language") == "en"),
    }
    lang_counts["none"] = lang_counts["total"] - lang_counts["ja"] - lang_counts["en"]

    return {"items": page_items, "has_more": (offset + limit) < total, "total": total, "lang_counts": lang_counts}

# ------------------------------------------------------------
# FAQ IDの命名規則（2026-12-24〜）
#   顧客の声分類（トラブル／操作）と、その下の分類（トラブル分類／ソフトカテゴリ）で頭の記号を決め、
#   記号ごとに連番3桁を振る。例: トラブル＞入力機器 → T2-001, T2-002 …／操作＞GR2 → O2-001 …
#   管理画面の選択肢もこの表から作る（/admin/api/faq/id_rules）。分類を増やす時はここに足す。
# ------------------------------------------------------------
FAQ_ID_RULES = [
    {"voice": "トラブル", "label": "トラブル分類", "items": [
        {"name": "PC、OS", "prefix": "T1"},
        {"name": "入力機器", "prefix": "T2"},
        {"name": "出力機器", "prefix": "T3"},
        {"name": "インストール・Verup", "prefix": "T4"},
        {"name": "ライセンス", "prefix": "T5"},
        {"name": "ACSソフト", "prefix": "T6"},
        {"name": "他社ソフト", "prefix": "T7"},
        {"name": "その他機器", "prefix": "T8"},
        {"name": "分類不明", "prefix": "T9"},
    ]},
    {"voice": "操作", "label": "ソフトカテゴリ", "items": [
        {"name": "PM2", "prefix": "O1"},
        {"name": "GR2", "prefix": "O2"},
        {"name": "MR2", "prefix": "O3"},
        {"name": "3D", "prefix": "O4"},
        {"name": "Torso", "prefix": "O5"},
        {"name": "MF2", "prefix": "O6"},
        {"name": "LicenseTool", "prefix": "O7"},
        {"name": "DownLoader", "prefix": "O8"},
        {"name": "PLOTServer2", "prefix": "O9"},
        {"name": "DigiServer2", "prefix": "O10"},
        {"name": "AAV", "prefix": "O11"},
        {"name": "HQC", "prefix": "O12"},
        {"name": "PM2SS", "prefix": "O13"},
        {"name": "XM", "prefix": "O14"},
        {"name": "LM", "prefix": "O15"},
        {"name": "その他", "prefix": "O16"},
    ]},
]

def faq_id_prefix(voice_category: str, category: str) -> Optional[str]:
    """顧客の声分類と分類名から、FAQ IDの頭の記号（T1〜T9／O1〜O16）を返す。表に無ければ None。"""
    v, c = (voice_category or "").strip(), (category or "").strip()
    for group in FAQ_ID_RULES:
        if group["voice"] == v:
            for it in group["items"]:
                if it["name"] == c:
                    return it["prefix"]
    return None

def generate_faq_id(category: str, voice_category: str = "") -> str:
    """
    FAQ IDを自動採番する。既存データと重複しない「記号-連番3桁」を割り当てる。
    - 顧客の声分類＋分類が命名規則の表にある時: 「T2-001」「O10-001」形式（記号ごとに連番）
    - それ以外（外部APIなどで分類が無い時）: 従来どおり「カテゴリ名-連番3桁」、カテゴリも無ければ「FAQ-連番」
    """
    prefix = faq_id_prefix(voice_category, category) or (category or "FAQ").strip() or "FAQ"

    existing_ids = {f.get("id", "") for f in state.faq_items_flat}

    max_num = 0
    pattern = re.compile(r"^" + re.escape(prefix) + r"-(\d+)$")
    for eid in existing_ids:
        m = pattern.match(eid or "")
        if m:
            max_num = max(max_num, int(m.group(1)))

    next_num = max_num + 1
    candidate = f"{prefix}-{next_num:03d}"

    # 念のため重複がなくなるまでインクリメント（並行作成などのレアケース対策）
    while candidate in existing_ids:
        next_num += 1
        candidate = f"{prefix}-{next_num:03d}"

    return candidate

# ------------------------------------------------------------
# FAQ作成・更新・削除の共通処理
# 管理画面API(/admin/api/faq/item, Basic認証)と
# 外部システムAPI(/api/v1/faq, APIキー認証)の両方から利用する。
# faqs配列形式・カテゴリ辞書形式（後方互換）の両方に対応。
# ------------------------------------------------------------

def _faq_id_matches(existing: dict, item_id: str) -> bool:
    """
    raw JSON上のFAQレコードは "id" と "faq_id" のどちらのキーで
    保存されている場合もあるため（インポート元データにより異なる）、両方を照合する。
    """
    return existing.get("id") == item_id or existing.get("faq_id") == item_id

def _faq_find_location(item_id: str):
    """item_idが格納されているリストとインデックスを探す。見つからなければNone。"""
    if "faqs" in state.faq_data and isinstance(state.faq_data["faqs"], list):
        for i, existing in enumerate(state.faq_data["faqs"]):
            if isinstance(existing, dict) and _faq_id_matches(existing, item_id):
                return (state.faq_data["faqs"], i)
        return None
    else:
        for category, items in state.faq_data.items():
            if isinstance(items, list):
                for i, existing in enumerate(items):
                    if isinstance(existing, dict) and _faq_id_matches(existing, item_id):
                        return (items, i)
    return None

def _faq_get_by_id(item_id: str):
    loc = _faq_find_location(item_id)
    if not loc:
        return None
    container, i = loc
    return container[i]

async def _create_faq_item_internal(item: dict, changed_by: str = "admin") -> str:
    """FAQ新規作成の共通処理。作成後のfaq_idを返す。"""
    await state.ensure_faq_loaded()

    faq_id = (item.get("id") or "").strip()
    if faq_id:
        if any(f.get("id") == faq_id for f in state.faq_items_flat):
            raise HTTPException(400, f"ID '{faq_id}' already exists")
    else:
        voice = (item.get("voice_category") or "").strip()
        # 顧客の声分類を指定したのに、その下の分類が表に無い時は作らない（命名規則どおりに採番できないため）
        if voice and not faq_id_prefix(voice, item.get("category", "")):
            raise HTTPException(400, f"分類が正しくありません: 顧客の声分類「{voice}」／「{item.get('category', '')}」")
        faq_id = generate_faq_id(item.get("category", ""), voice)
        item = dict(item)
        item["id"] = faq_id

    if "faqs" in state.faq_data and isinstance(state.faq_data["faqs"], list):
        state.faq_data["faqs"].append(item)
    else:
        category = item.get("category", "その他")
        if category not in state.faq_data:
            state.faq_data[category] = []
        state.faq_data[category].append(item)

    save_faq_file(state.faq_data)

    record_faq_history(faq_id, "create", changed_by, None, item)
    return faq_id

async def _update_faq_item_internal(item_id: str, item: dict, changed_by: str = "admin"):
    """FAQ更新の共通処理。見つからない場合は404を送出する。"""
    await state.ensure_faq_loaded()

    loc = _faq_find_location(item_id)
    if not loc:
        raise HTTPException(404, f"FAQ item '{item_id}' not found")

    container, i = loc
    before = dict(container[i]) if isinstance(container[i], dict) else None
    item = dict(item)
    # 命名規則のID（例 T2-004）のFAQは、カテゴリ・顧客の声分類をIDの分類にそろえる
    # （作成時に選んだ分類がIDに入っているため。編集画面や外部APIから別の値が来ても上書きする）
    cls = _faq_class_of_id(item_id)
    rule = _prefix_rule(cls[0]) if cls else None
    if rule:
        item["voice_category"], item["category"] = rule
    # ID一括変換で付けた旧ID・旧カテゴリは、送られてこなくても消さない
    if before:
        for _k in ("legacy_id", "legacy_category"):
            if _k in before and _k not in item:
                item[_k] = before[_k]
    container[i] = item

    save_faq_file(state.faq_data)

    record_faq_history(item_id, "update", changed_by, before, item)

async def _delete_faq_item_internal(item_id: str, changed_by: str = "admin"):
    """FAQ削除の共通処理。見つからない場合は404を送出する。"""
    await state.ensure_faq_loaded()

    loc = _faq_find_location(item_id)
    if not loc:
        raise HTTPException(404, f"FAQ item '{item_id}' not found")

    container, i = loc
    before = dict(container[i]) if isinstance(container[i], dict) else None
    del container[i]

    save_faq_file(state.faq_data)

    record_faq_history(item_id, "delete", changed_by, before, None)


@app.get("/admin/api/faq/id_rules", dependencies=[Depends(verify_admin)])
async def get_faq_id_rules():
    """FAQ新規作成画面の分類の選択肢（顧客の声分類 → トラブル分類／ソフトカテゴリ）と、IDの記号"""
    return {"groups": FAQ_ID_RULES}

# ------------------------------------------------------------
# 既存FAQのID一括変換（命名規則への移行）
#   1) export  : 旧ID・カテゴリ・質問などをCSVで出力（顧客の声分類・分類の列に分かる範囲で候補を入れる）
#   2) preview : 記入したCSVを読み、旧ID→新IDの対応と記入漏れを返す（この時点では何も変えない）
#   3) execute : バックアップを取ってから、FAQ本体と旧IDを使っているデータをまとめて書き換える
#                 - faq.json（旧IDは legacy_id に残す。顧客の声分類は voice_category、カテゴリは選んだ分類名にする。
#                   元のカテゴリは legacy_category に残し、検索の対象にも入れる）
#                 - search_logs.csv（FAQのクリック）/ feedback.jsonl（参考になった）/ faq_history.json / eval_cases.json
#   連番は「今のIDの順」（数字は数として比べる: FAQ-2 → FAQ-10 の順）。
#   すでに同じ記号の新しい形式のIDを持つFAQは、番号を変えずにそのまま使う。
# ------------------------------------------------------------
FAQ_MIGRATION_COLUMNS = ["旧ID", "言語", "現在のカテゴリ", "質問", "顧客の声分類", "分類"]
FAQ_BACKUP_DIR = DATA_DIR / "backups"

def _natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s or "")]

def _faq_class_of_id(faq_id: str):
    """新しい形式のID（例 T2-004）なら (記号, 番号) を返す"""
    m = re.match(r"^([TO]\d+)-(\d+)$", faq_id or "")
    return (m.group(1), int(m.group(2))) if m else None

def _prefix_rule(prefix: str):
    for g in FAQ_ID_RULES:
        for it in g["items"]:
            if it["prefix"] == prefix:
                return g["voice"], it["name"]
    return None

def _guess_faq_class(item: dict):
    """CSVに先に入れておく候補。分からない時は空欄（推測で埋めない）"""
    voice, cat = (item.get("voice_category") or "").strip(), (item.get("category") or "").strip()
    if voice and faq_id_prefix(voice, cat):
        return voice, cat
    cls = _faq_class_of_id(item.get("id", ""))
    if cls and _prefix_rule(cls[0]):
        return _prefix_rule(cls[0])
    hits = [(g["voice"], it["name"]) for g in FAQ_ID_RULES for it in g["items"] if it["name"] == cat]
    return hits[0] if len(hits) == 1 else ("", "")

def _read_migration_csv(text: str) -> List[dict]:
    text = text.lstrip("\ufeff")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        raise HTTPException(400, "CSVが空です")
    head = [h.strip() for h in rows[0]]
    need = ["旧ID", "顧客の声分類", "分類"]
    miss = [c for c in need if c not in head]
    if miss:
        raise HTTPException(400, "CSVに必要な列がありません: " + "、".join(miss) + "（出力したCSVの1行目を消さずに使ってください）")
    idx = {c: head.index(c) for c in need}
    out = []
    for n, r in enumerate(rows[1:], start=2):
        get = lambda c: (r[idx[c]].strip() if idx[c] < len(r) else "")
        if not any(x.strip() for x in r):
            continue
        out.append({"line": n, "old_id": get("旧ID"), "voice": get("顧客の声分類"), "category": get("分類")})
    return out

def _plan_faq_id_migration(rows: List[dict]) -> Dict[str, Any]:
    """CSVの内容から、旧ID→新IDの対応を作る（何も書き換えない）"""
    items = {it.get("id"): it for it in state.faq_items_flat if it.get("id")}
    errors, seen = [], {}
    targets = []   # (旧ID, 記号, 顧客の声分類, 分類)
    for r in rows:
        oid = r["old_id"]
        where = f"{r['line']}行目"
        if not oid:
            errors.append(f"{where}: 旧IDが空欄です"); continue
        if oid not in items:
            errors.append(f"{where}: 旧ID「{oid}」のFAQが見つかりません（削除されたか、IDが変わっています）"); continue
        if oid in seen:
            errors.append(f"{where}: 旧ID「{oid}」が{seen[oid]}行目と重複しています"); continue
        seen[oid] = r["line"]
        if not r["voice"] and not r["category"]:
            errors.append(f"{where}: 「{oid}」の顧客の声分類・分類が空欄です"); continue
        prefix = faq_id_prefix(r["voice"], r["category"])
        if not prefix:
            errors.append(f"{where}: 「{oid}」の分類「{r['voice']}／{r['category']}」が命名規則の表にありません"); continue
        targets.append((oid, prefix, r["voice"], r["category"]))

    # 番号の割り当て: 対象外のFAQと、記号が変わらないFAQの番号は使用済み
    target_ids = {t[0] for t in targets}
    used: Dict[str, set] = {}
    keep = set()
    for fid in items:
        cls = _faq_class_of_id(fid)
        if not cls:
            continue
        t = next((t for t in targets if t[0] == fid), None)
        if fid not in target_ids or (t and t[1] == cls[0]):
            used.setdefault(cls[0], set()).add(cls[1])
            if t:
                keep.add(fid)
    mapping, rows_out = {}, []
    next_no: Dict[str, int] = {}
    for oid, prefix, voice, cat in sorted(targets, key=lambda t: _natural_key(t[0])):
        if oid in keep:
            new_id = oid
        else:
            n = next_no.get(prefix, 0) + 1
            while n in used.get(prefix, set()):
                n += 1
            next_no[prefix] = n
            used.setdefault(prefix, set()).add(n)
            new_id = f"{prefix}-{n:03d}"
        if new_id != oid:
            mapping[oid] = new_id
        it = items[oid]
        rows_out.append({"old_id": oid, "new_id": new_id, "voice": voice, "category": cat,
                         "question": it.get("question", ""), "changed": new_id != oid})
    untouched = [fid for fid in items if fid not in target_ids]
    sig = hashlib.sha256(json.dumps([sorted(items), rows_out], ensure_ascii=False).encode()).hexdigest()[:16]
    return {"rows": rows_out, "mapping": mapping, "errors": errors, "untouched": sorted(untouched, key=_natural_key),
            "token": sig, "total_faq": len(items)}

def _resolve_legacy_faq_id(faq_id: str) -> str:
    """ID変換の前に画面を開いていたお客様などから旧IDが届いた時に、新しいIDに読み替える"""
    if not faq_id or any(f.get("id") == faq_id for f in state.faq_items_flat):
        return faq_id
    for f in state.faq_items_flat:
        if f.get("legacy_id") == faq_id:
            return f.get("id")
    return faq_id

def _rewrite_lines(path: pathlib.Path, fn) -> int:
    """1行ずつ書き換えて保存する（一時ファイルに書いてから置き換え）。書き換えた行数を返す"""
    if not path.exists():
        return 0
    changed = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(path, "r", encoding="utf-8", newline="") as src, open(tmp, "w", encoding="utf-8", newline="") as dst:
        for line in src:
            new = fn(line)
            if new != line:
                changed += 1
            dst.write(new)
    os.replace(tmp, path)
    return changed

def _execute_faq_id_migration(plan: Dict[str, Any], changed_by: str) -> Dict[str, Any]:
    """対応表どおりに書き換える。途中で await しないので、実行中に別の保存や記録が割り込まない"""
    import shutil
    mapping = plan["mapping"]
    by_old = {r["old_id"]: r for r in plan["rows"]}
    ts = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S")
    bdir = FAQ_BACKUP_DIR / f"faq_id_migration_{ts}"
    bdir.mkdir(parents=True, exist_ok=True)
    for pth in (FAQ_PATH, SEARCH_LOG_PATH, FEEDBACK_PATH, FAQ_HISTORY_PATH, EVAL_CASES_PATH):
        if pth.exists():
            shutil.copy2(pth, bdir / pth.name)
    with open(bdir / "id_mapping.json", "w", encoding="utf-8") as f:
        json.dump(plan["rows"], f, ensure_ascii=False, indent=1)

    # 1) FAQ本体
    def lists():
        if "faqs" in state.faq_data and isinstance(state.faq_data["faqs"], list):
            yield state.faq_data["faqs"]
        else:
            for v in state.faq_data.values():
                if isinstance(v, list):
                    yield v
    n_faq = 0
    for container in lists():
        for it in container:
            if not isinstance(it, dict):
                continue
            oid = it.get("id") or it.get("faq_id")
            r = by_old.get(oid)
            if not r:
                continue
            it["voice_category"] = r["voice"]
            old_cat = (it.get("category") or "").strip()
            if old_cat and old_cat != r["category"]:
                it.setdefault("legacy_category", old_cat)   # 元のカテゴリ（2回目の変換でも最初の値を残す）
            it["category"] = r["category"]                  # カテゴリは選んだ分類名（新規作成と同じ）
            if oid in mapping:
                it.setdefault("legacy_id", oid)   # 2回目の変換でも、最初の旧IDを残す
                if "faq_id" in it and "id" not in it:
                    it["faq_id"] = mapping[oid]
                else:
                    it["id"] = mapping[oid]
                    it.pop("faq_id", None)
                n_faq += 1
    save_faq_file(state.faq_data)

    # 2) クリックログ（CSV: timestamp, type, query, result_id）
    def fix_click(line):
        try:
            row = next(csv.reader([line]))
        except Exception:
            return line
        if len(row) >= 4 and row[1].strip() == "faq" and row[3].strip() in mapping:
            row[3] = mapping[row[3].strip()]
            buf = io.StringIO(); csv.writer(buf).writerow(row)
            return buf.getvalue().replace("\r\n", "\n") if not line.endswith("\r\n") else buf.getvalue()
        return line
    n_click = _rewrite_lines(SEARCH_LOG_PATH, fix_click)

    # 3) 参考になった／ならなかった
    def fix_fb(line):
        try:
            d = json.loads(line)
        except Exception:
            return line
        if d.get("type") == "faq" and d.get("id") in mapping:
            d["id"] = mapping[d["id"]]
            return json.dumps(d, ensure_ascii=False) + "\n"
        return line
    n_fb = _rewrite_lines(FEEDBACK_PATH, fix_fb)

    # 4) FAQの変更履歴（過去の履歴を新しいIDに付け替え、ID変更の記録を足す）
    n_hist = 0
    try:
        hist = {"history": []}
        if FAQ_HISTORY_PATH.exists():
            with open(FAQ_HISTORY_PATH, "r", encoding="utf-8") as f:
                hist = json.load(f)
        for e in hist.get("history", []):
            if e.get("faq_id") in mapping:
                e["faq_id"] = mapping[e["faq_id"]]; n_hist += 1
        now = datetime.now(timezone.utc).isoformat()
        for oid, nid in mapping.items():
            hist.setdefault("history", []).append({"faq_id": nid, "action": "id_change", "changed_by": changed_by,
                                                   "timestamp": now, "changes": {"id": {"before": oid, "after": nid}}})
        _write_json_atomic(FAQ_HISTORY_PATH, hist)
    except Exception as e:
        print(f"⚠️ FAQ history rewrite failed: {e}")

    # 5) 精度計測の手動の問題（正解のFAQ）
    n_eval = 0
    cases = _read_json_list(EVAL_CASES_PATH)
    for c in cases:
        if c.get("type") == "faq" and isinstance(c.get("expected"), list):
            new = [mapping.get(str(x), x) for x in c["expected"]]
            if new != c["expected"]:
                c["expected"] = new; n_eval += 1
    if n_eval:
        _write_json_atomic(EVAL_CASES_PATH, cases)

    print(f"🔢 FAQ ID migration: faq={n_faq} click={n_click} feedback={n_fb} history={n_hist} eval={n_eval} backup={bdir}")
    return {"faq": n_faq, "click_logs": n_click, "feedback": n_fb, "history": n_hist, "eval_cases": n_eval,
            "backup_dir": str(bdir.relative_to(DATA_DIR)) if str(bdir).startswith(str(DATA_DIR)) else str(bdir)}

@app.get("/admin/api/faq/id_migration/export", dependencies=[Depends(verify_admin)])
async def export_faq_id_migration():
    """ID一括変換用のCSV（Excelで開けるよう BOM付きUTF-8）。今のIDの順に並べる"""
    await state.ensure_faq_loaded()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(FAQ_MIGRATION_COLUMNS)
    for it in sorted(state.faq_items_flat, key=lambda x: _natural_key(x.get("id", ""))):
        voice, cat = _guess_faq_class(it)
        w.writerow([it.get("id", ""), it.get("language", ""), it.get("category", ""),
                    (it.get("question", "") or "").replace("\n", " "), voice, cat])
    data = ("\ufeff" + buf.getvalue()).encode("utf-8")
    return StreamingResponse(io.BytesIO(data), media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": "attachment; filename=faq_id_migration.csv"})

def _decode_csv_upload(raw: bytes) -> str:
    """ExcelでCSV保存すると Shift_JIS になることがあるので、UTF-8 → Shift_JIS(cp932) の順に読む"""
    for enc in ("utf-8-sig", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise HTTPException(400, "CSVの文字コードを読み取れません（UTF-8 か Shift_JIS で保存してください）")

@app.post("/admin/api/faq/id_migration/preview", dependencies=[Depends(verify_admin)])
async def preview_faq_id_migration(file: UploadFile = File(...)):
    """記入したCSVを確認する（何も書き換えない）"""
    await state.ensure_faq_loaded()
    plan = _plan_faq_id_migration(_read_migration_csv(_decode_csv_upload(await file.read())))
    out = {k: plan[k] for k in ("rows", "errors", "untouched", "token", "total_faq")}
    out["changes"] = len(plan["mapping"])
    return out

@app.post("/admin/api/faq/id_migration/execute", dependencies=[Depends(verify_admin)])
async def execute_faq_id_migration(background_tasks: BackgroundTasks, token: str = Query(...), file: UploadFile = File(...)):
    """確認した内容でID一括変換を実行する。確認の後にFAQが変わっていたら実行しない"""
    await state.ensure_faq_loaded()
    raw = await file.read()
    plan = _plan_faq_id_migration(_read_migration_csv(_decode_csv_upload(raw)))
    if plan["errors"]:
        raise HTTPException(400, "CSVに誤りがあるため実行できません（確認画面で内容を直してください）")
    if plan["token"] != token:
        raise HTTPException(409, "確認の後にFAQが追加・変更されたため実行を止めました。もう一度「確認」からやり直してください")
    if not plan["mapping"] and not plan["rows"]:
        raise HTTPException(400, "変換するFAQがありません")
    result = _execute_faq_id_migration(plan, changed_by="admin")
    background_tasks.add_task(reload_faq_data)
    return {"status": "done", "result": result, "rows": plan["rows"]}

@app.post("/admin/api/faq/item", dependencies=[Depends(verify_admin)])
async def create_faq_item(item: dict, background_tasks: BackgroundTasks):
    """FAQ新規作成（管理画面）"""
    faq_id = await _create_faq_item_internal(item, changed_by="admin")
    background_tasks.add_task(reload_faq_data)
    return {"status": "created", "id": faq_id}

@app.patch("/admin/api/faq/item/{item_id}", dependencies=[Depends(verify_admin)])
async def update_faq_item(item_id: str, item: dict, background_tasks: BackgroundTasks):
    """FAQ更新（管理画面）"""
    await _update_faq_item_internal(item_id, item, changed_by="admin")
    background_tasks.add_task(reload_faq_data)
    return {"status": "updated", "id": item_id}

@app.delete("/admin/api/faq/item/{item_id}", dependencies=[Depends(verify_admin)])
async def delete_faq_item(item_id: str, background_tasks: BackgroundTasks):
    """FAQ削除（管理画面）"""
    await _delete_faq_item_internal(item_id, changed_by="admin")
    background_tasks.add_task(reload_faq_data)
    return {"status": "deleted", "id": item_id}

@app.delete("/admin/api/faq/all", dependencies=[Depends(verify_admin)])
async def delete_all_faqs(background_tasks: BackgroundTasks):
    """FAQ一括削除"""
    print("🗑️ FAQ bulk delete requested")
    await state.ensure_faq_loaded()
    
    # faqs配列形式
    if "faqs" in state.faq_data and isinstance(state.faq_data["faqs"], list):
        count = len(state.faq_data["faqs"])
        state.faq_data["faqs"] = []
        print(f"✅ Deleted {count} FAQs (faqs array format)")
    else:
        # カテゴリ辞書形式
        count = sum(len(items) for items in state.faq_data.values() if isinstance(items, list))
        for key in list(state.faq_data.keys()):
            if isinstance(state.faq_data[key], list):
                state.faq_data[key] = []
        print(f"✅ Deleted {count} FAQs (category dict format)")
    
    save_faq_file(state.faq_data)
    
    background_tasks.add_task(reload_faq_data)
    return {"status": "deleted", "count": count}

def _faq_as_doc(item: dict) -> dict:
    """FAQを動画と同じキーワード生成の形に合わせる。
    質問＝タイトル（3倍）、回答（概要）＝説明文（2倍）、手順・ヒント＝文字起こし（1倍）として数える"""
    steps = item.get("steps") if item.get("steps") is not None else item.get("answer_steps")
    steps_text = " ".join(str(x) for x in steps) if isinstance(steps, list) else str(steps or "")
    return {"video_id": str(item.get("id") or item.get("faq_id") or ""), "language": item.get("language") or "ja",
            "title": item.get("question") or "", "description": item.get("answer") or "",
            "transcript": (steps_text + " " + str(item.get("note") or "")).strip()}

def _generate_faq_keywords(items: List[dict], max_keywords: int = video_keywords.MAX_KEYWORDS) -> List[List[str]]:
    """FAQのキーワードを作る。「他のFAQにどれだけ出る語か」は、保存済みの全FAQ＋渡されたFAQで判定する。"""
    corpus: Dict[str, dict] = {}
    for i, it in enumerate(flatten_faq_data(state.faq_data or {})):
        corpus[str(it.get("id") or f"#{i}")] = _faq_as_doc(it)
    docs = [_faq_as_doc(it) for it in items]
    for i, d in enumerate(docs):
        corpus[d["video_id"] or f"new#{i}"] = d       # 同じFAQは編集中の内容で数える
    df, n = video_keywords.build_df(corpus.values())
    return [video_keywords.generate(d, df, n, max_keywords) for d in docs]

@app.post("/admin/api/faq/generate-keywords", dependencies=[Depends(verify_admin)])
async def generate_faq_keywords(body: dict):
    """FAQのキーワードを自動生成して返す（保存はしない。画面で確認・修正してから保存する）。
    body: {"items": [{"id","language","question","answer","steps","note"}, ...]}"""
    items = body.get("items")
    if not isinstance(items, list) or not items:
        raise HTTPException(400, "items（FAQの配列）を指定してください")
    if len(items) > 5000:
        raise HTTPException(400, "一度に生成できるのは5000件までです")
    await state.ensure_faq_loaded()
    items = [v if isinstance(v, dict) else {} for v in items]
    t0 = time.time()
    try:
        result = await asyncio.to_thread(_generate_faq_keywords, items)
    except Exception as e:
        print(f"❌ FAQ keyword generation failed: {e}")
        raise HTTPException(500, f"キーワードの生成に失敗しました: {e}")
    method = "日本語解析" if ja_text.available() else "簡易方式（日本語解析が使えないため）"
    print(f"🏷️ Generated FAQ keywords: {len(items)} items, {method}, {time.time() - t0:.1f}s")
    return {"keywords": result, "method": method}

def _kw_empty(item: dict) -> bool:
    return not video_keywords.clean_keywords(item.get("keywords"))

def _faq_raw_items(data: dict) -> List[dict]:
    """faq.json の中のFAQ本体（保存される辞書そのもの）を形式A・Bどちらでも列挙する"""
    if isinstance(data.get("faqs"), list):
        return [x for x in data["faqs"] if isinstance(x, dict)]
    out = []
    for k, v in data.items():
        if k != "meta" and isinstance(v, list):
            out += [x for x in v if isinstance(x, dict)]
    return out

@app.post("/admin/api/faq/generate-keywords/missing", dependencies=[Depends(verify_admin)])
async def generate_missing_faq_keywords(background_tasks: BackgroundTasks):
    """キーワードが無いFAQすべてにキーワードを作って保存する（キーワードがあるFAQは変更しない）"""
    await state.ensure_faq_loaded()
    targets = [it for it in _faq_raw_items(state.faq_data) if _kw_empty(it)]
    if not targets:
        return {"status": "nothing", "target": 0, "generated": 0}
    t0 = time.time()
    try:
        gen = await asyncio.to_thread(_generate_faq_keywords, targets)
    except Exception as e:
        print(f"❌ FAQ bulk keyword generation failed: {e}")
        raise HTTPException(500, f"キーワードの生成に失敗しました（データは変更していません）: {e}")
    made = 0
    for it, kws in zip(targets, gen):
        if kws:
            it["keywords"] = kws
            made += 1
    if made:
        save_faq_file(state.faq_data)
        background_tasks.add_task(reload_faq_data)
    method = "日本語解析" if ja_text.available() else "簡易方式（日本語解析が使えないため）"
    print(f"🏷️ FAQ bulk keywords: {made}/{len(targets)} generated, {time.time() - t0:.1f}s")
    return {"status": "ok", "target": len(targets), "generated": made, "method": method}

@app.post("/admin/api/faq/import", dependencies=[Depends(verify_admin)])
async def import_faqs(data: dict, background_tasks: BackgroundTasks):
    """FAQインポート（新規追加・更新のみ）"""
    print("📤 FAQ import requested")
    await state.ensure_faq_loaded()
    
    imported_faqs = data.get("faqs", [])
    if not isinstance(imported_faqs, list):
        print(f"❌ Invalid format: faqs is {type(imported_faqs)}")
        raise HTTPException(400, "Invalid format: 'faqs' must be an array")
    
    print(f"📋 Importing {len(imported_faqs)} FAQs")
    added_count = 0
    updated_count = 0
    touched: List[dict] = []   # 追加・更新したFAQ（キーワード自動生成の対象を選ぶため）
    
    # faqs配列形式
    if "faqs" in state.faq_data and isinstance(state.faq_data["faqs"], list):
        existing_ids = {item.get("id") for item in state.faq_data["faqs"] if isinstance(item, dict)}
        print(f"   Existing FAQ IDs: {len(existing_ids)}")
        
        for imported_item in imported_faqs:
            if not isinstance(imported_item, dict):
                continue
            
            item_id = imported_item.get("id") or imported_item.get("faq_id")
            if not item_id:
                print(f"   ⚠️ Skipping item without ID")
                continue
            
            # フィールド正規化
            normalized_item = imported_item.copy()
            if "faq_id" in normalized_item and "id" not in normalized_item:
                normalized_item["id"] = normalized_item.pop("faq_id")
            # ID一括変換より前に出力したファイル（旧ID）を取り込んだ時は、新しいIDのFAQを更新する（重複して増やさない）
            new_id = _resolve_legacy_faq_id(item_id)
            if new_id != item_id:
                normalized_item["id"] = new_id
                normalized_item.setdefault("legacy_id", item_id)
                item_id = new_id
            if "answer_steps" in normalized_item and "steps" not in normalized_item:
                normalized_item["steps"] = normalized_item.pop("answer_steps")
            
            if item_id in existing_ids:
                # 更新
                for i, existing in enumerate(state.faq_data["faqs"]):
                    if existing.get("id") == item_id:
                        # ファイルにキーワードが無く、既存のFAQにある場合は引き継ぐ（手で直したキーワードを消さないため）
                        if _kw_empty(normalized_item) and not _kw_empty(existing):
                            normalized_item["keywords"] = existing.get("keywords")
                        # ID一括変換で付けた旧ID・顧客の声分類は、ファイルに無ければ引き継ぐ
                        for _k in ("legacy_id", "voice_category"):
                            if _k in existing and _k not in normalized_item:
                                normalized_item[_k] = existing[_k]
                        state.faq_data["faqs"][i] = normalized_item
                        touched.append(normalized_item)
                        updated_count += 1
                        print(f"   ✏️ Updated: {item_id}")
                        break
            else:
                # 新規追加
                state.faq_data["faqs"].append(normalized_item)
                touched.append(normalized_item)
                added_count += 1
                print(f"   ➕ Added: {item_id}")
    else:
        # カテゴリ辞書形式への対応
        for imported_item in imported_faqs:
            if not isinstance(imported_item, dict):
                continue
            
            item_id = imported_item.get("id")
            if not item_id:
                continue
            
            category = imported_item.get("category", "その他")
            
            # カテゴリが存在しない場合は作成
            if category not in state.faq_data:
                state.faq_data[category] = []
            
            # 既存チェック
            found = False
            if isinstance(state.faq_data[category], list):
                for i, existing in enumerate(state.faq_data[category]):
                    if existing.get("id") == item_id:
                        if _kw_empty(imported_item) and not _kw_empty(existing):
                            imported_item["keywords"] = existing.get("keywords")
                        state.faq_data[category][i] = imported_item
                        touched.append(imported_item)
                        updated_count += 1
                        found = True
                        break
            
            if not found:
                state.faq_data[category].append(imported_item)
                touched.append(imported_item)
                added_count += 1
    
    # キーワードが無いFAQは自動生成する（失敗しても取り込み自体は続ける）
    kw_generated = 0
    kw_error = None
    need_kw = [it for it in touched if _kw_empty(it)]
    if need_kw:
        try:
            gen = await asyncio.to_thread(_generate_faq_keywords, need_kw)
            for it, kws in zip(need_kw, gen):
                if kws:
                    it["keywords"] = kws
                    kw_generated += 1
        except Exception as e:
            kw_error = str(e)
            print(f"⚠️ FAQ keyword generation during import failed (imported without keywords): {e}")
    
    save_faq_file(state.faq_data)
    
    background_tasks.add_task(reload_faq_data)
    return {
        "status": "imported",
        "added": added_count,
        "updated": updated_count,
        "total": added_count + updated_count,
        "keywords_generated": kw_generated,
        "keywords_error": kw_error,
    }

@app.get("/admin/api/faq/export", dependencies=[Depends(verify_admin)])
async def export_faqs():
    """FAQエクスポート"""
    print("📥 FAQ export requested")
    await state.ensure_faq_loaded()
    
    # フィールド名を元に戻す関数
    def normalize_for_export(faq):
        """エクスポート用にフィールド名を元に戻す"""
        exported_faq = faq.copy()
        
        # id → faq_id
        if "id" in exported_faq:
            exported_faq["faq_id"] = exported_faq.pop("id")
        
        # steps → answer_steps
        if "steps" in exported_faq:
            exported_faq["answer_steps"] = exported_faq.pop("steps")
        
        return exported_faq
    
    # faqs配列形式で返す
    if "faqs" in state.faq_data and isinstance(state.faq_data["faqs"], list):
        # 各FAQのフィールド名を元に戻す
        exported_faqs = [normalize_for_export(faq) for faq in state.faq_data["faqs"]]
        
        export_data = {
            "meta": state.faq_data.get("meta", {}),
            "faqs": exported_faqs
        }
        print(f"✅ Exporting {len(exported_faqs)} FAQs (faqs array format)")
    else:
        # カテゴリ辞書形式をfaqs配列形式に変換
        all_faqs = []
        for category, items in state.faq_data.items():
            if isinstance(items, list):
                all_faqs.extend(items)
        
        # 各FAQのフィールド名を元に戻す
        exported_faqs = [normalize_for_export(faq) for faq in all_faqs]
        
        import time
        export_data = {
            "meta": {
                "exported_at": time.time(),
                "count": len(exported_faqs)
            },
            "faqs": exported_faqs
        }
        print(f"✅ Exporting {len(exported_faqs)} FAQs (category dict format)")
    
    return export_data

@app.get("/admin/api/faq/export/template", dependencies=[Depends(verify_admin)])
async def export_faq_template():
    """
    新規追加・更新用の空テンプレートJSONをエクスポート
    項目（キー）のみ入ったサンプル1件を含む、記入用フォーマット
    """
    print("📄 FAQ template export requested")

    template_data = {
        "meta": {
            "description": "このファイルはFAQインポート用のテンプレートです。faqsの配列にFAQを追加してインポートしてください。",
            "note_id": "id を指定すると更新、省略すると新規作成（自動採番）されます。",
            "note_language": "language は ja または en を指定してください。"
        },
        "faqs": [
            {
                "id": "",
                "category": "",
                "language": "ja",
                "question": "",
                "answer": "",
                "steps": [
                    ""
                ],
                "note": "",
                "keywords": [
                    ""
                ]
            }
        ]
    }

    return template_data



# ============================================
# ç®¡ç†API - å‹•ç”»ãƒ‡ãƒ¼ã‚¿
# ============================================

@app.get("/admin/api/videos", dependencies=[Depends(verify_admin)])
async def get_videos():
    """å‹•ç”»ãƒ‡ãƒ¼ã‚¿ä¸€è¦§å–å¾—"""
    if not DATA_PATH.exists():
        return []
    
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        videos = json.load(f)
    
    return videos

@app.post("/admin/api/videos", dependencies=[Depends(verify_admin)])
async def create_video(video_data: dict, background_tasks: BackgroundTasks):
    """å‹•ç”»ãƒ‡ãƒ¼ã‚¿ä½œæˆ"""
    videos = []
    if DATA_PATH.exists():
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            videos = json.load(f)
    
    videos.append(video_data)
    
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(videos, f, ensure_ascii=False, indent=2)
    
    background_tasks.add_task(reload_video_data)
    return {"status": "created", "video_id": video_data.get("video_id")}

@app.patch("/admin/api/videos/{video_id}", dependencies=[Depends(verify_admin)])
async def update_video(video_id: str, video_data: dict, background_tasks: BackgroundTasks):
    """å‹•ç”»ãƒ‡ãƒ¼ã‚¿æ›´æ–°"""
    if not DATA_PATH.exists():
        raise HTTPException(404, "Data file not found")
    
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        videos = json.load(f)
    
    found = False
    for i, video in enumerate(videos):
        if video.get("video_id") == video_id:
            videos[i] = video_data
            found = True
            break
    
    if not found:
        raise HTTPException(404, f"Video '{video_id}' not found")
    
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(videos, f, ensure_ascii=False, indent=2)
    
    background_tasks.add_task(reload_video_data)
    return {"status": "updated", "video_id": video_id}

@app.put("/admin/api/videos", dependencies=[Depends(verify_admin)])
async def update_videos(videos: List[dict], background_tasks: BackgroundTasks):
    """動画データ一括更新（言語タグ編集用）"""
    print(f"💾 Updating videos: {len(videos)} items")
    for v in videos:
        if isinstance(v, dict) and "keywords" in v:
            v["keywords"] = video_keywords.clean_keywords(v.get("keywords"))   # 空・重複・形式の違いを整える
    
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(videos, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Videos saved successfully")
    
    # FAISSインデックスを再構築
    background_tasks.add_task(reload_video_data)
    
    return {"status": "ok", "count": len(videos)}

def _generate_video_keywords(items: List[dict], max_keywords: int) -> List[List[str]]:
    """渡された動画のキーワードを作る。「他の動画にどれだけ出る語か」は、保存済みの全動画＋渡された動画で判定する。"""
    corpus: Dict[str, dict] = {}
    if DATA_PATH.exists():
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            for i, v in enumerate(json.load(f)):
                if isinstance(v, dict):
                    corpus[str(v.get("video_id") or f"#{i}")] = v
    for i, v in enumerate(items):
        corpus[str(v.get("video_id") or f"new#{i}")] = v      # 同じ動画は編集中の内容で数える
    df, n = video_keywords.build_df(corpus.values())
    return [video_keywords.generate(v, df, n, max_keywords) for v in items]

@app.post("/admin/api/videos/generate-keywords", dependencies=[Depends(verify_admin)])
async def generate_video_keywords(body: dict):
    """動画のキーワードを自動生成して返す（保存はしない。画面で確認・修正してから保存する）。
    body: {"items": [{"video_id", "language", "title", "description", "transcript"}, ...], "max": 10}"""
    items = body.get("items")
    if not isinstance(items, list) or not items:
        raise HTTPException(400, "items（動画の配列）を指定してください")
    if len(items) > 5000:
        raise HTTPException(400, "一度に生成できるのは5000件までです")
    items = [v if isinstance(v, dict) else {} for v in items]
    max_kw = max(1, min(int(body.get("max") or video_keywords.MAX_KEYWORDS), 30))
    t0 = time.time()
    try:
        result = await asyncio.to_thread(_generate_video_keywords, items, max_kw)
    except Exception as e:
        print(f"❌ Keyword generation failed: {e}")
        raise HTTPException(500, f"キーワードの生成に失敗しました: {e}")
    method = "日本語解析" if ja_text.available() else "簡易方式（日本語解析が使えないため）"
    print(f"🏷️ Generated video keywords: {len(items)} items, {method}, {time.time() - t0:.1f}s")
    return {"keywords": result, "method": method}

@app.delete("/admin/api/videos/{video_id}", dependencies=[Depends(verify_admin)])
async def delete_video(video_id: str, background_tasks: BackgroundTasks):
    """å‹•ç”»ãƒ‡ãƒ¼ã‚¿å‰Šé™¤"""
    if not DATA_PATH.exists():
        raise HTTPException(404, "Data file not found")
    
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        videos = json.load(f)
    
    found = False
    for i, video in enumerate(videos):
        if video.get("video_id") == video_id:
            del videos[i]
            found = True
            break
    
    if not found:
        raise HTTPException(404, f"Video '{video_id}' not found")
    
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(videos, f, ensure_ascii=False, indent=2)
    
    background_tasks.add_task(reload_video_data)
    return {"status": "deleted", "video_id": video_id}

@app.post("/admin/api/videos/bulk-delete", dependencies=[Depends(verify_admin)])
async def bulk_delete_videos(request_data: dict, background_tasks: BackgroundTasks):
    """å‹•ç”»ãƒ‡ãƒ¼ã‚¿ä¸€æ‹¬å‰Šé™¤"""
    video_ids = request_data.get("video_ids", [])
    
    if not video_ids:
        raise HTTPException(400, "video_ids is required")
    
    if not DATA_PATH.exists():
        raise HTTPException(404, "Data file not found")
    
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        videos = json.load(f)
    
    # å‰Šé™¤å¯¾è±¡ä»¥å¤–ã‚’æ®‹ã™
    filtered_videos = [v for v in videos if v.get('video_id') not in video_ids]
    
    # noç•ªå·ã‚’æŒ¯ã‚Šç›´ã—
    for i, video in enumerate(filtered_videos, 1):
        video['no'] = i
    
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(filtered_videos, f, ensure_ascii=False, indent=2)
    
    background_tasks.add_task(reload_video_data)
    
    return {
        "status": "success",
        "deleted_count": len(video_ids),
        "remaining_count": len(filtered_videos)
    }

@app.post("/admin/api/videos/delete-all", dependencies=[Depends(verify_admin)])
@app.delete("/admin/api/videos/all", dependencies=[Depends(verify_admin)])
async def delete_all_videos(background_tasks: BackgroundTasks):
    """data.jsonå…¨å‰Šé™¤ï¼ˆå®Œå…¨ãƒªã‚»ãƒƒãƒˆï¼‰"""
    if not DATA_PATH.exists():
        # data.jsonãŒãªã„å ´åˆã‚‚ç©ºé…åˆ—ã‚’ä½œæˆ
        with open(DATA_PATH, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=2)
        return {
            "status": "success",
            "message": "Data file created as empty array"
        }
    
    # ç©ºã®é…åˆ—ã§ä¸Šæ›¸ã
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump([], f, ensure_ascii=False, indent=2)
    
    background_tasks.add_task(reload_video_data)
    
    return {
        "status": "success",
        "message": "All video data deleted"
    }

@app.post("/admin/api/videos/import", dependencies=[Depends(verify_admin)])
async def import_videos(import_data: dict, background_tasks: BackgroundTasks):
    """å‹•ç”»ãƒ‡ãƒ¼ã‚¿ã‚¤ãƒ³ãƒãƒ¼ãƒˆ"""
    mode = import_data.get("mode", "merge")
    new_data = import_data.get("data", [])
    
    if not isinstance(new_data, list):
        raise HTTPException(400, "Invalid data format")
    
    added = 0
    updated = 0
    
    if mode == "replace":
        # å…¨ä½“ç½®æ›
        with open(DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(new_data, f, ensure_ascii=False, indent=2)
        added = len(new_data)
    else:
        # å·®åˆ†ãƒžãƒ¼ã‚¸
        existing_videos = []
        if DATA_PATH.exists():
            with open(DATA_PATH, "r", encoding="utf-8") as f:
                existing_videos = json.load(f)
        
        existing_ids = {v.get("video_id"): i for i, v in enumerate(existing_videos)}
        
        for new_video in new_data:
            video_id = new_video.get("video_id")
            if video_id in existing_ids:
                existing_videos[existing_ids[video_id]] = new_video
                updated += 1
            else:
                existing_videos.append(new_video)
                added += 1
        
        with open(DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(existing_videos, f, ensure_ascii=False, indent=2)
    
    background_tasks.add_task(reload_video_data)
    return {"status": "imported", "added": added, "updated": updated}

# reload_video_data defined above

# ============================================
# ç®¡ç†API - YouTubeæ–‡å­—èµ·ã“ã—
# ============================================

@app.post("/admin/api/youtube/fetch", dependencies=[Depends(verify_admin)])
async def fetch_youtube_videos(request_data: dict):
    """YouTubeãƒãƒ£ãƒ³ãƒãƒ«ã‹ã‚‰å‹•ç”»ãƒªã‚¹ãƒˆã‚’å–å¾—"""
    try:
        from googleapiclient.discovery import build
        
        api_key = os.getenv("YOUTUBE_API_KEY")
        if not api_key:
            raise HTTPException(400, "YOUTUBE_API_KEY environment variable not set")
        
        channel_url = request_data.get("channel_url", "")
        max_results = request_data.get("max_results", 50)
        
        # ãƒãƒ£ãƒ³ãƒãƒ«IDã‚’æŠ½å‡º
        channel_id = None
        if "/c/" in channel_url or "/channel/" in channel_url or "/@" in channel_url:
            # ãƒãƒ£ãƒ³ãƒãƒ«åã‹ã‚‰IDã‚’å–å¾—ã™ã‚‹å¿…è¦ãŒã‚ã‚‹
            # ç°¡ç•¥åŒ–ã®ãŸã‚ã€ãƒ¦ãƒ¼ã‚¶ãƒ¼ã«ãƒãƒ£ãƒ³ãƒãƒ«IDã‚’ç›´æŽ¥å…¥åŠ›ã—ã¦ã‚‚ã‚‰ã†æ–¹å¼ã‚‚æ¤œè¨Ž
            parts = channel_url.rstrip('/').split('/')
            channel_name = parts[-1]
            
            youtube = build('youtube', 'v3', developerKey=api_key)
            
            # ãƒãƒ£ãƒ³ãƒãƒ«åã‹ã‚‰æ¤œç´¢
            search_response = youtube.search().list(
                q=channel_name,
                type='channel',
                part='id',
                maxResults=1
            ).execute()
            
            if search_response.get('items'):
                channel_id = search_response['items'][0]['id']['channelId']
        else:
            raise HTTPException(400, "Invalid channel URL format")
        
        if not channel_id:
            raise HTTPException(404, "Channel not found")
        
        # ãƒãƒ£ãƒ³ãƒãƒ«ã®ã‚¢ãƒƒãƒ—ãƒ­ãƒ¼ãƒ‰ãƒ—ãƒ¬ã‚¤ãƒªã‚¹ãƒˆIDã‚’å–å¾—
        youtube = build('youtube', 'v3', developerKey=api_key)
        channel_response = youtube.channels().list(
            id=channel_id,
            part='contentDetails'
        ).execute()
        
        if not channel_response.get('items'):
            raise HTTPException(404, "Channel not found")
        
        uploads_playlist_id = channel_response['items'][0]['contentDetails']['relatedPlaylists']['uploads']
        
        # ãƒ—ãƒ¬ã‚¤ãƒªã‚¹ãƒˆã‹ã‚‰å‹•ç”»ã‚’å–å¾—
        videos = []
        next_page_token = None
        
        while len(videos) < max_results:
            playlist_response = youtube.playlistItems().list(
                playlistId=uploads_playlist_id,
                part='snippet',
                maxResults=min(50, max_results - len(videos)),
                pageToken=next_page_token
            ).execute()
            
            for item in playlist_response.get('items', []):
                snippet = item['snippet']
                video_id = snippet['resourceId']['videoId']
                
                videos.append({
                    'video_id': video_id,
                    'title': snippet['title'],
                    'description': snippet['description'],
                    'thumbnail': snippet['thumbnails'].get('high', {}).get('url', ''),
                    'url': f'https://www.youtube.com/watch?v={video_id}',
                    'published_at': snippet['publishedAt']
                })
            
            next_page_token = playlist_response.get('nextPageToken')
            if not next_page_token:
                break
        
        return {
            'status': 'success',
            'channel_id': channel_id,
            'videos': videos,
            'total': len(videos)
        }
        
    except Exception as e:
        raise HTTPException(500, f"Failed to fetch YouTube videos: {str(e)}")

@app.post("/admin/api/youtube/transcribe", dependencies=[Depends(verify_admin)])
async def transcribe_youtube_video(request_data: dict, background_tasks: BackgroundTasks):
    """YouTubeå‹•ç”»ã‚’æ–‡å­—èµ·ã“ã—"""
    try:
        video_id = request_data.get("video_id")
        if not video_id:
            raise HTTPException(400, "video_id is required")
        
        # æ—¢å­˜ã®data.jsonã‚’èª­ã¿è¾¼ã¿
        existing_videos = []
        if DATA_PATH.exists():
            with open(DATA_PATH, "r", encoding="utf-8") as f:
                existing_videos = json.load(f)
        
        # æ—¢ã«å­˜åœ¨ã™ã‚‹ã‹ãƒã‚§ãƒƒã‚¯
        for video in existing_videos:
            if video.get('video_id') == video_id:
                return {
                    'status': 'already_exists',
                    'message': 'Video already transcribed',
                    'video_id': video_id
                }
        
        # ãƒãƒƒã‚¯ã‚°ãƒ©ã‚¦ãƒ³ãƒ‰ã§æ–‡å­—èµ·ã“ã—å‡¦ç†
        background_tasks.add_task(process_transcription, video_id, request_data)
        
        return {
            'status': 'processing',
            'message': 'Transcription started in background',
            'video_id': video_id
        }
        
    except Exception as e:
        raise HTTPException(500, f"Failed to start transcription: {str(e)}")

@app.post("/admin/api/youtube/sync", dependencies=[Depends(verify_admin)])
async def sync_with_youtube(request_data: dict):
    """YouTubeãƒãƒ£ãƒ³ãƒãƒ«ã¨data.jsonã‚’åŒæœŸï¼ˆå·®åˆ†æ¤œå‡ºï¼‰"""
    try:
        from googleapiclient.discovery import build
        
        api_key = os.getenv("YOUTUBE_API_KEY")
        if not api_key:
            raise HTTPException(400, "YOUTUBE_API_KEY environment variable not set")
        
        channel_url = request_data.get("channel_url", "")
        
        # ãƒãƒ£ãƒ³ãƒãƒ«IDã‚’æŠ½å‡º
        channel_id = None
        if "/c/" in channel_url or "/channel/" in channel_url or "/@" in channel_url:
            parts = channel_url.rstrip('/').split('/')
            channel_name = parts[-1]
            
            youtube = build('youtube', 'v3', developerKey=api_key)
            
            search_response = youtube.search().list(
                q=channel_name,
                type='channel',
                part='id',
                maxResults=1
            ).execute()
            
            if search_response.get('items'):
                channel_id = search_response['items'][0]['id']['channelId']
        
        if not channel_id:
            raise HTTPException(404, "Channel not found")
        
        # ãƒãƒ£ãƒ³ãƒãƒ«ã®å…¨å‹•ç”»ã‚’å–å¾—
        youtube = build('youtube', 'v3', developerKey=api_key)
        channel_response = youtube.channels().list(
            id=channel_id,
            part='contentDetails'
        ).execute()
        
        if not channel_response.get('items'):
            raise HTTPException(404, "Channel not found")
        
        uploads_playlist_id = channel_response['items'][0]['contentDetails']['relatedPlaylists']['uploads']
        
        # ãƒ—ãƒ¬ã‚¤ãƒªã‚¹ãƒˆã‹ã‚‰å…¨å‹•ç”»ã‚’å–å¾—
        youtube_videos = []
        next_page_token = None
        
        while True:
            playlist_response = youtube.playlistItems().list(
                playlistId=uploads_playlist_id,
                part='snippet',
                maxResults=50,
                pageToken=next_page_token
            ).execute()
            
            for item in playlist_response.get('items', []):
                snippet = item['snippet']
                video_id = snippet['resourceId']['videoId']
                
                youtube_videos.append({
                    'video_id': video_id,
                    'title': snippet['title'],
                    'description': snippet['description'],
                    'thumbnail': snippet['thumbnails'].get('high', {}).get('url', ''),
                    'url': f'https://www.youtube.com/watch?v={video_id}',
                    'published_at': snippet['publishedAt']
                })
            
            next_page_token = playlist_response.get('nextPageToken')
            if not next_page_token:
                break
        
        # æ—¢å­˜ã®data.jsonã‚’èª­ã¿è¾¼ã¿
        existing_videos = []
        if DATA_PATH.exists():
            with open(DATA_PATH, "r", encoding="utf-8") as f:
                existing_videos = json.load(f)
        
        # å·®åˆ†ã‚’è¨ˆç®—
        youtube_ids = set(v['video_id'] for v in youtube_videos)
        existing_ids = set(v.get('video_id') for v in existing_videos)
        
        # YouTubeã«ã‚ã‚‹ãŒã€data.jsonã«ãªã„ï¼ˆè¿½åŠ ã™ã¹ãå‹•ç”»ï¼‰
        missing_in_data = [v for v in youtube_videos if v['video_id'] not in existing_ids]
        
        # data.jsonã«ã‚ã‚‹ãŒã€YouTubeã«ãªã„ï¼ˆå‰Šé™¤ã™ã¹ãå‹•ç”»ï¼‰
        missing_in_youtube = [v for v in existing_videos if v.get('video_id') not in youtube_ids]
        
        return {
            'status': 'success',
            'total_youtube': len(youtube_videos),
            'total_data': len(existing_videos),
            'missing_in_data': missing_in_data,
            'missing_in_youtube': missing_in_youtube,
            'youtube_ids': list(youtube_ids),
            'existing_ids': list(existing_ids)
        }
        
    except Exception as e:
        raise HTTPException(500, f"Failed to sync with YouTube: {str(e)}")

@app.post("/admin/api/youtube/cleanup", dependencies=[Depends(verify_admin)])
async def cleanup_orphaned_videos(request_data: dict, background_tasks: BackgroundTasks):
    """YouTubeã«å­˜åœ¨ã—ãªã„å‹•ç”»ã‚’data.jsonã‹ã‚‰å‰Šé™¤"""
    try:
        video_ids_to_delete = request_data.get("video_ids", [])
        
        if not video_ids_to_delete:
            raise HTTPException(400, "video_ids is required")
        
        if not DATA_PATH.exists():
            raise HTTPException(404, "Data file not found")
        
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            videos = json.load(f)
        
        # å‰Šé™¤å¯¾è±¡ä»¥å¤–ã®å‹•ç”»ã‚’æ®‹ã™
        filtered_videos = [v for v in videos if v.get('video_id') not in video_ids_to_delete]
        
        # noç•ªå·ã‚’æŒ¯ã‚Šç›´ã—
        for i, video in enumerate(filtered_videos, 1):
            video['no'] = i
        
        with open(DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(filtered_videos, f, ensure_ascii=False, indent=2)
        
        background_tasks.add_task(reload_video_data)
        
        return {
            'status': 'success',
            'deleted_count': len(video_ids_to_delete),
            'remaining_count': len(filtered_videos)
        }
        
    except Exception as e:
        raise HTTPException(500, f"Failed to cleanup: {str(e)}")

async def process_transcription(video_id: str, video_data: dict):
    """æ–‡å­—èµ·ã“ã—å‡¦ç†ï¼ˆãƒãƒƒã‚¯ã‚°ãƒ©ã‚¦ãƒ³ãƒ‰ï¼‰- yt-dlp Pythonãƒ©ã‚¤ãƒ–ãƒ©ãƒªä½¿ç”¨"""
    import tempfile
    import os
    import yt_dlp
    
    audio_path = None
    
    try:
        print(f"[INFO] Starting transcription for {video_id}: {video_data.get('title', '')}")
        
        # 1. éŸ³å£°ãƒ€ã‚¦ãƒ³ãƒ­ãƒ¼ãƒ‰ï¼ˆyt-dlp Pythonãƒ©ã‚¤ãƒ–ãƒ©ãƒªã‚’ä½¿ç”¨ï¼‰
        temp_dir = tempfile.gettempdir()
        output_basename = f"audio_{video_id}"
        output_path = os.path.join(temp_dir, output_basename)
        video_url = f'https://www.youtube.com/watch?v={video_id}'
        
        print(f"[INFO] Downloading audio from {video_url}")
        
        # yt-dlpè¨­å®šï¼ˆbotæ¤œå‡ºå›žé¿ã‚’å«ã‚€ï¼‰
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': output_path + '.%(ext)s',
            'quiet': True,
            'no_warnings': True,
            # botæ¤œå‡ºå›žé¿: iOSã‚¯ãƒ©ã‚¤ã‚¢ãƒ³ãƒˆã‚’ä½¿ç”¨
            'extractor_args': {
                'youtube': {
                    'player_client': ['ios', 'android', 'web']
                }
            },
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '192',
            }],
            'postprocessor_args': ['-ar', '16000'],
            'prefer_ffmpeg': True,
        }
        
        # yt-dlpã§ãƒ€ã‚¦ãƒ³ãƒ­ãƒ¼ãƒ‰
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([video_url])
        except Exception as e:
            error_msg = str(e)
            print(f"[ERROR] yt-dlp download failed: {error_msg}")
            
            # botæ¤œå‡ºã‚¨ãƒ©ãƒ¼ã®åˆ¤å®š
            if 'Sign in to confirm' in error_msg or 'bot' in error_msg.lower():
                raise Exception(
                    "YouTube botæ¤œå‡º: ã“ã®å‹•ç”»ã¯ç¾åœ¨ãƒ€ã‚¦ãƒ³ãƒ­ãƒ¼ãƒ‰ã§ãã¾ã›ã‚“ã€‚"
                )
            
            raise Exception(f"yt-dlp download failed: {error_msg[:300]}")
        
        # MP3ãƒ•ã‚¡ã‚¤ãƒ«ã®å­˜åœ¨ç¢ºèª
        audio_path = output_path + '.mp3'
        if not os.path.exists(audio_path):
            raise Exception(f"Audio file not created: {audio_path}")
        
        print(f"[INFO] Audio downloaded to {audio_path}")
        
        # 2. Whisperã§æ–‡å­—èµ·ã“ã—
        try:
            import whisper
            print(f"[INFO] Loading Whisper model...")
            model = whisper.load_model("base")
            print(f"[INFO] Transcribing...")
            result = model.transcribe(audio_path, language='ja', fp16=False)
            transcript = result['text']
            print(f"[INFO] Transcription completed: {len(transcript)} characters")
        except ImportError:
            raise Exception("Whisper not installed. Please install: pip install openai-whisper")
        except Exception as e:
            raise Exception(f"Whisper transcription failed: {str(e)}")
        
        # 3. data.jsonã«è¿½åŠ 
        existing_videos = []
        if DATA_PATH.exists():
            with open(DATA_PATH, "r", encoding="utf-8") as f:
                existing_videos = json.load(f)
        
        # æ–°ã—ã„noç•ªå·ã‚’ç”Ÿæˆ
        max_no = max([v.get('no', 0) for v in existing_videos], default=0)
        
        new_video = {
            'no': max_no + 1,
            'video_id': video_id,
            'title': video_data.get('title', ''),
            'description': video_data.get('description', ''),
            'transcript': transcript,
            'url': video_data.get('url', ''),
            'thumbnail': video_data.get('thumbnail', ''),
            'status': 'completed'
        }
        
        existing_videos.append(new_video)
        
        with open(DATA_PATH, "w", encoding="utf-8") as f:
            json.dump(existing_videos, f, ensure_ascii=False, indent=2)
        
        print(f"[SUCCESS] Transcription saved for {video_id}")
        
        # å‹•ç”»ãƒ‡ãƒ¼ã‚¿å†èª­ã¿è¾¼ã¿
        await reload_video_data()
        
    except Exception as e:
        error_msg = str(e)
        print(f"[ERROR] Transcription error for {video_id}: {error_msg}")
        
        # ã‚¨ãƒ©ãƒ¼æ™‚ã‚‚data.jsonã«è¨˜éŒ²ï¼ˆstatus: failedï¼‰
        try:
            existing_videos = []
            if DATA_PATH.exists():
                with open(DATA_PATH, "r", encoding="utf-8") as f:
                    existing_videos = json.load(f)
            
            max_no = max([v.get('no', 0) for v in existing_videos], default=0)
            
            # ã‚¨ãƒ©ãƒ¼ãƒ¡ãƒƒã‚»ãƒ¼ã‚¸ã‚’åˆ†ã‹ã‚Šã‚„ã™ãå¤‰æ›
            friendly_error = error_msg
            if 'bot' in error_msg.lower() or 'Sign in to confirm' in error_msg:
                friendly_error = "YouTube botæ¤œå‡º: ã“ã®å‹•ç”»ã¯ç¾åœ¨ãƒ€ã‚¦ãƒ³ãƒ­ãƒ¼ãƒ‰ã§ãã¾ã›ã‚“ã€‚ã—ã°ã‚‰ãå¾…ã£ã¦ã‹ã‚‰å†è©¦è¡Œã—ã¦ãã ã•ã„ã€‚"
            elif 'JavaScript runtime' in error_msg:
                friendly_error = "JavaScriptå‡¦ç†ã‚¨ãƒ©ãƒ¼: ã“ã®å‹•ç”»ã¯ç‰¹æ®Šãªå‡¦ç†ãŒå¿…è¦ã§ã™ã€‚YouTube Data APIã‹ã‚‰å–å¾—ã—ãŸå‹•ç”»æƒ…å ±ã®ã¿ä¿å­˜ã•ã‚Œã¾ã™ã€‚"
            
            error_video = {
                'no': max_no + 1,
                'video_id': video_id,
                'title': video_data.get('title', ''),
                'description': video_data.get('description', ''),
                'transcript': f'æ–‡å­—èµ·ã“ã—å¤±æ•—: {friendly_error}',
                'url': video_data.get('url', ''),
                'thumbnail': video_data.get('thumbnail', ''),
                'status': 'failed'
            }
            
            existing_videos.append(error_video)
            
            with open(DATA_PATH, "w", encoding="utf-8") as f:
                json.dump(existing_videos, f, ensure_ascii=False, indent=2)
            
            print(f"[INFO] Error status saved for {video_id}")
        except Exception as save_error:
            print(f"[ERROR] Failed to save error status: {str(save_error)}")
    
    finally:
        # ä¸€æ™‚ãƒ•ã‚¡ã‚¤ãƒ«å‰Šé™¤
        if audio_path and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
                print(f"[INFO] Temporary file removed: {audio_path}")
            except Exception as cleanup_error:
                print(f"[WARNING] Failed to remove temp file: {str(cleanup_error)}")

# ============================================
# ç®¡ç†API - ãƒ­ã‚°
# ============================================

@app.get("/admin/api/logs/debug", dependencies=[Depends(verify_admin)])
async def debug_logs():
    """ログデバッグ情報（問題調査用）"""
    info = {
        "data_dir":          str(DATA_DIR),
        "search_log_path":   str(SEARCH_LOG_PATH),
        "file_exists":       SEARCH_LOG_PATH.exists(),
        "file_size_bytes":   0,
        "file_first_5_lines": [],
        "parsed_row_count":  0,
        "sample_rows":       [],
        "error":             None,
    }
    try:
        if SEARCH_LOG_PATH.exists():
            info["file_size_bytes"] = SEARCH_LOG_PATH.stat().st_size
            with open(SEARCH_LOG_PATH, "r", encoding="utf-8") as f:
                lines = f.readlines()
                info["file_first_5_lines"] = [l.rstrip() for l in lines[:5]]

        rows = parse_logs()
        info["parsed_row_count"] = len(rows)
        info["sample_rows"] = [
            {
                "dt":          r["dt"].isoformat(),
                "result_type": r["result_type"],
                "query":       r["query"],
                "result_id":   r["result_id"],
            }
            for r in rows[:5]
        ]
    except Exception as e:
        info["error"] = str(e)

    return info

@app.get("/admin/api/logs/months", dependencies=[Depends(verify_admin)])
async def get_log_months():
    """利用可能な月一覧"""
    rows   = parse_logs()
    months = sorted(set(r["dt"].strftime("%Y-%m") for r in rows), reverse=True)
    return {"months": months, "total": len(rows)}

@app.get("/admin/api/logs/summary", dependencies=[Depends(verify_admin)])
async def get_log_summary(month: str = Query(...)):
    """月別サマリー（type別集計付き）"""
    rows = parse_logs()

    day_counter   = Counter()
    faq_counter   = Counter()
    video_counter = Counter()
    faq_count     = 0
    video_count   = 0

    for r in rows:
        if r["dt"].strftime("%Y-%m") != month:
            continue
        day_counter[r["dt"].strftime("%Y-%m-%d")] += 1
        rtype = r.get("result_type", "")
        query = r.get("query", "")
        if rtype == "faq":
            faq_counter[query] += 1
            faq_count += 1
        elif rtype == "video":
            video_counter[query] += 1
            video_count += 1
        else:
            faq_counter[query] += 1

    days      = [{"day": d, "count": c} for d, c in sorted(day_counter.items())]
    top_faq   = [{"query": q, "count": c} for q, c in faq_counter.most_common(50)]
    top_video = [{"query": q, "count": c} for q, c in video_counter.most_common(50)]
    total     = sum(day_counter.values())

    return {
        "month":       month,
        "total":       total,
        "faq_count":   faq_count,
        "video_count": video_count,
        "days":        days,
        "top_faq":     top_faq,
        "top_video":   top_video,
    }


@app.get("/admin/api/logs/export", dependencies=[Depends(verify_admin)])
async def export_logs():
    """ログCSVエクスポート"""
    if not SEARCH_LOG_PATH.exists():
        raise HTTPException(404, "No logs found")
    
    # 1セルずつ読み直し、数式扱いされる値を無害化してから出力する（xl_safe参照）
    try:
        with open(SEARCH_LOG_PATH, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
    except Exception as e:
        print(f"❌ Failed to read logs for export: {e}")
        raise HTTPException(500, "ログファイルの読み込みに失敗しました")
    buf = io.StringIO()
    csv.writer(buf).writerows([[xl_safe(c) for c in row] for row in rows])
    csv_data = buf.getvalue()
    
    # Excelで開いたときに日本語が文字化けしないよう、UTF-8 BOMを付与する
    bom = "\ufeff"
    csv_bytes = (bom + csv_data).encode("utf-8")
    
    headers = {"Content-Disposition": 'attachment; filename="search_logs.csv"'}
    return StreamingResponse(
        iter([csv_bytes]),
        media_type="text/csv; charset=utf-8",
        headers=headers
    )

# ============================================
# é™çš„ãƒ•ã‚¡ã‚¤ãƒ«é…ä¿¡
# ============================================

# ãƒ•ãƒ­ãƒ³ãƒˆã‚¨ãƒ³ãƒ‰é™çš„ãƒ•ã‚¡ã‚¤ãƒ«
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")

# ç®¡ç†ç”»é¢é™çš„ãƒ•ã‚¡ã‚¤ãƒ«
app.mount("/admin/static", StaticFiles(directory=admin_path), name="admin_static")

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_index():
    """æ¤œç´¢ç”»é¢"""
    index_file = frontend_path / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>index.html not found</h1>", status_code=404)
    return index_file.read_text(encoding="utf-8")


@app.get("/debug", response_class=HTMLResponse, include_in_schema=False)
def serve_debug():
    """診断ページ"""
    debug_file = frontend_path / "debug.html"
    if not debug_file.exists():
        return HTMLResponse("<h1>debug.html not found</h1>", status_code=404)
    return debug_file.read_text(encoding="utf-8")

@app.get("/admin", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_home():
    """ç®¡ç†ç”»é¢ãƒˆãƒƒãƒ—"""
    f = admin_path / "index.html"
    if not f.exists():
        return HTMLResponse("<h1>admin index.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/admin/dashboard", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_dashboard():
    """ç®¡ç†ç”»é¢ - ãƒ€ãƒƒã‚·ãƒ¥ãƒœãƒ¼ãƒ‰"""
    f = admin_path / "dashboard.html"
    if not f.exists():
        return HTMLResponse("<h1>admin dashboard.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/admin/videos", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_videos():
    """ç®¡ç†ç”»é¢ - å‹•ç”»ãƒ‡ãƒ¼ã‚¿"""
    f = admin_path / "videos.html"
    if not f.exists():
        return HTMLResponse("<h1>admin videos.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/admin/synonyms", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_synonyms():
    """ç®¡ç†ç”»é¢ - Synonyms"""
    f = admin_path / "synonyms.html"
    if not f.exists():
        return HTMLResponse("<h1>admin synonyms.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/admin/faq", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_faq():
    """ç®¡ç†ç”»é¢ - FAQ"""
    f = admin_path / "faq.html"
    if not f.exists():
        return HTMLResponse("<h1>admin faq.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/admin/logs", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_logs():
    """ç®¡ç†ç”»é¢ - ãƒ­ã‚°"""
    f = admin_path / "logs.html"
    if not f.exists():
        return HTMLResponse("<h1>admin logs.html not found</h1>", status_code=404)

    return f.read_text(encoding="utf-8")
@app.get("/admin/files", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_files():
    """ファイル管理ページ"""
    f = admin_path / "files.html"
    if not f.exists():
        return HTMLResponse("<h1>files.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/admin/password", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_password():
    """管理画面 - パスワード変更"""
    f = admin_path / "password.html"
    if not f.exists():
        return HTMLResponse("<h1>admin password.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/admin/apikeys", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_apikeys():
    """管理画面 - 外部連携APIキー管理"""
    f = admin_path / "apikeys.html"
    if not f.exists():
        return HTMLResponse("<h1>admin apikeys.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

    return f.read_text(encoding="utf-8")

# .htmlæ‹¡å¼µå­ä»˜ãã®ãƒ«ãƒ¼ãƒˆã‚‚è¿½åŠ 
@app.get("/admin/dashboard.html", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_dashboard_html():
    """ç®¡ç†ç”»é¢ - ãƒ€ãƒƒã‚·ãƒ¥ãƒœãƒ¼ãƒ‰ (.html)"""
    f = admin_path / "dashboard.html"
    if not f.exists():
        return HTMLResponse("<h1>admin dashboard.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/admin/videos.html", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_videos_html():
    """ç®¡ç†ç”»é¢ - å‹•ç”»ãƒ‡ãƒ¼ã‚¿ (.html)"""
    f = admin_path / "videos.html"
    if not f.exists():
        return HTMLResponse("<h1>admin videos.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/admin/synonyms.html", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_synonyms_html():
    """ç®¡ç†ç”»é¢ - Synonyms (.html)"""
    f = admin_path / "synonyms.html"
    if not f.exists():
        return HTMLResponse("<h1>admin synonyms.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/admin/faq.html", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_faq_html():
    """ç®¡ç†ç”»é¢ - FAQ (.html)"""
    f = admin_path / "faq.html"
    if not f.exists():
        return HTMLResponse("<h1>admin faq.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/admin/logs.html", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_logs_html():
    """ç®¡ç†ç”»é¢ - ãƒ­ã‚° (.html)"""
    f = admin_path / "logs.html"
    if not f.exists():
        return HTMLResponse("<h1>admin logs.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

# ============================================
# æ¤œç´¢ãƒ­ã‚°APIãƒ»Synonyms APIï¼ˆè¿½åŠ ï¼‰
# ============================================

@app.post("/api/log_search")
async def log_search_api(log_data: dict):
    """
    クリックログを記録（FAQ/動画をクリックした時に呼ばれる）
    CSVフォーマット: timestamp, type, query, result_id
    """
    try:
        timestamp   = log_data.get("timestamp") or datetime.now(timezone.utc).isoformat()
        result_type = str(log_data.get("result_type") or "")
        query       = str(log_data.get("query") or "")
        result_id   = str(log_data.get("result_id") or "")
        if result_type == "faq":
            result_id = _resolve_legacy_faq_id(result_id)   # ID変換の前から開いていた画面から旧IDが届いた場合

        with open(SEARCH_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, result_type, query, result_id])

        print(f"📝 Log: type={result_type} query={query} id={result_id}")
    except Exception as e:
        print(f"⚠️ Log write failed: {e}")

    return {"status": "logged"}

@app.get("/api/ranking/faq")
async def get_faq_ranking(limit: int = 10):
    """FAQクリックランキング（CSVログから集計）。limit は最大 RANKING_MAX（100）"""
    limit = max(1, min(limit, RANKING_MAX))
    rows = parse_logs()
    counter = Counter(
        r["result_id"] for r in rows
        if r.get("result_type") == "faq" and r.get("result_id")
    )
    await state.ensure_faq_loaded()
    ranking = []
    faq_by_id = {item.get("id"): item for item in state.faq_items_flat}
    # 削除済みのFAQはとばすので、多めに見て limit 件そろえる
    for faq_id, count in counter.most_common():
        if len(ranking) >= limit:
            break
        faq_item = faq_by_id.get(faq_id)
        if faq_item:
            ranking.append({
                "id": faq_id,
                "question": faq_item.get("question", ""),
                "category": faq_item.get("category", ""),
                "click_count": count
            })
    return {"ranking": ranking}

@app.get("/api/ranking/video")
async def get_video_ranking(limit: int = 10):
    """動画クリックランキング（CSVログから集計）。limit は最大 RANKING_MAX（100）"""
    limit = max(1, min(limit, RANKING_MAX))
    rows = parse_logs()
    counter = Counter(
        r["result_id"] for r in rows
        if r.get("result_type") == "video" and r.get("result_id")
    )
    await state.ensure_video_loaded()
    ranking = []
    vid_by_id = {item.get("video_id"): item for item in state.videos}
    for video_id, count in counter.most_common():
        if len(ranking) >= limit:
            break
        video_item = vid_by_id.get(video_id)
        if video_item:
            ranking.append({
                "video_id": video_id,
                "title": video_item.get("title", ""),
                "thumbnail": video_item.get("thumbnail", ""),
                "click_count": count
            })
    return {"ranking": ranking}


# ============================================
# 検索実行ログ（検索の質の分析用）
# ============================================
# 既存のクリックログ(search_logs.csv)は「クリックされた時だけ」の記録のため、
# 「ヒットなしだった検索」「結果が出たのにクリックされなかった検索」が分かりません。
# そこで検索が落ち着いた時点（入力が止まった / Enter / 結果クリック前）で1件記録します。
#
# 形式: search_events.jsonl（1行1イベントの追記専用。書き込み途中で壊れても他の行に影響しない）
#   検索:   {"t": ISO日時(UTC), "sid": 検索ID, "q": キーワード, "f": FAQヒット数|null, "v": 動画ヒット数, "lang": "ja",
#            "cc": 国コード, "cn": 国名, "pref": 都道府県}  ※地域の3項目は2026-11-16の更新以降のみ。IPアドレスは保存しない
#   クリック: {"t": ISO日時(UTC), "sid": 検索ID, "c": "faq"|"video"}
# 検索IDで検索とクリックを結び付けて集計する。
# 注意: 個人情報の入力を避ける注意書きは画面側にあるが、キーワードは200文字までに切り詰めて保存する。

JST = timezone(timedelta(hours=9))   # 日本時間（夏時間なし）
_events_lock = threading.Lock()
_event_rate: Dict[str, List[float]] = {}
EVENT_RATE_LIMIT_PER_MIN = 120       # 同一IPからの記録上限（悪意ある大量送信でファイルが膨らむのを防ぐ）
_SID_RE = re.compile(r"^[A-Za-z0-9_-]{8,40}$")

def _event_rate_ok(ip: str) -> bool:
    now = time.time()
    hits = [t for t in _event_rate.get(ip, []) if now - t < 60]
    if len(hits) >= EVENT_RATE_LIMIT_PER_MIN:
        _event_rate[ip] = hits
        return False
    hits.append(now)
    _event_rate[ip] = hits
    if len(_event_rate) > 5000:   # メモリ肥大の防止
        _event_rate.clear()
    return True

def _append_event(obj: dict) -> None:
    line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    with _events_lock:
        with open(SEARCH_EVENTS_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")

def _to_count(v) -> Optional[int]:
    if v is None:
        return None
    try:
        return max(0, min(int(v), 100000))
    except Exception:
        return None

def _geo_fields(request: Request) -> Dict[str, str]:
    """お客様のIPから国・都道府県を調べる（IP自体は記録しない）。機能停止中は何も足さない。"""
    if os.getenv("GEOIP_ENABLED", "1") == "0":
        return {}
    try:
        return geo_ip.lookup(geo_ip.client_ip(request))
    except Exception as e:
        print(f"⚠️ Geo lookup failed: {e}")
        return {"cc": "", "cn": "", "pref": ""}

# ---------- 社内／社外の区別 ----------
# 会社のインターネット出口のIPアドレス範囲（例: 203.0.113.0/24）を登録しておき、
# 検索した人のIPがその範囲内なら「社内」として記録する。IPアドレス自体は保存しない。
# ※ /api/config は誰でも読めるため、IPアドレス範囲は別ファイル・管理者専用APIで扱う。
_internal_nets_cache: Dict[str, Any] = {"mtime": None, "nets": []}

def _load_internal_networks() -> List[Any]:
    try:
        mt = INTERNAL_NETWORKS_PATH.stat().st_mtime if INTERNAL_NETWORKS_PATH.exists() else None
        if mt != _internal_nets_cache["mtime"]:
            nets = []
            if mt is not None:
                with open(INTERNAL_NETWORKS_PATH, "r", encoding="utf-8") as f:
                    for v in (json.load(f).get("networks") or []):
                        try:
                            nets.append(ipaddress.ip_network(str(v).strip(), strict=False))
                        except ValueError:
                            print(f"⚠️ Invalid internal network ignored: {v}")
            _internal_nets_cache.update(mtime=mt, nets=nets)
    except Exception as e:
        print(f"⚠️ Internal networks read failed: {e}")
    return _internal_nets_cache["nets"]

def _net_field(request: Request) -> Dict[str, str]:
    """社内IPが登録されている時だけ "net": "in"(社内) / "out"(社外) を付ける。未登録なら何も付けない（＝未判定）"""
    nets = _load_internal_networks()
    if not nets:
        return {}
    try:
        ip = geo_ip.client_ip(request)
        if not ip:
            return {"net": ""}
        addr = ipaddress.ip_address(ip)
        return {"net": "in" if any(addr in n for n in nets if n.version == addr.version) else "out"}
    except Exception as e:
        print(f"⚠️ Internal network check failed: {e}")
        return {"net": ""}

# 社内LAN用の番号（ここに入る検索は外から見えないため、登録しても意味がない）
_LAN_NETS = [ipaddress.ip_network(x) for x in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "169.254.0.0/16", "100.64.0.0/10",
    "fc00::/7", "fe80::/10", "::1/128")]

@app.get("/admin/api/settings/internal-networks", dependencies=[Depends(verify_admin)])
async def get_internal_networks():
    data = {"networks": [], "updated_at": None}
    if INTERNAL_NETWORKS_PATH.exists():
        with open(INTERNAL_NETWORKS_PATH, "r", encoding="utf-8") as f:
            data.update(json.load(f))
    return data

@app.put("/admin/api/settings/internal-networks", dependencies=[Depends(verify_admin)])
async def put_internal_networks(body: dict):
    """社内ネットワークの登録。1行1件（IPアドレス 203.0.113.10 または範囲 203.0.113.0/24）"""
    raw = body.get("networks") or []
    if isinstance(raw, str):
        raw = re.split(r"[\s,、]+", raw)
    nets, errors = [], []
    for v in raw:
        v = str(v).strip()
        if not v:
            continue
        try:
            n = ipaddress.ip_network(v, strict=False)
        except ValueError:
            errors.append(v)
            continue
        if any(n.version == lan.version and n.subnet_of(lan) for lan in _LAN_NETS):
            errors.append(f"{v}（社内LANの番号です。インターネット側のIPアドレスを指定してください）")
            continue
        nets.append(str(n))
    if errors:
        raise HTTPException(400, "正しくないIPアドレスがあります: " + " / ".join(errors))
    if len(nets) > 200:
        raise HTTPException(400, "登録できるのは200件までです")
    data = {"networks": sorted(set(nets), key=nets.index), "updated_at": datetime.now(JST).isoformat(timespec="seconds")}
    tmp = INTERNAL_NETWORKS_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, INTERNAL_NETWORKS_PATH)
    print(f"🏢 Internal networks updated: {len(nets)} entries")
    return data


# ---------- 「参考になった／参考にならなかった」 ----------
# 1人（ブラウザごとの匿名の番号）× 1件につき最新の回答だけを数える（押し直しは上書き、連打は1票）
_feedback_lock = threading.Lock()
_feedback_cache: Dict[str, Any] = {"key": None, "data": None}

@app.post("/api/feedback")
async def post_feedback(body: dict, request: Request):
    """お客様画面から呼ばれる。body: {"type": "faq"|"video", "id", "value": "up"|"down", "voter", "query"}"""
    try:
        kind = str(body.get("type") or "")
        item_id = str(body.get("id") or "")[:100]
        if body.get("type") == "faq":
            item_id = _resolve_legacy_faq_id(item_id)   # ID変換の前から開いていた画面から旧IDが届いた場合
        value = str(body.get("value") or "")
        voter = str(body.get("voter") or "")
        if kind not in ("faq", "video") or not item_id or value not in ("up", "down") or not _SID_RE.match(voter):
            return {"status": "ignored"}
        # 存在しないFAQ・動画への回答は記録しない（いたずら・古い画面からの送信）
        if kind == "faq" and state.faq_loaded and item_id not in {i.get("id") for i in state.faq_items_flat}:
            return {"status": "ignored"}
        if kind == "video" and state.video_loaded and item_id not in {v.get("video_id") for v in state.videos}:
            return {"status": "ignored"}
        if not _event_rate_ok("fb:" + (geo_ip.client_ip(request) or (request.client.host if request.client else "unknown"))):
            return {"status": "rate_limited"}
        line = json.dumps({"t": datetime.now(timezone.utc).isoformat(), "type": kind, "id": item_id,
                           "v": 1 if value == "up" else -1, "voter": voter,
                           "q": re.sub(r"\s+", " ", str(body.get("query") or "")).strip()[:200]},
                          ensure_ascii=False, separators=(",", ":"))
        with _feedback_lock:
            with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:
        print(f"⚠️ Feedback write failed: {e}")
        return {"status": "error"}
    return {"status": "logged"}

def feedback_summary() -> Dict[str, Dict[str, Dict[str, int]]]:
    """{"faq": {id: {"up": n, "down": m}}, "video": {...}}。ファイルが変わった時だけ集計し直す"""
    if not FEEDBACK_PATH.exists():
        return {"faq": {}, "video": {}}
    st = FEEDBACK_PATH.stat()
    key = (st.st_mtime, st.st_size)
    if _feedback_cache["key"] == key:
        return _feedback_cache["data"]
    latest: Dict[tuple, int] = {}
    with open(FEEDBACK_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
                latest[(e["type"], e["id"], e["voter"])] = 1 if e["v"] > 0 else -1
            except Exception:
                continue   # 壊れた行は飛ばす
    out: Dict[str, Dict[str, Dict[str, int]]] = {"faq": {}, "video": {}}
    for (kind, item_id, _), v in latest.items():
        c = out.setdefault(kind, {}).setdefault(item_id, {"up": 0, "down": 0})
        c["up" if v > 0 else "down"] += 1
    _feedback_cache.update(key=key, data=out)
    return out

@app.get("/admin/api/feedback/summary", dependencies=[Depends(verify_admin)])
async def get_feedback_summary():
    return await asyncio.to_thread(feedback_summary)


@app.post("/api/search_event")
async def log_search_event(body: dict, request: Request):
    """検索実行の記録（お客様画面から、検索が落ち着いた時に1回だけ呼ばれる）"""
    try:
        sid = str(body.get("sid") or "")
        query = re.sub(r"\s+", " ", str(body.get("query") or "")).strip()[:200]
        ip = request.client.host if request.client else "unknown"
        if not _SID_RE.match(sid) or not query:
            return {"status": "ignored"}
        if not _event_rate_ok(ip):
            return {"status": "rate_limited"}
        _append_event({
            "t": datetime.now(timezone.utc).isoformat(),
            "sid": sid, "q": query,
            "f": _to_count(body.get("faq_count")),     # FAQ検索が無効の時はnull
            "v": _to_count(body.get("video_count")),
            "lang": str(body.get("language") or "")[:5],
            **_geo_fields(request),
            **_net_field(request),
        })
    except Exception as e:
        print(f"⚠️ Search event write failed: {e}")
    return {"status": "logged"}

@app.post("/api/search_event/click")
async def log_search_event_click(body: dict, request: Request):
    """その検索でFAQ/動画の結果がクリックされたことを記録（検索IDごと・種別ごとに1回）"""
    try:
        sid = str(body.get("sid") or "")
        kind = str(body.get("type") or "")
        ip = request.client.host if request.client else "unknown"
        if not _SID_RE.match(sid) or kind not in ("faq", "video"):
            return {"status": "ignored"}
        if not _event_rate_ok(ip):
            return {"status": "rate_limited"}
        _append_event({"t": datetime.now(timezone.utc).isoformat(), "sid": sid, "c": kind})
    except Exception as e:
        print(f"⚠️ Search click event write failed: {e}")
    return {"status": "logged"}


# ============================================
# 検索分析（管理画面「ログ閲覧」→「検索分析」）
# ============================================

def _read_search_searches() -> List[Dict[str, Any]]:
    """search_events.jsonl を読み、検索1件=1レコードにまとめる（クリックは検索IDで結合）。"""
    if not SEARCH_EVENTS_PATH.exists():
        return []
    searches: Dict[str, Dict[str, Any]] = {}
    clicks: Dict[str, set] = {}
    bad = 0
    try:
        with open(SEARCH_EVENTS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                    sid = e["sid"]
                    if "q" in e:
                        if sid in searches:     # 同じ検索IDの重複は最初の1件のみ採用
                            continue
                        dt = datetime.fromisoformat(str(e["t"]).replace("Z", "+00:00"))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        searches[sid] = {
                            "sid": sid, "dt": dt.astimezone(JST), "query": e["q"],
                            "faq": e.get("f"), "video": e.get("v"), "lang": e.get("lang", ""),
                            # 地域: 記録前のデータは None（「記録なし」）、調べて分からなかった時は ""（「不明」）
                            "cc": e.get("cc"), "cn": e.get("cn", ""), "pref": e.get("pref", ""),
                            # 社内/社外: "in" / "out"。社内IPを登録する前の検索は None（未判定）
                            "net": e.get("net"),
                        }
                    elif "c" in e:
                        clicks.setdefault(sid, set()).add(e["c"])
                except Exception:
                    bad += 1
    except Exception as ex:
        print(f"❌ Failed to read search events: {ex}")
        return []
    if bad:
        print(f"⚠️ search_events.jsonl: skipped {bad} bad lines")
    for sid, s in searches.items():
        s["clicks"] = clicks.get(sid, set())
    return list(searches.values())

def _parse_ymd(s: str, name: str):
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        raise HTTPException(400, f"{name} は YYYY-MM-DD 形式で指定してください")

def _resolve_range(date_from: str, date_to: str):
    today = datetime.now(JST).date()
    d_to = _parse_ymd(date_to, "to") if date_to else today
    d_from = _parse_ymd(date_from, "from") if date_from else d_to - timedelta(days=29)
    if d_from > d_to:
        raise HTTPException(400, "開始日が終了日より後になっています")
    if (d_to - d_from).days > 730:
        raise HTTPException(400, "期間は最大2年（730日）までです")
    return d_from, d_to

def _kpi(searches: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(searches)
    clicked = sum(1 for s in searches if s["clicks"])
    faq_measured = [s for s in searches if s["faq"] is not None]
    zero_faq = sum(1 for s in faq_measured if s["faq"] == 0)
    zero_video = sum(1 for s in searches if s["video"] == 0)
    # 「どちらも0件」= 動画0件 かつ（FAQ0件 または FAQ検索が無効）
    zero_both = sum(1 for s in searches if s["video"] == 0 and (s["faq"] in (0, None)))
    uniq = len({normalize_text(s["query"]) for s in searches})
    def rate(a, b):
        return round(a / b * 100, 1) if b else None
    return {
        "searches": n, "unique_queries": uniq, "clicked": clicked,
        "click_rate": rate(clicked, n),
        "zero_faq": zero_faq, "zero_faq_rate": rate(zero_faq, len(faq_measured)),
        "zero_video": zero_video, "zero_video_rate": rate(zero_video, n),
        "zero_both": zero_both, "zero_both_rate": rate(zero_both, n),
    }

def _in_range(dt: datetime, d_from, d_to) -> bool:
    return d_from <= dt.date() <= d_to

def _geo_summary(cur: List[Dict[str, Any]], days: Optional[List[_date]] = None) -> Dict[str, Any]:
    """利用地域の集計（国内=都道府県別、海外=国別。それぞれ時間帯別（日本時間）の件数付き）。
    days を渡すと、日別の件数（days と同じ並び）も付ける（月毎・週毎の表示用）。"""
    day_idx = {d: i for i, d in enumerate(days or [])}
    nd = len(day_idx)
    new_bucket = lambda: {"hours": [0] * 24, "days": [0] * nd}
    dom: Dict[str, Dict[str, List[int]]] = {}
    ovs: Dict[str, Dict[str, List[int]]] = {}
    ovs_name: Dict[str, str] = {}
    no_record = unknown = dom_unknown = 0
    dom_all, ovs_all = new_bucket(), new_bucket()
    def add(b, h, di):
        b["hours"][h] += 1
        if di is not None:
            b["days"][di] += 1
    for s in cur:
        cc = s.get("cc")
        if cc is None:
            no_record += 1          # 地域を記録する前の検索
            continue
        h = s["dt"].hour
        di = day_idx.get(s["dt"].date())
        if not cc:
            unknown += 1
        elif cc == "JP":
            pref = s.get("pref") or ""
            if not pref:
                dom_unknown += 1
                pref = "都道府県不明"
            add(dom_all, h, di); add(dom.setdefault(pref, new_bucket()), h, di)
        else:
            add(ovs_all, h, di); add(ovs.setdefault(cc, new_bucket()), h, di)
            ovs_name[cc] = s.get("cn") or cc
    order = {p: i for i, p in enumerate(geo_ip.PREF_ORDER)}
    def rows(m, name_of):
        out = [{"key": k, "name": name_of(k), "count": sum(v["hours"]), "hours": v["hours"],
                **({"days": v["days"]} if nd else {})} for k, v in m.items()]
        return sorted(out, key=lambda r: (-r["count"], order.get(r["key"], 999), r["name"]))
    def part(all_b, m, name_of, **extra):
        d = {"total": sum(all_b["hours"]), "hours": all_b["hours"], "rows": rows(m, name_of), **extra}
        if nd:
            d["days"] = all_b["days"]
        return d
    return {
        "recorded": len(cur) - no_record, "no_record": no_record, "unknown": unknown,
        "domestic": part(dom_all, dom, lambda k: k, pref_unknown=dom_unknown),
        "overseas": part(ovs_all, ovs, lambda k: ovs_name.get(k, k)),
        "status": geo_ip.status(),
    }

def _jp_holidays(d_from: _date, d_to: _date) -> Dict[_date, str]:
    """日本の祝日（振替休日・国民の休日を含む）。jpholiday は法律の規則から計算するライブラリ。
    使えない場合は空（土日だけ色分けされる）。"""
    try:
        import jpholiday
        return {d: n for d, n in jpholiday.between(d_from, d_to)}
    except Exception as e:
        print(f"⚠️ Holiday lookup failed (weekends only): {e}")
        return {}

def build_geo_period(unit: str, start: str, net: str = "all") -> Dict[str, Any]:
    """利用地域を月毎（1日〜月末）または週毎（月曜〜日曜）に集計する。
    net: "all"=すべて / "out"=社外のみ / "in"=社内のみ（社内IPを登録した後の検索だけが判定対象）"""
    if unit not in ("month", "week"):
        raise HTTPException(400, "unit は month または week を指定してください")
    if net not in ("all", "in", "out"):
        raise HTTPException(400, "net は all / in / out を指定してください")
    base = _parse_ymd(start, "start") if start else datetime.now(JST).date()
    if unit == "month":
        d_from = base.replace(day=1)
        nxt = (d_from.replace(day=28) + timedelta(days=4)).replace(day=1)
        d_to = nxt - timedelta(days=1)
        prv = (d_from - timedelta(days=1)).replace(day=1)
        label = f"{d_from.year}年{d_from.month}月"
    else:
        d_from = base - timedelta(days=base.weekday())
        d_to = d_from + timedelta(days=6)
        nxt, prv = d_from + timedelta(days=7), d_from - timedelta(days=7)
        label = f"{d_from.year}年{d_from.month}月{d_from.day}日（月）〜{d_to.month}月{d_to.day}日（日）"
    days = [d_from + timedelta(days=i) for i in range((d_to - d_from).days + 1)]
    all_searches = _read_search_searches()
    cur = [s for s in all_searches if _in_range(s["dt"], d_from, d_to)]
    data_start = min((s["dt"].date() for s in all_searches), default=None)
    hol = _jp_holidays(d_from, d_to)
    today = datetime.now(JST).date()
    # 社内／社外の件数（絞り込み前の期間全体）
    net_counts = {"out": 0, "in": 0, "unknown": 0}
    for s in cur:
        net_counts[s.get("net") if s.get("net") in ("in", "out") else "unknown"] += 1
    if net != "all":
        cur = [s for s in cur if s.get("net") == net]
    g = _geo_summary(cur, days)
    g.update({
        "unit": unit, "label": label, "from": d_from.isoformat(), "to": d_to.isoformat(),
        "net": net, "net_counts": net_counts, "internal_networks_set": bool(_load_internal_networks()),
        "prev": prv.isoformat() if data_start and data_start < d_from else None,
        "next": nxt.isoformat() if nxt <= today else None,
        "day_list": [{"date": d.isoformat(), "dow": d.weekday(), "holiday": hol.get(d, ""), "future": d > today} for d in days],
    })
    return g

async def build_search_analytics(date_from: str = "", date_to: str = "") -> Dict[str, Any]:
    d_from, d_to = _resolve_range(date_from, date_to)
    span = (d_to - d_from).days + 1
    p_to = d_from - timedelta(days=1)
    p_from = p_to - timedelta(days=span - 1)

    all_searches = _read_search_searches()
    cur = [s for s in all_searches if _in_range(s["dt"], d_from, d_to)]
    prev = [s for s in all_searches if _in_range(s["dt"], p_from, p_to)]
    data_start = min((s["dt"] for s in all_searches), default=None)

    # --- 日別 / 時間帯別 / 曜日別 ---
    daily_map = {d_from + timedelta(days=i): {"searches": 0, "clicked": 0, "zero_both": 0} for i in range(span)}
    hourly = [0] * 24
    weekday = [0] * 7   # 0=月曜
    for s in cur:
        d = daily_map[s["dt"].date()]
        d["searches"] += 1
        if s["clicks"]:
            d["clicked"] += 1
        if s["video"] == 0 and s["faq"] in (0, None):
            d["zero_both"] += 1
        hourly[s["dt"].hour] += 1
        weekday[s["dt"].weekday()] += 1
    daily = [{"day": k.isoformat(), **v} for k, v in sorted(daily_map.items())]

    # --- キーワード単位の集計 ---
    groups: Dict[str, Dict[str, Any]] = {}
    for s in sorted(cur, key=lambda x: x["dt"]):
        key = normalize_text(s["query"])
        g = groups.setdefault(key, {
            "query": s["query"], "count": 0, "clicked": 0, "faq_zero": 0, "video_zero": 0,
            "both_zero": 0, "faq_hits": 0, "faq_n": 0, "video_hits": 0, "last_seen": ""})
        g["query"] = s["query"]                    # 直近の表記を表示
        g["count"] += 1
        g["last_seen"] = s["dt"].strftime("%Y-%m-%d %H:%M")
        g["video_hits"] += s["video"] or 0
        if s["clicks"]:
            g["clicked"] += 1
        if s["faq"] is not None:
            g["faq_n"] += 1
            g["faq_hits"] += s["faq"]
            if s["faq"] == 0:
                g["faq_zero"] += 1
        if s["video"] == 0:
            g["video_zero"] += 1
        if s["video"] == 0 and s["faq"] in (0, None):
            g["both_zero"] += 1

    def brief(g):
        return {
            "query": g["query"], "count": g["count"], "clicked": g["clicked"],
            "click_rate": round(g["clicked"] / g["count"] * 100, 1),
            "faq_zero": g["faq_zero"], "video_zero": g["video_zero"], "both_zero": g["both_zero"],
            "avg_faq_hits": round(g["faq_hits"] / g["faq_n"], 1) if g["faq_n"] else None,
            "avg_video_hits": round(g["video_hits"] / g["count"], 1),
            "last_seen": g["last_seen"],
        }
    rows = [brief(g) for g in groups.values()]
    top_queries = sorted(rows, key=lambda r: (-r["count"], r["query"]))[:RANKING_MAX]
    zero_hit = sorted([r for r in rows if r["faq_zero"] or r["video_zero"]],
                      key=lambda r: (-(r["both_zero"] or 0), -r["count"], r["query"]))[:200]
    # クリックなし: ヒットはあったのにクリックされなかった検索が1回以上あるキーワード
    no_click = []
    for g in groups.values():
        no_click_n = g["count"] - g["clicked"] - g["both_zero"]
        if no_click_n > 0:
            r = brief(g)
            r["no_click"] = no_click_n
            no_click.append(r)
    no_click = sorted(no_click, key=lambda r: (-r["no_click"], r["query"]))[:200]

    # --- 期間内のクリックランキング（既存クリックログ） ---
    await state.ensure_faq_loaded()
    await state.ensure_video_loaded()
    faq_counter: Counter = Counter()
    vid_counter: Counter = Counter()
    for r in parse_logs():
        dt = r["dt"]
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if not _in_range(dt.astimezone(JST), d_from, d_to):
            continue
        if r.get("result_type") == "faq" and r.get("result_id"):
            faq_counter[r["result_id"]] += 1
        elif r.get("result_type") == "video" and r.get("result_id"):
            vid_counter[r["result_id"]] += 1
    faq_by_id = {i.get("id"): i for i in state.faq_items_flat}
    vid_by_id = {v.get("video_id"): v for v in state.videos}
    faq_ranking = [{"id": k, "question": faq_by_id[k].get("question", ""), "category": faq_by_id[k].get("category", ""),
                    "click_count": c} for k, c in faq_counter.most_common() if k in faq_by_id][:RANKING_MAX]
    video_ranking = [{"video_id": k, "title": vid_by_id[k].get("title", ""), "click_count": c}
                     for k, c in vid_counter.most_common() if k in vid_by_id][:RANKING_MAX]

    return {
        "geo": _geo_summary(cur),
        "from": d_from.isoformat(), "to": d_to.isoformat(), "days": span,
        "prev_range": {"from": p_from.isoformat(), "to": p_to.isoformat()},
        "has_data": bool(all_searches),
        "data_start": data_start.strftime("%Y-%m-%d") if data_start else None,
        "kpi": _kpi(cur), "prev": _kpi(prev) if prev else None,
        "daily": daily, "hourly": hourly, "weekday": weekday,
        "top_queries": top_queries, "zero_hit": zero_hit, "no_click": no_click,
        "faq_ranking": faq_ranking, "video_ranking": video_ranking,
    }

@app.get("/admin/api/analytics/geo", dependencies=[Depends(verify_admin)])
async def analytics_geo(unit: str = Query("month"), start: str = Query(""), net: str = Query("all")):
    """利用地域（月毎・週毎）。start は期間内の任意の日（省略時は今月／今週）。net は all / out(社外) / in(社内)"""
    return await asyncio.to_thread(build_geo_period, unit, start, net)

@app.get("/admin/api/analytics/overview", dependencies=[Depends(verify_admin)])
async def analytics_overview(date_from: str = Query("", alias="from"), date_to: str = Query("", alias="to")):
    """検索分析の集計（期間指定。省略時は直近30日）"""
    return await build_search_analytics(date_from, date_to)

def xl_safe(v):
    """Excel・CSVで「=」「+」「-」「@」等で始まる文字列が数式として扱われるのを防ぐ。
    お客様の検索語は自由入力なので、悪意ある値（例: =HYPERLINK(...)）が数式として動かないよう、
    先頭に ' を付けて文字列として保存する。数値・日付はそのまま。"""
    if isinstance(v, str) and v and v[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


def build_report_xlsx(a: Dict[str, Any]) -> bytes:
    """検索分析をExcelレポート（複数シート）にして返す。"""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    head_fill = PatternFill("solid", fgColor="0066CC")
    head_font = Font(bold=True, color="FFFFFF")

    def sheet(title, headers, rows, widths):
        ws = wb.create_sheet(title)
        ws.append(headers)
        for c in ws[1]:
            c.fill, c.font = head_fill, head_font
            c.alignment = Alignment(horizontal="center", vertical="center")
        for r in rows:
            ws.append([xl_safe(v) for v in r])
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w
        ws.freeze_panes = "A2"
        return ws

    # --- サマリー ---
    ws = wb.active
    ws.title = "サマリー"
    ws["A1"] = "サポート検索 分析レポート"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = f"対象期間: {a['from']} 〜 {a['to']}（{a['days']}日間）"
    ws["A3"] = f"前期間: {a['prev_range']['from']} 〜 {a['prev_range']['to']}"
    ws["A4"] = f"作成日時: {datetime.now(JST).strftime('%Y-%m-%d %H:%M')} (JST)"
    ws.append([])
    ws.append(["指標", "今期間", "前期間", "増減"])
    for c in ws[6]:
        c.fill, c.font = head_fill, head_font
    k, p = a["kpi"], a["prev"] or {}
    items = [("検索回数", "searches", ""), ("ユニークキーワード数", "unique_queries", ""),
             ("結果をクリックした検索", "clicked", ""), ("クリック率(%)", "click_rate", "%"),
             ("FAQ 0件の検索", "zero_faq", ""), ("FAQ 0件率(%)", "zero_faq_rate", "%"),
             ("動画 0件の検索", "zero_video", ""), ("動画 0件率(%)", "zero_video_rate", "%"),
             ("FAQ・動画とも0件の検索", "zero_both", ""), ("両方0件率(%)", "zero_both_rate", "%")]
    for label, key, _ in items:
        cur_v, prev_v = k.get(key), p.get(key)
        diff = (round(cur_v - prev_v, 1) if isinstance(cur_v, (int, float)) and isinstance(prev_v, (int, float)) else "")
        ws.append([label, cur_v if cur_v is not None else "-", prev_v if prev_v is not None else "-", diff])
    ws.column_dimensions["A"].width = 32
    for col in "BCD":
        ws.column_dimensions[col].width = 14
    ws.append([])
    ws.append(["※「ヒットなし」「クリックなし」の分析は、検索実行ログの記録開始日以降のデータが対象です。"])
    if a.get("data_start"):
        ws.append([f"検索実行ログの記録開始日: {a['data_start']}"])

    sheet("日別推移", ["日付", "検索回数", "クリックあり", "両方0件"],
          [[d["day"], d["searches"], d["clicked"], d["zero_both"]] for d in a["daily"]], [14, 12, 14, 12])
    wd = ["月", "火", "水", "木", "金", "土", "日"]
    ws2 = sheet("時間帯・曜日別", ["時間帯(JST)", "検索回数"], [[f"{h:02d}時台", n] for h, n in enumerate(a["hourly"])], [14, 12])
    ws2["D1"], ws2["E1"] = "曜日", "検索回数"
    for c in (ws2["D1"], ws2["E1"]):
        c.fill, c.font = head_fill, head_font
    for i, n in enumerate(a["weekday"]):
        ws2.cell(row=i + 2, column=4, value=wd[i])
        ws2.cell(row=i + 2, column=5, value=n)
    sheet("人気キーワードTOP50", ["キーワード", "検索回数", "クリックあり", "クリック率(%)", "平均FAQ件数", "平均動画件数"],
          [[r["query"], r["count"], r["clicked"], r["click_rate"], r["avg_faq_hits"] if r["avg_faq_hits"] is not None else "-", r["avg_video_hits"]]
           for r in a["top_queries"][:50]], [40, 12, 14, 14, 14, 14])
    sheet("ヒットなしキーワード", ["キーワード", "検索回数", "FAQ0件", "動画0件", "両方0件", "最終検索日時"],
          [[r["query"], r["count"], r["faq_zero"], r["video_zero"], r["both_zero"], r["last_seen"]] for r in a["zero_hit"]],
          [40, 12, 10, 10, 10, 20])
    sheet("クリックなしキーワード", ["キーワード", "クリックなしの検索回数", "検索回数", "平均FAQ件数", "平均動画件数", "最終検索日時"],
          [[r["query"], r["no_click"], r["count"], r["avg_faq_hits"] if r["avg_faq_hits"] is not None else "-", r["avg_video_hits"], r["last_seen"]]
           for r in a["no_click"]], [40, 20, 12, 14, 14, 20])
    sheet("FAQクリックランキング", ["順位", "FAQ ID", "質問", "カテゴリ", "クリック数"],
          [[i + 1, r["id"], r["question"], r["category"], r["click_count"]] for i, r in enumerate(a["faq_ranking"][:10])], [8, 18, 60, 18, 12])
    sheet("動画クリックランキング", ["順位", "動画ID", "タイトル", "クリック数"],
          [[i + 1, r["video_id"], r["title"], r["click_count"]] for i, r in enumerate(a["video_ranking"][:10])], [8, 16, 70, 12])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()

@app.get("/admin/api/analytics/report.xlsx", dependencies=[Depends(verify_admin)])
async def analytics_report_xlsx(date_from: str = Query("", alias="from"), date_to: str = Query("", alias="to")):
    """検索分析のExcelレポートをダウンロード"""
    a = await build_search_analytics(date_from, date_to)
    try:
        data = build_report_xlsx(a)
    except ImportError:
        raise HTTPException(501, "Excel出力ライブラリ(openpyxl)が未導入です。requirements.txt を確認してください")
    fname = f"search_report_{a['from'].replace('-', '')}-{a['to'].replace('-', '')}.xlsx"
    return StreamingResponse(
        io.BytesIO(data),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# ============================================
# 検索精度の計測（管理画面「精度計測」）
# ============================================
# 考え方:
#   「この検索語なら、この結果が正解」という問題集を用意し、今の検索で正解が何位に出るかを数える。
#   問題集は2種類:
#     ① 自動: クリックログ（search_logs.csv）から。「その検索語でお客様がクリックした結果」を正解とみなす
#     ② 手動: 管理者が登録した問題（eval_cases.json）。クリックが少ない重要な質問や、新規FAQの確認用
#   指標:
#     1位正解率 … 正解が1位に出た割合
#     上位3件/10件正解率 … 正解が3位/10位以内に出た割合（お客様が最初に目にする範囲）
#     MRR … 正解の順位の逆数の平均（1位=1.0、2位=0.5、…。順位の良さを1つの数字で表す）
#     見つからない率 … 正解が検索結果に1件も出なかった割合
#   注意: ①はいまの検索で表示された結果からしか選ばれないため、いまの方式に少し有利に出る。
#         方式の比較は同じ問題集・同じ時点で行い、②の手動問題も併用するのがよい。

EVAL_MAX_AUTO_CASES = 300      # 種別ごとの自動問題の上限（クリック数の多い検索語から採用。計測時間を抑えるため）
EVAL_HISTORY_KEEP = 50
_eval_lock = threading.Lock()
_eval_running = {"running": False, "started": None, "label": ""}


def _video_key(v: Dict[str, Any]) -> str:
    vid = str(v.get("video_id") or "").strip()
    if vid:
        return vid
    m = re.search(r"[?&]v=([A-Za-z0-9_-]{11})", str(v.get("url") or "")) or re.search(r"youtu\.be/([A-Za-z0-9_-]{11})", str(v.get("url") or ""))
    return m.group(1) if m else ""


def _read_json_list(path: pathlib.Path) -> list:
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception as e:
        print(f"⚠️ Failed to read {path.name}: {e}")
        return []


def _write_json_atomic(path: pathlib.Path, data) -> None:
    """書き込み途中で落ちても元ファイルを壊さないよう、一時ファイルに書いてから置き換える"""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def build_eval_cases(source: str = "all") -> Dict[str, Any]:
    """計測用の問題集を作る。戻り値: {"cases": [...], "skipped": {...}}"""
    faq_by_id = {str(i.get("id")): i for i in state.faq_items_flat if i.get("id")}
    vid_by_key = {}
    for v in state.videos:
        k = _video_key(v)
        if k:
            vid_by_key[k] = v
    cases: List[Dict[str, Any]] = []
    skipped = {"deleted_target": 0, "short_query": 0}

    if source in ("all", "auto"):
        groups: Dict[tuple, Dict[str, Any]] = {}
        for r in parse_logs():
            t, q, rid = r.get("result_type"), (r.get("query") or "").strip(), (r.get("result_id") or "").strip()
            if t not in ("faq", "video") or not q or not rid:
                continue
            key = (t, normalize_text(q))
            g = groups.setdefault(key, {"type": t, "query": q, "clicks": 0, "ids": Counter()})
            g["clicks"] += 1
            g["ids"][rid] += 1
        for t in ("faq", "video"):
            gs = sorted([g for (tt, _), g in groups.items() if tt == t], key=lambda g: -g["clicks"])
            n = 0
            for g in gs:
                if n >= EVAL_MAX_AUTO_CASES:
                    break
                if len(normalize_text(g["query"])) < 2:
                    skipped["short_query"] += 1
                    continue
                table = faq_by_id if t == "faq" else vid_by_key
                ids = [i for i in g["ids"] if i in table]
                if not ids:
                    skipped["deleted_target"] += 1     # 正解のFAQ/動画が削除済み
                    continue
                lang = table[ids[0]].get("language", "ja") or "ja"
                cases.append({"source": "auto", "type": t, "query": g["query"], "expected": ids,
                              "language": lang, "clicks": g["clicks"]})
                n += 1

    if source in ("all", "manual"):
        for c in _read_json_list(EVAL_CASES_PATH):
            t = c.get("type")
            table = faq_by_id if t == "faq" else vid_by_key
            ids = [str(i) for i in (c.get("expected") or []) if str(i) in table]
            if t not in ("faq", "video") or not c.get("query"):
                continue
            if not ids:
                skipped["deleted_target"] += 1
                continue
            cases.append({"source": "manual", "id": c.get("id"), "type": t, "query": c["query"], "expected": ids,
                          "language": c.get("language") or table[ids[0]].get("language", "ja") or "ja"})
    return {"cases": cases, "skipped": skipped}


def _rss_mb() -> Optional[float]:
    """このプロセスのメモリ使用量(MB)。Linux(/proc)のみ。取れなければNone"""
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except Exception:
        pass
    return None


def _percentile(vals: List[float], p: float) -> Optional[float]:
    if not vals:
        return None
    v = sorted(vals)
    i = min(len(v) - 1, max(0, int(round((len(v) - 1) * p))))
    return round(v[i], 3)


def run_eval_sync(cases: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    """問題集をすべて検索して指標を計算する（重いので別スレッドで実行する）"""
    per_type = {t: {"n": 0, "hit1": 0, "hit3": 0, "hit10": 0, "rr": 0.0, "miss": 0, "cut_by_threshold": 0,
                    "ms": [], "correct_sem": []} for t in ("faq", "video")}
    details = []
    faq_title = {str(i.get("id")): i.get("question", "") for i in state.faq_items_flat}
    vid_title = {_video_key(v): v.get("title", "") for v in state.videos}
    for c in cases:
        t = c["type"]
        if t == "faq" and not state.faq_index:
            continue
        if t == "video" and not state.video_index:
            continue
        t0 = time.perf_counter()
        try:
            if t == "faq":
                res = faq_search_core(c["query"], c["language"], config, include_rejected=True, verbose=False)
                key = lambda x: str(x.get("id"))
            else:
                res = video_search_core(c["query"], c["language"], config, include_rejected=True, verbose=False)
                key = _video_key
        except Exception as e:
            details.append({**c, "error": str(e)})
            continue
        elapsed = (time.perf_counter() - t0) * 1000
        st = per_type[t]
        st["n"] += 1
        st["ms"].append(elapsed)
        expected = set(c["expected"])
        shown = [x for x in res if x.get("_passed", True)]
        rank = next((i + 1 for i, x in enumerate(shown) if key(x) in expected), None)
        # 正解の意味検索スコア（しきい値の目安づくり用）。落ちた候補も含めて探す
        cand = next((x for x in res if key(x) in expected), None)
        if cand is not None:
            st["correct_sem"].append(float(cand.get("semantic_score", 0)))
        if rank is None:
            st["miss"] += 1
            if cand is not None and cand.get("_passed") is False:
                st["cut_by_threshold"] += 1        # 候補には上がったが、しきい値で表示されなかった
        else:
            st["rr"] += 1.0 / rank
            st["hit1"] += rank <= 1
            st["hit3"] += rank <= 3
            st["hit10"] += rank <= 10
        top = shown[0] if shown else None
        details.append({
            "source": c["source"], "type": t, "query": c["query"], "expected": c["expected"],
            "rank": rank, "total": len(shown), "clicks": c.get("clicks"),
            "top1": (top.get("question") if t == "faq" else top.get("title")) if top else None,
            "expected_title": (faq_title if t == "faq" else vid_title).get(c["expected"][0], ""),
        })

    def pct(a, n):
        return round(a / n * 100, 1) if n else None
    metrics = {}
    for t, st in per_type.items():
        n = st["n"]
        metrics[t] = {
            "cases": n,
            "hit1": pct(st["hit1"], n), "hit3": pct(st["hit3"], n), "hit10": pct(st["hit10"], n),
            "mrr": round(st["rr"] / n, 3) if n else None,
            "miss": pct(st["miss"], n), "cut_by_threshold": st["cut_by_threshold"],
            "avg_ms": round(sum(st["ms"]) / n, 1) if n else None,
            "p95_ms": _percentile(st["ms"], 0.95),
            # しきい値の目安: 正解の意味検索スコアの分布（下位10%点を下回る値にすると、正解の約9割が表示対象に残る）
            "correct_semantic_p10": _percentile(st["correct_sem"], 0.10),
            "correct_semantic_p50": _percentile(st["correct_sem"], 0.50),
        }
    # 失敗した（順位が悪い）問題を上に
    details.sort(key=lambda d: (0 if d.get("rank") is None else 1, -(d.get("rank") or 0)))
    return {"metrics": metrics, "details": details}


def _eval_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model": EMBEDDING_MODEL,
        "query_prefix": QUERY_PREFIX, "passage_prefix": PASSAGE_PREFIX,
        "similarity_threshold": config.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD),
        "semantic_weight": config.get("semantic_weight", SEMANTIC_WEIGHT),
        "title_weight": config.get("title_weight", TITLE_WEIGHT),
        "ja_tokenizer_enabled": bool(config.get("ja_tokenizer_enabled", False)),
        "ja_tokenizer_available": ja_text.available(),
        "semantic_normalize": bool(config.get("semantic_normalize", False)),
    }


@app.get("/admin/api/eval/status", dependencies=[Depends(verify_admin)])
async def eval_status():
    """計測画面の上部に出す「現在の検索方式」"""
    config = await get_config()
    return {
        "settings": _eval_settings(config),
        "ja_tokenizer": ja_text.status(),
        "model_loaded": state.model_loaded, "model_load_seconds": state.model_load_seconds,
        "video_loaded": state.video_loaded, "faq_loaded": state.faq_loaded,
        "videos": len(state.videos), "video_chunks": len(state.video_chunk_map), "faqs": len(state.faq_items_flat),
        "memory_mb": _rss_mb(),
        "running": _eval_running,
        "video_rebuilding": state.video_loading, "video_progress": state.video_progress,
        "faq_rebuilding": state.faq_loading,
    }


@app.get("/admin/api/eval/cases", dependencies=[Depends(verify_admin)])
async def eval_cases_list():
    await state.ensure_faq_loaded()
    await state.ensure_video_loaded()
    built = build_eval_cases("all")
    auto = [c for c in built["cases"] if c["source"] == "auto"]
    return {
        "auto": {"faq": sum(1 for c in auto if c["type"] == "faq"), "video": sum(1 for c in auto if c["type"] == "video"),
                 "sample": auto[:30]},
        "manual": _read_json_list(EVAL_CASES_PATH),
        "skipped": built["skipped"],
    }


@app.post("/admin/api/eval/cases", dependencies=[Depends(verify_admin)])
async def eval_cases_add(body: dict):
    """手動の問題を追加: {"type": "faq"|"video", "query": "...", "expected": ["FAQ-ID または 動画ID", ...], "note": ""}"""
    t = str(body.get("type") or "")
    q = re.sub(r"\s+", " ", str(body.get("query") or "")).strip()[:200]
    exp = body.get("expected") or []
    if isinstance(exp, str):
        exp = [x for x in re.split(r"[,\s、]+", exp) if x]
    exp = [str(x).strip() for x in exp if str(x).strip()][:20]
    if t not in ("faq", "video") or not q or not exp:
        raise HTTPException(400, "種別(faq/video)・検索語・正解ID(1つ以上)は必須です")
    # 存在チェック（打ち間違いの早期発見のため）
    await state.ensure_faq_loaded()
    await state.ensure_video_loaded()
    known = {str(i.get("id")) for i in state.faq_items_flat} if t == "faq" else {_video_key(v) for v in state.videos}
    unknown = [x for x in exp if x not in known]
    if unknown:
        raise HTTPException(400, f"存在しないIDがあります: {', '.join(unknown)}")
    cases = _read_json_list(EVAL_CASES_PATH)
    case = {"id": "c" + secrets.token_hex(5), "type": t, "query": q, "expected": exp,
            "language": str(body.get("language") or "")[:5], "note": str(body.get("note") or "")[:200],
            "created_at": datetime.now(timezone.utc).isoformat()}
    cases.append(case)
    _write_json_atomic(EVAL_CASES_PATH, cases)
    return {"status": "ok", "case": case}


@app.delete("/admin/api/eval/cases/{case_id}", dependencies=[Depends(verify_admin)])
async def eval_cases_delete(case_id: str):
    cases = _read_json_list(EVAL_CASES_PATH)
    new = [c for c in cases if c.get("id") != case_id]
    if len(new) == len(cases):
        raise HTTPException(404, "該当する問題がありません")
    _write_json_atomic(EVAL_CASES_PATH, new)
    return {"status": "ok"}


@app.post("/admin/api/eval/run", dependencies=[Depends(verify_admin)])
async def eval_run(body: dict):
    """計測を実行。
    body: {"label": "メモ", "source": "all|auto|manual",
           "overrides": {"ja_tokenizer_enabled": true, "similarity_threshold": 0.3, ...}  ← 本番設定を変えずに試す
           "save": true}"""
    if not _eval_lock.acquire(blocking=False):
        raise HTTPException(409, "別の計測を実行中です。終わってから再度お試しください")
    try:
        _eval_running.update({"running": True, "started": datetime.now(timezone.utc).isoformat(),
                              "label": str(body.get("label") or "")[:100]})
        await state.ensure_faq_loaded()
        await state.ensure_video_loaded()
        config = dict(await get_config())
        allowed = {"ja_tokenizer_enabled": bool, "semantic_normalize": bool, "similarity_threshold": float, "semantic_weight": float, "title_weight": float}
        overrides = {}
        for k, conv in allowed.items():
            if k in (body.get("overrides") or {}):
                try:
                    overrides[k] = conv(body["overrides"][k])
                except Exception:
                    raise HTTPException(400, f"{k} の値が不正です")
        config.update(overrides)
        if config.get("ja_tokenizer_enabled") and not ja_text.available():
            raise HTTPException(400, f"日本語解析ライブラリが使えません（{ja_text.status().get('error')}）。requirements.txt の fugashi / unidic-lite を確認してください")
        source = body.get("source") if body.get("source") in ("all", "auto", "manual") else "all"
        built = build_eval_cases(source)
        if not built["cases"]:
            raise HTTPException(400, "計測できる問題がありません（クリックログがまだ少ないか、手動の問題が未登録です）")
        t0 = time.time()
        result = await asyncio.to_thread(run_eval_sync, built["cases"], config)
        record = {
            "id": "e" + datetime.now(JST).strftime("%Y%m%d%H%M%S") + secrets.token_hex(2),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "label": _eval_running["label"],
            "source": source, "overrides": overrides,
            "settings": _eval_settings(config),
            "metrics": result["metrics"],
            "seconds": round(time.time() - t0, 1),
            "memory_mb": _rss_mb(),
            "skipped": built["skipped"],
            "details": result["details"][:300],
        }
        if body.get("save", True):
            hist = _read_json_list(EVAL_HISTORY_PATH)
            hist.append(record)
            try:
                _write_json_atomic(EVAL_HISTORY_PATH, hist[-EVAL_HISTORY_KEEP:])
            except Exception as e:
                print(f"⚠️ Failed to save eval history: {e}")
                record["save_error"] = str(e)
        return record
    finally:
        _eval_running.update({"running": False, "started": None, "label": ""})
        _eval_lock.release()


@app.get("/admin/api/eval/history", dependencies=[Depends(verify_admin)])
async def eval_history():
    hist = _read_json_list(EVAL_HISTORY_PATH)
    return {"history": [{k: v for k, v in h.items() if k != "details"} for h in reversed(hist)]}


@app.get("/admin/api/eval/history/{eval_id}", dependencies=[Depends(verify_admin)])
async def eval_history_detail(eval_id: str):
    for h in _read_json_list(EVAL_HISTORY_PATH):
        if h.get("id") == eval_id:
            return h
    raise HTTPException(404, "計測結果が見つかりません")


@app.delete("/admin/api/eval/history/{eval_id}", dependencies=[Depends(verify_admin)])
async def eval_history_delete(eval_id: str):
    hist = _read_json_list(EVAL_HISTORY_PATH)
    new = [h for h in hist if h.get("id") != eval_id]
    if len(new) == len(hist):
        raise HTTPException(404, "計測結果が見つかりません")
    _write_json_atomic(EVAL_HISTORY_PATH, new)
    return {"status": "ok"}


@app.get("/admin/eval", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_eval():
    f = admin_path / "eval.html"
    if not f.exists():
        return HTMLResponse("<h1>admin eval.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")


# ============================================
# 管理者認証API（パスワード + 認証アプリ(TOTP) による多要素認証）
# ============================================
# ログインの流れ:
#   1) POST /admin/api/auth/login  … ユーザー名+パスワードを確認
#        MFA登録済み   → status="mfa_required"        (mfa_token を返す)
#        MFA未登録     → status="mfa_setup_required"  (setup_token を返す)
#   2a) POST /admin/api/auth/mfa           … 6桁コード or リカバリーコードで本人確認 → session token
#   2b) POST /admin/api/auth/setup/start   … QRコード/シークレットを発行
#       POST /admin/api/auth/setup/confirm … コード確認 → MFA有効化 + リカバリーコード発行 + session token
# 以降の管理API呼び出しは「Authorization: Bearer <session token>」で行う。

GENERIC_LOGIN_ERROR = "ユーザー名またはパスワードが正しくありません"

def _lock_guard(username: str, ip: str):
    remain = au.lock_remaining(username, ip)
    if remain > 0:
        raise HTTPException(
            status_code=429,
            detail=f"ログイン失敗が続いたため一時的にロックしています。約{(remain + 59) // 60}分後に再度お試しください",
        )

def _session_response(user: dict) -> dict:
    token = au.issue_token(user["username"], "session", user.get("token_epoch", 1), au.SESSION_TTL_SECONDS)
    return {
        "status": "ok",
        "token": token,
        "username": user["username"],
        "must_change_password": bool(user.get("must_change_password")),
        "recovery_codes_remaining": len(user.get("recovery_codes", [])),
    }

@app.post("/admin/api/auth/login")
async def auth_login(body: dict, request: Request):
    """ステップ1: ユーザー名とパスワードの確認"""
    username = str(body.get("username", "")).strip()
    password = str(body.get("password", ""))
    ip = _client_ip(request)
    _lock_guard(username, ip)

    data = au.load_users()
    user = au.find_user(data, username)
    # ユーザーが存在しなくても同じ時間をかけて照合する（存在有無を推測されないため）
    stored = user.get("password_hash", "") if user else au._DUMMY_HASH
    ok = au.verify_password_hash(stored, password) and user is not None
    if not ok:
        au.record_failure(username, ip)
        print(f"❌ Login failed (password): user={username!r} ip={ip}")
        raise HTTPException(status_code=401, detail=GENERIC_LOGIN_ERROR)

    epoch = user.get("token_epoch", 1)
    if user.get("mfa_enabled"):
        return {"status": "mfa_required",
                "mfa_token": au.issue_token(username, "mfa", epoch, au.PENDING_TTL_SECONDS)}
    return {"status": "mfa_setup_required",
            "setup_token": au.issue_token(username, "setup", epoch, au.PENDING_TTL_SECONDS)}

@app.post("/admin/api/auth/mfa")
async def auth_mfa(body: dict, request: Request):
    """ステップ2: 認証アプリの6桁コード（またはリカバリーコード）で本人確認"""
    ip = _client_ip(request)
    payload = au.parse_token(str(body.get("mfa_token", "")), "mfa")
    if not payload:
        raise HTTPException(status_code=401, detail="確認の有効期限が切れました。最初からログインし直してください")
    username = payload["u"]
    _lock_guard(username, ip)

    code = str(body.get("code", "")).strip()
    with au._users_lock:
        data = au.load_users()
        user = au.find_user(data, username)
        if not user or user.get("token_epoch", 1) != payload.get("e") or not user.get("mfa_enabled"):
            raise HTTPException(status_code=401, detail="確認の有効期限が切れました。最初からログインし直してください")

        verified = False
        if code.replace(" ", "").isdigit():
            step = au.verify_totp(user["totp_secret"], code, user.get("totp_last_step", 0))
            if step is not None:
                user["totp_last_step"] = step   # 同じコードの再利用を防ぐ
                verified = True
        elif code:
            verified = au.consume_recovery_code(user, code)   # リカバリーコードは1回限り
            if verified:
                print(f"⚠️ Recovery code used: user={username} (残り{len(user['recovery_codes'])}件)")

        if not verified:
            au.record_failure(username, ip)
            print(f"❌ Login failed (MFA code): user={username!r} ip={ip}")
            raise HTTPException(status_code=401, detail="認証コードが正しくありません")

        au.save_users(data)
        au.record_success(username)
        print(f"✅ Login success: {username}")
        return _session_response(user)

@app.post("/admin/api/auth/setup/start")
async def auth_setup_start(body: dict):
    """MFA登録: シークレットとQRコードを発行（まだ有効化はしない）"""
    payload = au.parse_token(str(body.get("setup_token", "")), "setup")
    if not payload:
        raise HTTPException(status_code=401, detail="確認の有効期限が切れました。最初からログインし直してください")
    with au._users_lock:
        data = au.load_users()
        user = au.find_user(data, payload["u"])
        if not user or user.get("token_epoch", 1) != payload.get("e") or user.get("mfa_enabled"):
            raise HTTPException(status_code=401, detail="確認の有効期限が切れました。最初からログインし直してください")
        secret = au.new_totp_secret()
        user["pending_totp_secret"] = secret
        au.save_users(data)
    uri = au.totp_uri(secret, user["username"])
    return {"secret": secret, "otpauth_uri": uri, "qr_svg": au.qr_svg(uri)}

@app.post("/admin/api/auth/setup/confirm")
async def auth_setup_confirm(body: dict, request: Request):
    """MFA登録: アプリに表示された6桁コードで確認し、多要素認証を有効化する"""
    ip = _client_ip(request)
    payload = au.parse_token(str(body.get("setup_token", "")), "setup")
    if not payload:
        raise HTTPException(status_code=401, detail="確認の有効期限が切れました。最初からログインし直してください")
    username = payload["u"]
    _lock_guard(username, ip)
    with au._users_lock:
        data = au.load_users()
        user = au.find_user(data, username)
        if (not user or user.get("token_epoch", 1) != payload.get("e")
                or user.get("mfa_enabled") or not user.get("pending_totp_secret")):
            raise HTTPException(status_code=401, detail="確認の有効期限が切れました。最初からログインし直してください")
        step = au.verify_totp(user["pending_totp_secret"], str(body.get("code", "")))
        if step is None:
            au.record_failure(username, ip)
            raise HTTPException(status_code=400, detail="認証コードが正しくありません。アプリに表示されている最新の6桁を入力してください")

        plain_codes, hashed_codes = au.generate_recovery_codes()
        user["totp_secret"] = user.pop("pending_totp_secret")
        user["pending_totp_secret"] = ""
        user["mfa_enabled"] = True
        user["totp_last_step"] = step
        user["recovery_codes"] = hashed_codes
        au.save_users(data)
        au.record_success(username)
        print(f"✅ MFA enabled: {username}")
        res = _session_response(user)
        res["recovery_codes"] = plain_codes   # 平文はこの1回のみ表示
        return res

@app.get("/admin/api/user")
async def get_current_user(username: str = Depends(verify_admin)):
    """ログイン中のユーザー情報"""
    user = au.find_user(au.load_users(), username)
    return {
        "username": username,
        "mfa_enabled": bool(user.get("mfa_enabled")),
        "recovery_codes_remaining": len(user.get("recovery_codes", [])),
        "must_change_password": bool(user.get("must_change_password")),
    }

@app.put("/admin/api/user/password")
async def change_password(body: dict, username: str = Depends(verify_admin)):
    """パスワード変更（本人）。変更後は全端末のログインが無効になるため、再ログインが必要。"""
    old_password = str(body.get("old_password", ""))
    new_password = str(body.get("new_password", ""))
    if not old_password or not new_password:
        raise HTTPException(status_code=400, detail="現在のパスワードと新しいパスワードを入力してください")
    problem = au.check_password_policy(new_password, username)
    if problem:
        raise HTTPException(status_code=400, detail=problem)
    with au._users_lock:
        data = au.load_users()
        user = au.find_user(data, username)
        if not au.verify_password_hash(user.get("password_hash", ""), old_password):
            raise HTTPException(status_code=400, detail="現在のパスワードが正しくありません")
        user["password_hash"] = au.hash_password(new_password)
        user["must_change_password"] = False
        user["token_epoch"] = user.get("token_epoch", 1) + 1
        au.save_users(data)
    print(f"✅ Password changed: {username}")
    return {"status": "ok", "message": "Password changed successfully"}

@app.post("/admin/api/user/recovery-codes/regenerate")
async def regenerate_recovery_codes(body: dict, username: str = Depends(verify_admin)):
    """リカバリーコードの再発行（現在の認証コードで本人確認。旧コードは全て無効になる）"""
    with au._users_lock:
        data = au.load_users()
        user = au.find_user(data, username)
        step = au.verify_totp(user.get("totp_secret", ""), str(body.get("code", "")), user.get("totp_last_step", 0))
        if step is None:
            raise HTTPException(status_code=400, detail="認証コードが正しくありません")
        plain_codes, hashed_codes = au.generate_recovery_codes()
        user["recovery_codes"] = hashed_codes
        user["totp_last_step"] = step
        au.save_users(data)
    return {"status": "ok", "recovery_codes": plain_codes}

# ---- 管理者アカウント管理（管理者全員が操作可能） ----

@app.get("/admin/api/users")
async def list_admin_users(me: str = Depends(verify_admin)):
    users = au.load_users()["users"]
    return {"me": me, "users": [
        {
            "username": u["username"],
            "mfa_enabled": bool(u.get("mfa_enabled")),
            "must_change_password": bool(u.get("must_change_password")),
            "recovery_codes_remaining": len(u.get("recovery_codes", [])),
            "created_at": u.get("created_at", ""),
        } for u in users
    ]}

@app.post("/admin/api/users")
async def create_admin_user(body: dict, me: str = Depends(verify_admin)):
    """管理者を追加（初期パスワードを設定。本人は初回ログインでMFA登録とパスワード変更を行う）"""
    username = str(body.get("username", "")).strip()
    password = str(body.get("password", ""))
    if not username or len(username) > 50 or any(c in username for c in ' /\\:'):
        raise HTTPException(status_code=400, detail="ユーザー名は50文字以内で、空白や / \\ : は使えません")
    problem = au.check_password_policy(password, username)
    if problem:
        raise HTTPException(status_code=400, detail=problem)
    with au._users_lock:
        data = au.load_users()
        if au.find_user(data, username):
            raise HTTPException(status_code=400, detail=f"ユーザー '{username}' は既に存在します")
        data["users"].append(au.new_user_record(username, password, must_change_password=True))
        au.save_users(data)
    print(f"👤 Admin user created: {username} (by {me})")
    return {"status": "created", "username": username}

@app.delete("/admin/api/users/{username}")
async def delete_admin_user(username: str, me: str = Depends(verify_admin)):
    if username == me:
        raise HTTPException(status_code=400, detail="自分自身は削除できません")
    with au._users_lock:
        data = au.load_users()
        user = au.find_user(data, username)
        if not user:
            raise HTTPException(status_code=404, detail="ユーザーが見つかりません")
        data["users"].remove(user)
        au.save_users(data)
    print(f"🗑️ Admin user deleted: {username} (by {me})")
    return {"status": "deleted", "username": username}

@app.post("/admin/api/users/{username}/reset-mfa")
async def reset_admin_mfa(username: str, me: str = Depends(verify_admin)):
    """スマホ紛失・機種変更時: 対象ユーザーのMFAを解除（次回ログイン時に再登録）。ログイン中の端末も無効化。"""
    with au._users_lock:
        data = au.load_users()
        user = au.find_user(data, username)
        if not user:
            raise HTTPException(status_code=404, detail="ユーザーが見つかりません")
        user.update({"mfa_enabled": False, "totp_secret": "", "pending_totp_secret": "",
                     "totp_last_step": 0, "recovery_codes": [],
                     "token_epoch": user.get("token_epoch", 1) + 1})
        au.save_users(data)
    print(f"🔄 MFA reset: {username} (by {me})")
    return {"status": "ok", "username": username}

@app.post("/admin/api/users/{username}/reset-password")
async def reset_admin_password(username: str, body: dict, me: str = Depends(verify_admin)):
    """パスワード忘れ時: 一時パスワードを設定（本人は次回ログイン後に変更）。"""
    password = str(body.get("new_password", ""))
    problem = au.check_password_policy(password, username)
    if problem:
        raise HTTPException(status_code=400, detail=problem)
    with au._users_lock:
        data = au.load_users()
        user = au.find_user(data, username)
        if not user:
            raise HTTPException(status_code=404, detail="ユーザーが見つかりません")
        user["password_hash"] = au.hash_password(password)
        user["must_change_password"] = True
        user["token_epoch"] = user.get("token_epoch", 1) + 1
        au.save_users(data)
    print(f"🔄 Password reset: {username} (by {me})")
    return {"status": "ok", "username": username}

@app.get("/admin/users", response_class=HTMLResponse, include_in_schema=False)
def serve_admin_users():
    """管理画面 - 管理者アカウント管理"""
    f = admin_path / "users.html"
    if not f.exists():
        return HTMLResponse("<h1>admin users.html not found</h1>", status_code=404)
    return f.read_text(encoding="utf-8")

@app.get("/api/synonyms")
async def get_public_synonyms():
    """Synonyms.jsonã‚’è¿”ã™"""
    try:
        # 永続ディスク上の辞書を読む（以前は作業フォルダの synonyms.json を見ており、本番では見つからなかった）
        with open(SYNONYMS_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Synonymsèª­ã¿è¾¼ã¿ã‚¨ãƒ©ãƒ¼: {e}")
        return {}


# ============================================
# 設定API
# ============================================

@app.get("/api/config")
async def get_config():
    """設定を取得"""
    print("📋 Config read requested")
    
    if not CONFIG_PATH.exists():
        # デフォルト設定を作成
        default_config = {
            "faq_search_enabled": True,
            "similarity_threshold": DEFAULT_SIMILARITY_THRESHOLD,
            "semantic_weight": SEMANTIC_WEIGHT,
            "title_weight": TITLE_WEIGHT
        }
        try:
            with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
                json.dump(default_config, f, ensure_ascii=False, indent=2)
            print(f"✅ Created default config.json")
        except Exception as e:
            print(f"❌ Failed to create config.json: {e}")
        return default_config
    
    try:
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            config = json.load(f)
        print(f"✅ Config loaded: {config}")
        return config
    except Exception as e:
        print(f"❌ Config read error: {e}")
        return {
            "faq_search_enabled": True,
            "similarity_threshold": DEFAULT_SIMILARITY_THRESHOLD,
            "semantic_weight": SEMANTIC_WEIGHT,
            "title_weight": TITLE_WEIGHT
        }


# ============================================================
# ファイル管理API（配布ファイル）
# 【段階1: ファイルのR2移行 2026-12】
#   - 保存先は file_storage.py にまとめ、環境変数 FILE_STORAGE で切り替える
#       local（既定）: これまでどおり Render の Disk（DATA_DIR/files/）
#       r2          : Cloudflare R2。ダウンロードは R2 の一時URL（署名付きURL）から直接届き、
#                     Render の外向き通信量にならない
#   - FAQ に貼る URL は /files/カテゴリ/ファイル名 のまま変わらない（既存のリンクも使える）
#   - ファイルごとに公開範囲（公開／社内限定）を設定できる。社内限定は社内ネットワークからのみ
#   - ダウンロードを記録し、管理画面にファイルごとのダウンロード数を表示する
# ============================================================

# カテゴリとディレクトリのマッピング（Disk 上のフォルダ名＝R2 上のキーの先頭部分）
FILE_CATEGORIES = {
    "manuals":    FILES_MANUALS,
    "tools":      FILES_TOOLS,
    "installers": FILES_INSTALLERS,
    "other":      FILES_OTHER,
}

CATEGORY_LABELS = {
    "manuals":    "手順書・マニュアル",
    "tools":      "便利ツール",
    "installers": "インストーラー",
    "other":      "その他",
}

# ダウンロード時にインライン表示するMIMEタイプ（PDFなど）
INLINE_MIME_TYPES = {
    ".pdf": "application/pdf",
}

# ファイルのMIMEタイプマッピング
MIME_TYPES = {
    ".pdf":  "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".doc":  "application/msword",
    ".xls":  "application/vnd.ms-excel",
    ".zip":  "application/zip",
    ".exe":  "application/octet-stream",
    ".msi":  "application/octet-stream",
    ".reg":  "application/octet-stream",
    ".txt":  "text/plain; charset=utf-8",
    ".png":  "image/png",
    ".jpg":  "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif":  "image/gif",
}

# 公開範囲
VISIBILITY_LABELS = {"public": "公開", "internal": "社内限定"}
DEFAULT_VISIBILITY = "public"   # 既存ファイル・未設定のファイルは「公開」（これまでの動きと同じ）

# ファイル台帳（公開範囲など）とダウンロード記録の保存先（段階2で Supabase へ移す予定）
FILES_META_PATH     = DATA_DIR / "files_meta.json"
FILE_DOWNLOADS_PATH = DATA_DIR / "file_downloads.jsonl"   # 追記専用。IPアドレスは保存しない

# 保存先（Disk または R2）。R2 の設定に不備があれば Disk で動かし、警告を管理画面に出す
file_store, file_store_warning = fs.create_storage(FILES_DIR)
print(f"📦 File storage: {file_store.label}" + (f" (bucket: {file_store.bucket})" if file_store.name == "r2" else ""))

_files_meta_lock = threading.Lock()
_downloads_lock = threading.Lock()


def get_mime_type(filename: str) -> str:
    """ファイルのMIMEタイプを取得"""
    ext = pathlib.Path(filename).suffix.lower()
    return MIME_TYPES.get(ext, "application/octet-stream")


def get_file_category_dir(category: str) -> pathlib.Path:
    """カテゴリのディレクトリを取得（カテゴリ名の確認を兼ねる）"""
    if category not in FILE_CATEGORIES:
        raise HTTPException(status_code=400, detail=f"Invalid category: {category}")
    return FILE_CATEGORIES[category]


def _safe_filename(filename: str) -> str:
    """フォルダを含まないファイル名に限定する（パストラバーサル対策）。不正なら空文字"""
    name = pathlib.Path(str(filename or "")).name
    if not name or name.startswith(".") or name.endswith(".uploading"):
        return ""
    return name


def _file_key(category: str, filename: str) -> str:
    return f"{category}/{filename}"


# ---- ファイル台帳（公開範囲など）----
def _load_files_meta() -> Dict[str, Any]:
    if not FILES_META_PATH.exists():
        return {"files": {}}
    try:
        with open(FILES_META_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data.get("files"), dict):
            data["files"] = {}
        return data
    except Exception as e:
        # 読めない場合は全ファイル「公開」扱いになる。社内限定ファイルが見えてしまわないよう強く警告する
        print(f"⚠️ files_meta.json の読み込みに失敗しました（公開範囲が既定値になります）: {e}")
        return {"files": {}, "_load_error": str(e)}


def _save_files_meta(meta: Dict[str, Any]) -> None:
    meta = {k: v for k, v in meta.items() if not k.startswith("_")}
    tmp = FILES_META_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    tmp.replace(FILES_META_PATH)   # 書き込みが終わってから置き換える（途中で失敗しても壊れない）


def _visibility_of(category: str, filename: str, meta: Optional[Dict[str, Any]] = None) -> str:
    meta = meta if meta is not None else _load_files_meta()
    v = (meta["files"].get(_file_key(category, filename)) or {}).get("visibility")
    return v if v in VISIBILITY_LABELS else DEFAULT_VISIBILITY


def _set_file_meta(category: str, filename: str, **fields) -> None:
    with _files_meta_lock:
        meta = _load_files_meta()
        if meta.get("_load_error"):
            raise HTTPException(500, "ファイル台帳（files_meta.json）が読めないため保存を中止しました")
        entry = meta["files"].setdefault(_file_key(category, filename), {})
        entry.update(fields)
        _save_files_meta(meta)


def _remove_file_meta(category: str, filename: str) -> None:
    with _files_meta_lock:
        meta = _load_files_meta()
        if meta.get("_load_error"):
            return
        if meta["files"].pop(_file_key(category, filename), None) is not None:
            _save_files_meta(meta)


# ---- アクセス元の判定（社内限定ファイル用）----
def _trusted_client_ip(request: Request) -> Optional[str]:
    """公開範囲の判定に使うアクセス元IP。

    Render は X-Forwarded-For を書き換えずに追記するため、先頭の値はお客様側で偽装できる。
    そのため、Render の前段にある Cloudflare が付ける（お客様側では偽装できない）
    CF-Connecting-IP / True-Client-IP を使う。どちらもない場合（ローカル実行など）は接続元を使う。
    """
    for h in ("cf-connecting-ip", "true-client-ip"):
        v = (request.headers.get(h) or "").strip()
        if v:
            try:
                return str(ipaddress.ip_address(v))
            except ValueError:
                pass
    host = request.client.host if request.client else ""
    try:
        return str(ipaddress.ip_address(host)) if host else None
    except ValueError:
        return None


def _is_internal_request(request: Request) -> bool:
    """社内ネットワーク（管理画面で登録したIP範囲）からのアクセスか。未登録なら常に False（安全側）"""
    nets = _load_internal_networks()
    ip = _trusted_client_ip(request)
    if not nets or not ip:
        return False
    try:
        addr = ipaddress.ip_address(ip)
        return any(addr in n for n in nets if n.version == addr.version)
    except Exception as e:
        print(f"⚠️ Internal network check failed: {e}")
        return False


# ---- ダウンロード記録 ----
_download_counts_cache: Dict[str, Any] = {"mtime": None, "counts": {}}


def _log_file_download(category: str, filename: str, result: str, request: Request) -> None:
    """ダウンロードを1行追記する。result: ok / denied / not_found / error（IPアドレスは保存しない）"""
    try:
        row = {"ts": datetime.now(timezone.utc).isoformat(), "category": category,
               "filename": filename, "result": result,
               "net": "in" if _is_internal_request(request) else ("out" if _load_internal_networks() else "")}
        with _downloads_lock:
            with open(FILE_DOWNLOADS_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"⚠️ Download log write failed: {e}")   # 記録に失敗してもダウンロードは止めない


def _download_counts() -> Dict[str, int]:
    """ファイルごとのダウンロード数（result=ok の件数）。ファイルが更新された時だけ数え直す"""
    try:
        if not FILE_DOWNLOADS_PATH.exists():
            return {}
        mt = FILE_DOWNLOADS_PATH.stat().st_mtime
        if mt != _download_counts_cache["mtime"]:
            counts: Dict[str, int] = {}
            with open(FILE_DOWNLOADS_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("result") == "ok":
                        k = _file_key(r.get("category", ""), r.get("filename", ""))
                        counts[k] = counts.get(k, 0) + 1
            _download_counts_cache.update(mtime=mt, counts=counts)
        return _download_counts_cache["counts"]
    except Exception as e:
        print(f"⚠️ Download log read failed: {e}")
        return {}


# ---- お客様向けのお知らせ画面（ダウンロードできない場合）----
def _file_notice_page(title: str, message: str, status_code: int) -> HTMLResponse:
    html = f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>body{{margin:0;font-family:-apple-system,"Segoe UI",Meiryo,"Yu Gothic",sans-serif;background:#f5f7fa;color:#1f2937}}
.box{{max-width:520px;margin:12vh auto;padding:32px;background:#fff;border-top:4px solid #0066cc;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,.08)}}
h1{{font-size:20px;margin:0 0 12px}}p{{line-height:1.8;margin:0}}</style></head>
<body><div class="box"><h1>{title}</h1><p>{message}</p></div></body></html>"""
    return HTMLResponse(html, status_code=status_code, headers={"Cache-Control": "no-store"})


def _storage_info(request: Optional[Request] = None) -> Dict[str, Any]:
    info = {
        "backend": file_store.name,
        "label": file_store.label,
        "bucket": getattr(file_store, "bucket", None),
        "warning": file_store_warning,
        "url_expires_seconds": fs.url_expires_seconds() if file_store.name == "r2" else None,
        "internal_networks_set": bool(_load_internal_networks()),
        "r2_configured": all(fs.r2_settings_from_env()[k] for k in ("access_key_id", "secret_access_key", "bucket")),
    }
    if request is not None:
        # 管理者が今いる場所が「社内」と判定されるか（社内限定ファイルの動作確認用）
        info["you_are_internal"] = _is_internal_request(request)
    return info


# ---- 管理画面用API ----
@app.get("/admin/api/files/storage", dependencies=[Depends(verify_admin)])
async def get_file_storage_info(request: Request):
    """保存先（Disk / R2）と設定状況"""
    return _storage_info(request)


@app.get("/admin/api/files", dependencies=[Depends(verify_admin)])
async def list_files(request: Request, category: str = "all"):
    """ファイル一覧を取得（公開範囲・ダウンロード数つき）"""
    if category != "all" and category not in FILE_CATEGORIES:
        raise HTTPException(status_code=400, detail=f"Invalid category: {category}")
    cats = list(FILE_CATEGORIES) if category == "all" else [category]
    meta = _load_files_meta()
    counts = _download_counts()
    result = []
    for cat_key in cats:
        try:
            items = await run_in_threadpool(file_store.list, cat_key)
        except fs.StorageError as e:
            raise HTTPException(status_code=502, detail=str(e))
        for it in items:
            name = it["filename"]
            vis = _visibility_of(cat_key, name, meta)
            result.append({
                "category":         cat_key,
                "category_label":   CATEGORY_LABELS.get(cat_key, cat_key),
                "filename":         name,
                "size":             it["size"],
                "size_label":       _format_size(it["size"]),
                "modified":         it["modified"],
                "url":              f"/files/{cat_key}/{name}",
                "mime_type":        get_mime_type(name),
                "visibility":       vis,
                "visibility_label": VISIBILITY_LABELS[vis],
                "downloads":        counts.get(_file_key(cat_key, name), 0),
            })
    return {"files": result, "total": len(result), "storage": _storage_info(request),
            "meta_error": meta.get("_load_error")}


@app.post("/admin/api/files/{category}")
async def upload_file(category: str, file: UploadFile, visibility: str = Query(DEFAULT_VISIBILITY),
                      admin_user: str = Depends(verify_admin)):
    """ファイルをアップロード（保存先は FILE_STORAGE の設定に従う）"""
    get_file_category_dir(category)
    if visibility not in VISIBILITY_LABELS:
        raise HTTPException(status_code=400, detail=f"Invalid visibility: {visibility}")
    safe_name = _safe_filename(file.filename)
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid filename")

    try:
        if await run_in_threadpool(file_store.exists, category, safe_name):
            raise HTTPException(status_code=409, detail=f"File already exists: {safe_name}")
        size = await run_in_threadpool(file_store.save, category, safe_name, file.file, get_mime_type(safe_name))
    except fs.StorageError as e:
        raise HTTPException(status_code=502, detail=f"Upload failed: {e}")

    _set_file_meta(category, safe_name, visibility=visibility,
                   uploaded_at=datetime.now(timezone.utc).isoformat(), uploaded_by=admin_user)
    print(f"📤 File uploaded: {category}/{safe_name} ({_format_size(size)}, {file_store.label}, {visibility})")
    return {
        "status":     "ok",
        "category":   category,
        "filename":   safe_name,
        "size":       size,
        "size_label": _format_size(size),
        "url":        f"/files/{category}/{safe_name}",
        "visibility": visibility,
        "storage":    file_store.name,
    }


@app.delete("/admin/api/files/{category}/{filename}", dependencies=[Depends(verify_admin)])
async def delete_file(category: str, filename: str):
    """ファイルを削除"""
    get_file_category_dir(category)
    safe_name = _safe_filename(filename)
    try:
        if not safe_name or not await run_in_threadpool(file_store.exists, category, safe_name):
            raise HTTPException(status_code=404, detail="File not found")
        await run_in_threadpool(file_store.delete, category, safe_name)
    except fs.StorageError as e:
        raise HTTPException(status_code=502, detail=str(e))
    _remove_file_meta(category, safe_name)
    print(f"🗑️ File deleted: {category}/{safe_name} ({file_store.label})")
    return {"status": "ok", "deleted": safe_name}


@app.put("/admin/api/files/{category}/{filename}/visibility")
async def set_file_visibility(category: str, filename: str, body: dict, admin_user: str = Depends(verify_admin)):
    """公開範囲を変更する。body: {"visibility": "public" | "internal"}"""
    get_file_category_dir(category)
    safe_name = _safe_filename(filename)
    vis = str((body or {}).get("visibility", ""))
    if vis not in VISIBILITY_LABELS:
        raise HTTPException(status_code=400, detail=f"Invalid visibility: {vis}")
    try:
        if not safe_name or not await run_in_threadpool(file_store.exists, category, safe_name):
            raise HTTPException(status_code=404, detail="File not found")
    except fs.StorageError as e:
        raise HTTPException(status_code=502, detail=str(e))
    _set_file_meta(category, safe_name, visibility=vis,
                   visibility_updated_at=datetime.now(timezone.utc).isoformat(), visibility_updated_by=admin_user)
    warning = None
    if vis == "internal" and not _load_internal_networks():
        warning = "社内ネットワークが未登録のため、このファイルは誰もダウンロードできません。管理画面で社内ネットワークを登録してください。"
    print(f"🔒 File visibility: {category}/{safe_name} -> {vis} by {admin_user}")
    return {"status": "ok", "visibility": vis, "visibility_label": VISIBILITY_LABELS[vis], "warning": warning}


@app.get("/admin/api/files/{category}/{filename}/link", dependencies=[Depends(verify_admin)])
async def get_admin_file_link(category: str, filename: str):
    """管理者が中身を確認するためのURL（社外からでも社内限定ファイルを開けるよう、R2 では一時URLを返す）"""
    get_file_category_dir(category)
    safe_name = _safe_filename(filename)
    if not safe_name:
        raise HTTPException(status_code=404, detail="File not found")
    if file_store.name == "r2":
        try:
            return {"url": await run_in_threadpool(file_store.presigned_url, category, safe_name, 300)}
        except fs.StorageError as e:
            raise HTTPException(status_code=502, detail=str(e))
    return {"url": f"/files/{category}/{safe_name}"}


# ---- Disk → R2 のコピー（移行）----
# 手順: ① R2 の環境変数を設定（FILE_STORAGE は local のまま）→ ② 管理画面で確認してコピー
#      → ③ FILE_STORAGE=r2 に変更して再デプロイ → ④ もう一度コピー（切り替えの間に増えたファイルの分）
# Disk のファイルは消さない（段階2で Disk を外すまで予備として残す）。
_migration_state: Dict[str, Any] = {"running": False, "started_at": None, "finished_at": None,
                                    "progress": None, "result": None, "error": None}


@app.get("/admin/api/files-migrate/plan", dependencies=[Depends(verify_admin)])
async def plan_migrate_to_r2():
    """Disk → R2 のコピー内容を確認する（何も変更しない）"""
    try:
        r2 = await run_in_threadpool(fs.create_r2_storage)
        plan = await run_in_threadpool(fs.migrate_local_to_r2, fs.LocalFileStorage(FILES_DIR), r2,
                                       list(FILE_CATEGORIES), get_mime_type, False)
    except fs.StorageError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return plan


@app.post("/admin/api/files-migrate/start")
async def start_migrate_to_r2(admin_user: str = Depends(verify_admin)):
    """Disk → R2 のコピーを開始する（裏で実行。進み具合は /status で確認）"""
    if _migration_state["running"]:
        raise HTTPException(status_code=409, detail="コピーを実行中です")
    try:
        r2 = fs.create_r2_storage()
    except fs.StorageError as e:
        raise HTTPException(status_code=400, detail=str(e))

    def progress(i, n, item):
        _migration_state["progress"] = {"done": i, "total": n, "current": f"{item['category']}/{item['filename']}"}

    def run():
        try:
            res = fs.migrate_local_to_r2(fs.LocalFileStorage(FILES_DIR), r2, list(FILE_CATEGORIES),
                                         get_mime_type, True, progress)
            _migration_state["result"] = res
            print(f"📦 Disk→R2 copy finished by {admin_user}: copied={res['copied']} "
                  f"skipped={res['skipped']} failed={res['failed']}")
        except Exception as e:
            _migration_state["error"] = str(e)
            print(f"⚠️ Disk→R2 copy failed: {e}")
        finally:
            _migration_state["running"] = False
            _migration_state["finished_at"] = datetime.now(timezone.utc).isoformat()

    _migration_state.update(running=True, started_at=datetime.now(timezone.utc).isoformat(),
                            finished_at=None, progress=None, result=None, error=None)
    threading.Thread(target=run, daemon=True).start()
    return {"status": "started"}


@app.get("/admin/api/files-migrate/status", dependencies=[Depends(verify_admin)])
async def status_migrate_to_r2():
    return _migration_state


# ---- お客様向け: ファイルのダウンロード（FAQ のリンク先）----
@app.get("/files/{category}/{filename}")
async def download_file(category: str, filename: str, request: Request):
    """ファイルをダウンロード（FAQから参照用）。

    公開範囲を確認してから、R2 の場合は一時URLへ案内（リダイレクト）し、Disk の場合はそのまま返す。
    """
    safe_name = _safe_filename(filename)
    if category not in FILE_CATEGORIES or not safe_name:
        return _file_notice_page("ファイルが見つかりません",
                                 "お探しのファイルは見つかりませんでした。リンクが古い可能性があります。", 404)

    # 社内限定ファイルは、社内ネットワークからのアクセスのみ許可する
    if _visibility_of(category, safe_name) == "internal" and not _is_internal_request(request):
        _log_file_download(category, safe_name, "denied", request)
        return _file_notice_page("このファイルは社内限定です",
                                 "このファイルは社内ネットワークからのみダウンロードできます。", 403)

    try:
        exists = await run_in_threadpool(file_store.exists, category, safe_name)
    except fs.StorageError as e:
        print(f"⚠️ File check failed: {category}/{safe_name}: {e}")
        _log_file_download(category, safe_name, "error", request)
        return _file_notice_page("一時的にダウンロードできません",
                                 "ただいまファイルを取得できません。しばらくしてからもう一度お試しください。", 503)
    if not exists:
        _log_file_download(category, safe_name, "not_found", request)
        return _file_notice_page("ファイルが見つかりません",
                                 "お探しのファイルは見つかりませんでした。リンクが古い可能性があります。", 404)

    _log_file_download(category, safe_name, "ok", request)

    if file_store.name == "r2":
        # R2 の一時URLへ案内する。ファイルの中身は R2 から直接届くため、Render の通信量にならない
        try:
            url = await run_in_threadpool(file_store.presigned_url, category, safe_name, fs.url_expires_seconds())
        except fs.StorageError as e:
            print(f"⚠️ Presigned URL failed: {category}/{safe_name}: {e}")
            return _file_notice_page("一時的にダウンロードできません",
                                     "ただいまファイルを取得できません。しばらくしてからもう一度お試しください。", 503)
        # 一時URLは毎回作り直すため、ブラウザや途中のサーバーに案内先を保存させない
        return RedirectResponse(url, status_code=302, headers={"Cache-Control": "no-store"})

    # Disk の場合（FILE_STORAGE=local）: これまでどおり Render から配信する
    return StreamingResponse(
        file_store.open_stream(category, safe_name),
        media_type=get_mime_type(safe_name),
        headers={"Content-Disposition": fs.content_disposition(safe_name)},
    )

def _format_size(size_bytes: int) -> str:
    """ファイルサイズを人間が読みやすい形式に変換"""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 ** 3:
        return f"{size_bytes / 1024 ** 2:.1f} MB"
    else:
        return f"{size_bytes / 1024 ** 3:.1f} GB"


@app.get("/admin/api/config", dependencies=[Depends(verify_admin)])
async def get_admin_config():
    """設定を取得（管理画面用）"""
    return await get_config()


@app.put("/admin/api/config", dependencies=[Depends(verify_admin)])
async def update_config(config_data: dict):
    """設定を更新"""
    print(f"⚙️ Updating config: {config_data}")
    
    try:
        # config.jsonに書き込み
        with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, ensure_ascii=False, indent=2)
        
        # 書き込み確認
        with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
            saved_config = json.load(f)
        
        print(f"✅ Config saved successfully: {saved_config}")
        return {"status": "ok", "config": saved_config}
    except Exception as e:
        print(f"❌ Config update error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to update config: {str(e)}")

# ============================================
# 外部システム連携API (/api/v1/*)  ※ APIキー認証(X-API-Key)
# ============================================
# 管理画面用の /admin/api/* とは別に、パートナー企業や社内の
# 他システムから安全にFAQ・ログを参照/更新できるようにするAPI。

# ---- FAQ 参照・追加・更新 ----

@app.get("/api/v1/faq")
async def api_v1_list_faq(
    offset: int = 0,
    limit: int = 50,
    q: str = "",
    category: str = "",
    api_key_name: str = Depends(verify_api_key),
):
    """FAQ一覧取得（キーワード・カテゴリ絞り込み対応）"""
    await state.ensure_faq_loaded()
    items = state.faq_items_flat

    if category:
        items = [i for i in items if i.get("category", "") == category]
    if q:
        q_lower = q.lower()
        items = [
            i for i in items
            if q_lower in i.get("question", "").lower()
            or q_lower in i.get("answer", "").lower()
            or any(q_lower in kw.lower() for kw in i.get("keywords", []))
        ]

    total = len(items)
    page_items = items[offset:offset + limit]
    return {"items": page_items, "total": total, "has_more": (offset + limit) < total}

@app.get("/api/v1/faq/{faq_id}")
async def api_v1_get_faq(faq_id: str, api_key_name: str = Depends(verify_api_key)):
    """FAQ単体参照（一覧APIと同じ正規化済みフィールド構成で返す）"""
    await state.ensure_faq_loaded()
    item = next((i for i in state.faq_items_flat if i.get("id") == faq_id), None)
    if not item:
        raise HTTPException(404, f"FAQ item '{faq_id}' not found")
    return item

@app.post("/api/v1/faq")
async def api_v1_create_faq(item: dict, background_tasks: BackgroundTasks, api_key_name: str = Depends(verify_api_key)):
    """FAQ新規追加（外部システムから）"""
    faq_id = await _create_faq_item_internal(item, changed_by=api_key_name)
    background_tasks.add_task(reload_faq_data)
    return {"status": "created", "id": faq_id}

@app.put("/api/v1/faq/{faq_id}")
async def api_v1_update_faq(faq_id: str, item: dict, background_tasks: BackgroundTasks, api_key_name: str = Depends(verify_api_key)):
    """FAQ更新（外部システムから）"""
    await _update_faq_item_internal(faq_id, item, changed_by=api_key_name)
    background_tasks.add_task(reload_faq_data)
    return {"status": "updated", "id": faq_id}

@app.get("/api/v1/faq/{faq_id}/history")
async def api_v1_get_faq_history(faq_id: str, api_key_name: str = Depends(verify_api_key)):
    """FAQ変更履歴の参照（作成・更新・削除の記録）"""
    return {"faq_id": faq_id, "history": get_faq_history(faq_id)}

# ---- 検索・クリックログ参照 ----

@app.get("/api/v1/logs")
async def api_v1_get_logs(
    type: str = Query("", description="faq または video で絞り込み。空の場合は全件"),
    date_from: str = Query("", description="YYYY-MM-DD形式。指定日以降のログのみ"),
    date_to: str = Query("", description="YYYY-MM-DD形式。指定日以前のログのみ"),
    offset: int = 0,
    limit: int = 100,
    api_key_name: str = Depends(verify_api_key),
):
    """検索・クリックの生ログを参照する"""
    rows = parse_logs()

    if type:
        rows = [r for r in rows if r.get("result_type") == type]
    if date_from:
        try:
            df = datetime.strptime(date_from, "%Y-%m-%d")
            rows = [r for r in rows if r["dt"].replace(tzinfo=None) >= df]
        except ValueError:
            raise HTTPException(400, "date_from must be in YYYY-MM-DD format")
    if date_to:
        try:
            dt_to = datetime.strptime(date_to, "%Y-%m-%d")
            rows = [r for r in rows if r["dt"].replace(tzinfo=None) <= dt_to]
        except ValueError:
            raise HTTPException(400, "date_to must be in YYYY-MM-DD format")

    total = len(rows)
    # 新しい順に並べ替えてページング
    rows_sorted = sorted(rows, key=lambda r: r["dt"], reverse=True)
    page_rows = rows_sorted[offset:offset + limit]

    logs = [
        {
            "timestamp": r["dt"].isoformat(),
            "type": r.get("result_type", ""),
            "query": r.get("query", ""),
            "result_id": r.get("result_id", ""),
        }
        for r in page_rows
    ]
    return {"logs": logs, "total": total, "has_more": (offset + limit) < total}

@app.get("/api/v1/logs/summary")
async def api_v1_logs_summary(month: str = Query(..., description="YYYY-MM形式"), api_key_name: str = Depends(verify_api_key)):
    """月別サマリー（日別件数・FAQ/動画別トップキーワード）"""
    return await get_log_summary(month)

@app.get("/api/v1/ranking/faq")
async def api_v1_ranking_faq(limit: int = 10, api_key_name: str = Depends(verify_api_key)):
    """FAQクリックランキング"""
    return await get_faq_ranking(limit)

@app.get("/api/v1/ranking/video")
async def api_v1_ranking_video(limit: int = 10, api_key_name: str = Depends(verify_api_key)):
    """動画クリックランキング"""
    return await get_video_ranking(limit)

# ---- APIキー管理（管理画面のBasic認証で保護） ----

@app.get("/admin/api/apikeys", dependencies=[Depends(verify_admin)])
async def admin_list_api_keys():
    """APIキー一覧（キー本体はマスクして返す）"""
    keys = load_api_keys()
    masked = [
        {
            "name": k.get("name", ""),
            "enabled": k.get("enabled", True),
            "created_at": k.get("created_at", ""),
            "key_preview": (k.get("key", "")[:6] + "..." + k.get("key", "")[-4:]) if len(k.get("key", "")) > 10 else "****",
        }
        for k in keys
    ]
    return {"keys": masked}

@app.post("/admin/api/apikeys", dependencies=[Depends(verify_admin)])
async def admin_create_api_key(payload: dict):
    """
    新規APIキーを発行する。
    payload例: {"name": "グラフテック連携システム"}
    発行したキーの平文はこのレスポンスでのみ返却される（以降はマスク表示のみ）。
    """
    name = (payload.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "name is required")

    keys = load_api_keys()
    if any(k.get("name") == name for k in keys):
        raise HTTPException(400, f"API key with name '{name}' already exists")

    new_key = secrets.token_urlsafe(32)
    keys.append({
        "key": new_key,
        "name": name,
        "enabled": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    save_api_keys(keys)

    return {"status": "created", "name": name, "key": new_key}

@app.delete("/admin/api/apikeys/{name}", dependencies=[Depends(verify_admin)])
async def admin_delete_api_key(name: str):
    """APIキーを削除する"""
    keys = load_api_keys()
    new_keys = [k for k in keys if k.get("name") != name]
    if len(new_keys) == len(keys):
        raise HTTPException(404, f"API key '{name}' not found")
    save_api_keys(new_keys)
    return {"status": "deleted", "name": name}

@app.patch("/admin/api/apikeys/{name}", dependencies=[Depends(verify_admin)])
async def admin_toggle_api_key(name: str, payload: dict):
    """APIキーの有効/無効を切り替える。payload例: {"enabled": false}"""
    keys = load_api_keys()
    found = False
    for k in keys:
        if k.get("name") == name:
            k["enabled"] = bool(payload.get("enabled", True))
            found = True
            break
    if not found:
        raise HTTPException(404, f"API key '{name}' not found")
    save_api_keys(keys)
    return {"status": "updated", "name": name}


if __name__ == "__main__":
    import uvicorn
    try:
        port = int(os.getenv("PORT", 8000))
        print(f"🚀 Starting server on port {port}")
        uvicorn.run(app, host="0.0.0.0", port=port)
    except Exception as e:
        print(f"❌ Failed to start server: {e}")
        import traceback
        traceback.print_exc()
        raise
