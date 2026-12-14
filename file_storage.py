"""
配布ファイルの保存先をまとめる部品（段階1: ファイルのR2移行 2026-12）

マニュアル・ツール・インストーラーなどの「配布ファイル」の保存・一覧・削除・配布を
この部品にまとめ、保存先を環境変数1つで切り替えられるようにする。

  FILE_STORAGE=local  … これまでどおり Render の Disk（DATA_DIR/files/）に保存する（既定）
  FILE_STORAGE=r2     … Cloudflare R2 に保存する。ダウンロードは R2 から直接届くため、
                        Render の外向き通信量にならない

■ R2 を使うときに必要な環境変数（Render の Environment に設定する）
  R2_ACCOUNT_ID         Cloudflare のアカウントID
  R2_ACCESS_KEY_ID      R2 の APIトークン（アクセスキーID）
  R2_SECRET_ACCESS_KEY  R2 の APIトークン（シークレットアクセスキー）
  R2_BUCKET             バケット名（例: toray-acs-support-files）
  FILE_URL_EXPIRES_SECONDS  一時URLの有効期限（秒）。省略時 600（10分）

  ※ FILE_STORAGE=r2 なのに上の値が足りない場合は、安全のため Disk（local）で動かし、
     管理画面の「ファイル管理」に警告を出す（サービスは止めない）。

■ 必要なライブラリ
  R2 を使う場合のみ boto3（requirements.txt に記載済み）。local の場合は不要。

■ R2 上のファイルの置き場所（キー）
  「カテゴリ/ファイル名」（例: manuals/設定手順書.pdf）。Disk のフォルダ構成と同じにして、
  FAQ に貼ってある /files/カテゴリ/ファイル名 のリンクをそのまま使えるようにしている。
"""

from __future__ import annotations

import os
import pathlib
import urllib.parse
from datetime import datetime, timezone
from typing import Any, BinaryIO, Dict, Iterator, List, Optional

DEFAULT_URL_EXPIRES_SECONDS = 600          # 一時URLの有効期限の既定値（10分）
MAX_URL_EXPIRES_SECONDS = 7 * 24 * 3600    # R2 の署名付きURLの上限（7日）

# PDF はブラウザ内で表示し、それ以外はダウンロードさせる（これまでの動きと同じ）
INLINE_EXTENSIONS = {".pdf"}


def content_disposition(filename: str) -> str:
    """ダウンロード時のファイル名を指定するヘッダー値を作る。

    HTTPヘッダーには ASCII 文字しか使えないため、日本語のファイル名は
    パーセントエンコード（RFC 5987 の filename*）で書く。
    """
    encoded = urllib.parse.quote(filename)
    kind = "inline" if pathlib.Path(filename).suffix.lower() in INLINE_EXTENSIONS else "attachment"
    return f"{kind}; filename*=UTF-8''{encoded}"


class StorageError(Exception):
    """保存先の操作に失敗したとき（通信エラー・権限エラーなど）"""


# ------------------------------------------------------------
# Disk（Render の Persistent Disk）に保存する
# ------------------------------------------------------------
class LocalFileStorage:
    """これまでどおり DATA_DIR/files/<カテゴリ>/ に保存する"""

    name = "local"
    label = "Render Disk"

    def __init__(self, base_dir: pathlib.Path):
        self.base_dir = pathlib.Path(base_dir)

    def _path(self, category: str, filename: str) -> pathlib.Path:
        # 呼び出し側でもファイル名を無害化しているが、念のためここでもフォルダを含まない名前に限定する
        return self.base_dir / category / pathlib.Path(filename).name

    def exists(self, category: str, filename: str) -> bool:
        return self._path(category, filename).is_file()

    def list(self, category: str) -> List[Dict[str, Any]]:
        d = self.base_dir / category
        if not d.exists():
            return []
        out = []
        for f in sorted(d.iterdir()):
            if f.is_file() and not f.name.startswith("."):
                st = f.stat()
                out.append({
                    "filename": f.name,
                    "size": st.st_size,
                    "modified": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                })
        return out

    def size(self, category: str, filename: str) -> Optional[int]:
        p = self._path(category, filename)
        return p.stat().st_size if p.is_file() else None

    def save(self, category: str, filename: str, fileobj: BinaryIO, content_type: str) -> int:
        dest = self._path(category, filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".uploading")
        try:
            with open(tmp, "wb") as f:
                while chunk := fileobj.read(1024 * 1024):
                    f.write(chunk)
            tmp.replace(dest)   # 書き込みが最後まで終わってから本来の名前にする（途中で失敗しても壊れたファイルを残さない）
        except Exception as e:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise StorageError(f"ファイルの保存に失敗しました: {e}") from e
        return dest.stat().st_size

    def delete(self, category: str, filename: str) -> None:
        p = self._path(category, filename)
        if p.is_file():
            p.unlink()

    def open_stream(self, category: str, filename: str) -> Iterator[bytes]:
        """ファイルの中身を 1MB ずつ返す（Render からそのまま配信するときに使う）"""
        p = self._path(category, filename)
        with open(p, "rb") as f:
            while chunk := f.read(1024 * 1024):
                yield chunk

    def local_path(self, category: str, filename: str) -> pathlib.Path:
        return self._path(category, filename)

    def presigned_url(self, category: str, filename: str, expires: int) -> Optional[str]:
        return None   # Disk には一時URLの仕組みがない（Render から直接配信する）


# ------------------------------------------------------------
# Cloudflare R2 に保存する
# ------------------------------------------------------------
class R2FileStorage:
    """Cloudflare R2（S3互換API）に保存し、ダウンロードは署名付きURL（一時URL）で R2 から直接届ける"""

    name = "r2"
    label = "Cloudflare R2"

    def __init__(self, account_id: str, access_key_id: str, secret_access_key: str, bucket: str,
                 endpoint_url: Optional[str] = None):
        try:
            import boto3
            from botocore.config import Config
        except ImportError as e:   # requirements.txt に boto3 が入っていない場合
            raise StorageError("boto3 がインストールされていません（pip install boto3）") from e

        self.bucket = bucket
        self.endpoint_url = endpoint_url or f"https://{account_id}.r2.cloudflarestorage.com"
        cfg_kwargs: Dict[str, Any] = {
            "signature_version": "s3v4",
            "retries": {"max_attempts": 3, "mode": "standard"},   # 一時的な通信エラーは3回まで再試行
            "connect_timeout": 10,
            "read_timeout": 60,
        }
        # boto3 1.36以降は既定で追加のチェックサムを送る。R2 側の対応状況に左右されないよう「必要なときだけ」にする
        try:
            cfg = Config(request_checksum_calculation="when_required",
                         response_checksum_validation="when_required", **cfg_kwargs)
        except TypeError:   # 古い boto3 にはこの設定がない（その場合は元々送らないので問題ない）
            cfg = Config(**cfg_kwargs)
        self.client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name="auto",   # R2 はリージョンに "auto" を指定する
            config=cfg,
        )

    @staticmethod
    def _key(category: str, filename: str) -> str:
        return f"{category}/{pathlib.Path(filename).name}"

    def _head(self, category: str, filename: str) -> Optional[Dict[str, Any]]:
        from botocore.exceptions import ClientError
        try:
            return self.client.head_object(Bucket=self.bucket, Key=self._key(category, filename))
        except ClientError as e:
            code = str(e.response.get("Error", {}).get("Code", ""))
            if code in ("404", "NoSuchKey", "NotFound"):
                return None
            raise StorageError(f"R2 の確認に失敗しました: {code or e}") from e
        except Exception as e:
            raise StorageError(f"R2 に接続できませんでした: {e}") from e

    def exists(self, category: str, filename: str) -> bool:
        return self._head(category, filename) is not None

    def size(self, category: str, filename: str) -> Optional[int]:
        h = self._head(category, filename)
        return int(h["ContentLength"]) if h else None

    def list(self, category: str) -> List[Dict[str, Any]]:
        out = []
        try:
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=f"{category}/"):
                for obj in page.get("Contents", []) or []:
                    name = obj["Key"][len(category) + 1:]
                    if not name or "/" in name:   # サブフォルダは扱わない
                        continue
                    lm = obj.get("LastModified")
                    out.append({
                        "filename": name,
                        "size": int(obj.get("Size", 0)),
                        "modified": lm.astimezone(timezone.utc).isoformat() if lm else None,
                    })
        except Exception as e:
            raise StorageError(f"R2 のファイル一覧を取得できませんでした: {e}") from e
        out.sort(key=lambda x: x["filename"])
        return out

    def save(self, category: str, filename: str, fileobj: BinaryIO, content_type: str) -> int:
        try:
            # Content-Disposition をファイルに保存しておくと、R2 から直接ダウンロードしたときも
            # 日本語のファイル名が正しく付き、PDF はブラウザ内で表示される
            self.client.upload_fileobj(
                fileobj, self.bucket, self._key(category, filename),
                ExtraArgs={"ContentType": content_type,
                           "ContentDisposition": content_disposition(filename)},
            )
        except Exception as e:
            raise StorageError(f"R2 への保存に失敗しました: {e}") from e
        size = self.size(category, filename)
        if size is None:
            raise StorageError("R2 への保存後にファイルが見つかりません")
        return size

    def delete(self, category: str, filename: str) -> None:
        try:
            self.client.delete_object(Bucket=self.bucket, Key=self._key(category, filename))
        except Exception as e:
            raise StorageError(f"R2 のファイル削除に失敗しました: {e}") from e

    def presigned_url(self, category: str, filename: str, expires: int) -> str:
        expires = max(1, min(int(expires), MAX_URL_EXPIRES_SECONDS))
        try:
            return self.client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": self._key(category, filename)},
                ExpiresIn=expires,
            )
        except Exception as e:
            raise StorageError(f"一時URLの発行に失敗しました: {e}") from e


# ------------------------------------------------------------
# 環境変数から保存先を決める
# ------------------------------------------------------------
def url_expires_seconds() -> int:
    try:
        v = int(os.getenv("FILE_URL_EXPIRES_SECONDS", str(DEFAULT_URL_EXPIRES_SECONDS)))
    except ValueError:
        v = DEFAULT_URL_EXPIRES_SECONDS
    return max(60, min(v, MAX_URL_EXPIRES_SECONDS))


def r2_settings_from_env() -> Dict[str, str]:
    return {
        "account_id": os.getenv("R2_ACCOUNT_ID", "").strip(),
        "access_key_id": os.getenv("R2_ACCESS_KEY_ID", "").strip(),
        "secret_access_key": os.getenv("R2_SECRET_ACCESS_KEY", "").strip(),
        "bucket": os.getenv("R2_BUCKET", "").strip(),
        "endpoint_url": os.getenv("R2_ENDPOINT_URL", "").strip(),   # 通常は空でよい（テスト用）
    }


def create_r2_storage() -> R2FileStorage:
    """環境変数の設定で R2 に接続する（移行機能でも使う）。設定が足りなければ StorageError"""
    s = r2_settings_from_env()
    missing = [k for k in ("access_key_id", "secret_access_key", "bucket") if not s[k]]
    if not s["account_id"] and not s["endpoint_url"]:
        missing.insert(0, "account_id")
    if missing:
        names = {"account_id": "R2_ACCOUNT_ID", "access_key_id": "R2_ACCESS_KEY_ID",
                 "secret_access_key": "R2_SECRET_ACCESS_KEY", "bucket": "R2_BUCKET"}
        raise StorageError("R2 の設定が足りません: " + ", ".join(names[m] for m in missing))
    return R2FileStorage(s["account_id"], s["access_key_id"], s["secret_access_key"], s["bucket"],
                         endpoint_url=s["endpoint_url"] or None)


def create_storage(files_dir: pathlib.Path):
    """環境変数 FILE_STORAGE に応じて保存先を作る。

    戻り値: (保存先, 警告メッセージ or None)
    R2 の設定に不備がある場合はサービスを止めないよう Disk で動かし、警告を返す。
    """
    mode = os.getenv("FILE_STORAGE", "local").strip().lower()
    local = LocalFileStorage(files_dir)
    if mode != "r2":
        return local, None
    try:
        return create_r2_storage(), None
    except StorageError as e:
        msg = f"FILE_STORAGE=r2 ですが R2 を使えないため、Disk で動作しています（{e}）"
        print(f"⚠️ {msg}")
        return local, msg


def migrate_local_to_r2(local: LocalFileStorage, r2: R2FileStorage, categories: List[str],
                        content_type_of, execute: bool = False, progress=None) -> Dict[str, Any]:
    """Disk のファイルを R2 にコピーする（Disk のファイルは消さない）。

    execute=False のときは「何をコピーするか」の確認だけ行い、何も変更しない。
    同じ名前・同じサイズのファイルが R2 に既にあれば、コピー済みとして飛ばす（何度実行しても安全）。
    """
    plan: List[Dict[str, Any]] = []
    for cat in categories:
        for f in local.list(cat):
            r2_size = r2.size(cat, f["filename"])
            if r2_size == f["size"]:
                action = "skip"        # コピー済み
            elif r2_size is None:
                action = "copy"        # R2 にまだない
            else:
                action = "overwrite"   # R2 にあるがサイズが違う（途中で失敗した等）
            plan.append({"category": cat, "filename": f["filename"], "size": f["size"], "action": action})

    result = {"execute": execute, "total": len(plan), "copied": 0, "skipped": 0, "failed": 0,
              "bytes_to_copy": sum(p["size"] for p in plan if p["action"] != "skip"), "items": plan}
    for i, p in enumerate(plan):
        if p["action"] == "skip":
            result["skipped"] += 1
            continue
        if not execute:
            continue
        if progress:
            progress(i + 1, len(plan), p)
        try:
            with open(local.local_path(p["category"], p["filename"]), "rb") as fh:
                size = r2.save(p["category"], p["filename"], fh, content_type_of(p["filename"]))
            if size != p["size"]:
                raise StorageError(f"コピー後のサイズが一致しません（Disk {p['size']} / R2 {size}）")
            p["result"] = "ok"
            result["copied"] += 1
        except Exception as e:
            p["result"] = f"失敗: {e}"
            result["failed"] += 1
    return result
