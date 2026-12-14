"""
Disk の配布ファイルを Cloudflare R2 にコピーするスクリプト（段階1: ファイルのR2移行）

通常は管理画面の「ファイル管理」→「Disk のファイルを Cloudflare R2 へコピー」から実行する。
画面が使えない場合に、Render の Shell（サービスの画面 → Shell）から実行するためのもの。

■ 実行方法（Render の Shell で）
  python migrate_files_to_r2.py            … 確認だけ（何をコピーするか表示する。何も変更しない）
  python migrate_files_to_r2.py --execute  … 実際にコピーする

■ 前提
  - 環境変数 DATA_DIR（Disk の場所。Render では /data）と、R2 の設定
    R2_ACCOUNT_ID / R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY / R2_BUCKET が設定されていること
  - boto3 がインストールされていること（requirements.txt に記載済み）
  ※ Render の Disk はサービス本体からしか読めないため、自分のPCやビルド中には実行できない

■ 安全のための動き
  - Disk のファイルは消さない
  - R2 に同じ名前・同じサイズのファイルがあれば、コピー済みとして飛ばす（何度実行しても安全）
  - 1件失敗しても残りは続け、最後に失敗したファイルを表示する（終了コード 1）
"""

import argparse
import os
import pathlib
import sys

import file_storage as fs

CATEGORIES = ["manuals", "tools", "installers", "other"]   # main.py の FILE_CATEGORIES と同じ
MIME_TYPES = {".pdf": "application/pdf", ".zip": "application/zip", ".txt": "text/plain; charset=utf-8",
              ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
              ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
              ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
              ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
              ".doc": "application/msword", ".xls": "application/vnd.ms-excel"}


def mime_of(name: str) -> str:
    return MIME_TYPES.get(pathlib.Path(name).suffix.lower(), "application/octet-stream")


def main() -> int:
    ap = argparse.ArgumentParser(description="Disk の配布ファイルを Cloudflare R2 にコピーする")
    ap.add_argument("--execute", action="store_true", help="実際にコピーする（付けなければ確認だけ）")
    args = ap.parse_args()

    data_dir = pathlib.Path(os.getenv("DATA_DIR", "") or pathlib.Path(__file__).parent)
    files_dir = data_dir / "files"
    if not files_dir.exists():
        print(f"❌ Disk のファイル置き場が見つかりません: {files_dir}（DATA_DIR を確認してください）")
        return 1
    try:
        r2 = fs.create_r2_storage()
    except fs.StorageError as e:
        print(f"❌ {e}")
        return 1

    print(f"コピー元: {files_dir}\nコピー先: R2 バケット {r2.bucket}\n")

    def progress(i, n, item):
        print(f"  [{i}/{n}] {item['category']}/{item['filename']} をコピー中...", flush=True)

    res = fs.migrate_local_to_r2(fs.LocalFileStorage(files_dir), r2, CATEGORIES, mime_of,
                                 execute=args.execute, progress=progress)
    for it in res["items"]:
        mark = {"skip": "済", "copy": "新", "overwrite": "上"}[it["action"]]
        print(f"  [{mark}] {it['category']}/{it['filename']}  {it['size']:,} bytes  {it.get('result', '')}")
    print(f"\n対象 {res['total']} 件 / コピー対象 {res['total'] - res['skipped']} 件 "
          f"({res['bytes_to_copy']:,} bytes) / コピー済み {res['skipped']} 件")
    if not args.execute:
        print("※ 確認だけ行いました。コピーするには --execute を付けて実行してください。")
        return 0
    print(f"コピー {res['copied']} 件 / 失敗 {res['failed']} 件")
    return 1 if res["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
