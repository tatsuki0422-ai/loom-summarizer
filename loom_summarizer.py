#!/usr/bin/env python3
"""Loom動画要約CLIツール: URL → ダウンロード → 文字起こし → スクショ抽出

Claude Code と組み合わせて使うことを想定。
1. このスクリプトで動画DL・文字起こし・スクショ抽出まで自動化
2. Claude Code が transcript.json + screenshots を読み、要約MDを生成
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import click
import whisper
from PIL import Image
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()


def check_dependencies():
    """ffmpeg と yt-dlp が利用可能か確認"""
    for cmd in ("ffmpeg", "yt-dlp"):
        if not shutil.which(cmd):
            console.print(f"[red]エラー: {cmd} がインストールされていません。[/red]")
            sys.exit(1)


def download_video(url: str, output_dir: Path) -> tuple[Path, str]:
    """yt-dlpで動画をダウンロードし、(ファイルパス, タイトル)を返す"""
    video_path = output_dir / "video.mp4"

    # タイトル取得
    result = subprocess.run(
        ["yt-dlp", "--print", "title", "--no-download", url],
        capture_output=True, text=True, check=True,
    )
    title = result.stdout.strip() or "Loom動画"

    # フォーマット一覧を取得してmp4があるか確認
    fmt_result = subprocess.run(
        ["yt-dlp", "--list-formats", url],
        capture_output=True, text=True,
    )

    # mp4フォーマットがあればそれを優先、なければwebmをDLしてmp4にマージ
    if "mp4" in fmt_result.stdout:
        fmt_arg = ["-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"]
    else:
        fmt_arg = ["-f", "dash-cdn-original+dash-cdn-0/best"]

    subprocess.run(
        ["yt-dlp", *fmt_arg, "--merge-output-format", "mp4",
         "-o", str(video_path), url],
        check=True,
    )

    if not video_path.exists():
        candidates = list(output_dir.glob("video.*"))
        if candidates:
            video_path = candidates[0]
        else:
            raise FileNotFoundError("動画のダウンロードに失敗しました")

    return video_path, title


def extract_audio(video_path: Path, output_dir: Path) -> Path:
    """ffmpegで音声を抽出 (16kHz mono WAV)"""
    audio_path = output_dir / "audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path),
         "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
         str(audio_path)],
        capture_output=True, check=True,
    )
    return audio_path


def transcribe_audio(audio_path: Path, model_name: str, language: str | None) -> dict:
    """Whisperで文字起こし"""
    model = whisper.load_model(model_name)
    options = {"language": language} if language else {}
    return model.transcribe(str(audio_path), **options)


def format_timestamp(seconds: float) -> str:
    """秒をHH:MM:SS形式に変換"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def save_transcript(whisper_result: dict, output_dir: Path, title: str) -> Path:
    """文字起こし結果をJSON + テキストで保存"""
    segments = []
    for seg in whisper_result.get("segments", []):
        segments.append({
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"].strip(),
        })

    transcript_data = {
        "title": title,
        "text": whisper_result.get("text", ""),
        "segments": segments,
    }

    json_path = output_dir / "transcript.json"
    json_path.write_text(
        json.dumps(transcript_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # タイムスタンプ付きテキストも保存
    txt_path = output_dir / "transcript.txt"
    lines = []
    for seg in segments:
        ts = format_timestamp(seg["start"])
        lines.append(f"[{ts}] {seg['text']}")
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    return json_path


def extract_sample_screenshots(video_path: Path, output_dir: Path, interval: int = 30) -> list[Path]:
    """動画から一定間隔でスクリーンショットを抽出し、JPEG圧縮して保存"""
    screenshots_dir = output_dir / "screenshots"
    screenshots_dir.mkdir(exist_ok=True)

    # 動画の長さを取得
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(video_path)],
        capture_output=True, text=True,
    )
    duration = int(float(result.stdout.strip()))

    paths = []
    for t in range(5, duration, interval):
        ts = format_timestamp(t)
        png_tmp = screenshots_dir / f"{ts.replace(':', '_')}.png"
        jpg_path = screenshots_dir / f"{ts.replace(':', '_')}.jpg"

        subprocess.run(
            ["ffmpeg", "-y", "-ss", ts, "-i", str(video_path),
             "-frames:v", "1", "-q:v", "2", str(png_tmp)],
            capture_output=True,
        )

        if png_tmp.exists():
            # 720px幅にリサイズ + JPEG圧縮
            img = Image.open(png_tmp)
            ratio = 720 / img.width
            img = img.resize((720, int(img.height * ratio)), Image.LANCZOS)
            img.convert("RGB").save(jpg_path, format="JPEG", quality=60, optimize=True)
            png_tmp.unlink()
            paths.append(jpg_path)

    return paths


@click.command()
@click.argument("url")
@click.option("--model", default="small", help="Whisperモデル (tiny/base/small/medium/large)")
@click.option("--lang", default=None, help="言語コード (ja/en等。デフォルト: 自動検出)")
@click.option("--output", default=None, help="出力ディレクトリ (デフォルト: 動画タイトル名)")
@click.option("--interval", default=30, help="スクショ抽出間隔(秒)")
def main(url: str, model: str, lang: str | None, output: str | None, interval: int):
    """Loom動画のURLから文字起こし・スクショ付きデータを生成します。

    生成されたデータをClaude Codeに渡して要約Markdownを作成してください。
    """
    check_dependencies()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        # 1. 動画ダウンロード（仮ディレクトリに）
        task = progress.add_task("動画をダウンロード中...", total=None)
        tmp_dir = Path("_tmp_download")
        tmp_dir.mkdir(exist_ok=True)
        video_path, title = download_video(url, tmp_dir)
        progress.update(task, description=f"[green]ダウンロード完了: {title}[/green]")
        progress.stop_task(task)

        # 出力ディレクトリ確定（タイトル名 or --output 指定）
        output_dir = Path(output) if output else Path(title)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "screenshots").mkdir(exist_ok=True)

        # 動画を出力ディレクトリに移動
        final_video = output_dir / "video.mp4"
        shutil.move(str(video_path), str(final_video))
        shutil.rmtree(tmp_dir, ignore_errors=True)

        # 2. 音声抽出
        task = progress.add_task("音声を抽出中...", total=None)
        audio_path = extract_audio(final_video, output_dir)
        progress.update(task, description="[green]音声抽出完了[/green]")
        progress.stop_task(task)

        # 3. 文字起こし
        task = progress.add_task(f"文字起こし中 (model={model})...", total=None)
        whisper_result = transcribe_audio(audio_path, model, lang)
        json_path = save_transcript(whisper_result, output_dir, title)
        progress.update(task, description="[green]文字起こし完了[/green]")
        progress.stop_task(task)

        # 4. スクリーンショット抽出
        task = progress.add_task(f"スクショ抽出中 ({interval}秒間隔)...", total=None)
        screenshots = extract_sample_screenshots(final_video, output_dir, interval)
        progress.update(task, description=f"[green]スクショ {len(screenshots)}枚 抽出完了[/green]")
        progress.stop_task(task)

    # 一時ファイル削除
    audio_path.unlink(missing_ok=True)

    console.print()
    console.print(f"[bold green]完了！[/bold green]")
    console.print(f"  出力先: {output_dir}/")
    console.print(f"  文字起こし: {json_path.name}")
    console.print(f"  スクショ: {len(screenshots)}枚")
    console.print()
    console.print("[dim]次のステップ: Claude Code でこのフォルダを読み、要約MDを生成してください。[/dim]")


if __name__ == "__main__":
    main()
