"""生成動画のフレーム数・FPSを確認し、比較用の静止画一覧を作る。"""

import argparse
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    videos = sorted(args.run_dir.glob("*/video.mp4"))
    if not videos:
        raise SystemExit("生成済み動画がありません。")
    sheet = Image.new("RGB", (256 * 5, (141 + 30) * len(videos)), "white")
    draw = ImageDraw.Draw(sheet)
    results = []
    for row, path in enumerate(videos):
        settings = json.loads(path.with_name("settings.json").read_text())
        with imageio.get_reader(path, format="ffmpeg") as reader:
            meta = reader.get_meta_data()
            count = reader.count_frames()
            for col in range(5):
                index = round(col * (count - 1) / 4)
                frame = Image.fromarray(reader.get_data(index)).resize((256, 141))
                sheet.paste(frame, (col * 256, row * 171 + 30))
                draw.text((col * 256 + 3, row * 171 + 16), f"frame {index}", fill="black")
        draw.text((3, row * 171 + 2), path.parent.name, fill="black")
        assert count == settings["frames"], (path, count)
        assert abs(meta["fps"] - settings["fps"]) < 0.01, (path, meta["fps"])
        assert list(meta["size"]) == [settings["width"], settings["height"]], (path, meta["size"])
        results.append({
            "name": path.parent.name,
            "video": str(path.resolve()),
            "frames": count,
            "fps": meta["fps"],
            "size": meta["size"],
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "generation_seconds": settings["generation_seconds"],
            "peak_gpu_memory_gib": settings["peak_gpu_memory_gib"],
        })
    sheet.save(args.run_dir / "preview.jpg", quality=90)
    (args.run_dir / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
