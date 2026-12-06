"""Wan2.2 TI2V-5B でプロンプトから短い動画を生成する。"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default=(
        "2D Japanese anime. A young woman with short black hair stands on a quiet "
        "train platform at sunset. She turns toward the camera and smiles, "
        "her hair gently blowing in the wind. Clean line art, cel shading."
    ))
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--frames", type=int, default=121)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--batch", type=Path, help="プロンプト一覧の JSON ファイル")
    args = parser.parse_args()
    if args.frames < 1 or (args.frames - 1) % 4:
        parser.error("フレーム数は 4n+1 にしてください。")
    if args.width % 32 or args.height % 32:
        parser.error("幅・高さは32の倍数にしてください。")
    if not torch.cuda.is_available():
        raise SystemExit("GPU 計算ノード上で pixi run generate を実行してください。")

    model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    run_dir = ROOT / "outputs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir.mkdir(parents=True)
    cases = json.loads(args.batch.read_text(encoding="utf-8")) if args.batch else [
        {"name": "video", "prompt": args.prompt, "seed": args.seed}
    ]
    metadata_base = vars(args) | {
        "batch": str(args.batch) if args.batch else None,
        "model_id": model_id,
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }
    vae = AutoencoderKLWan.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    # Diffusers 0.35.2 の Wan2.2 VAE にはタイル復元時の既知の不具合がある。
    pipe.vae.disable_tiling()
    for case in cases:
        output_dir = run_dir / case["name"]
        output_dir.mkdir()
        metadata = metadata_base | case | {"status": "running"}
        metadata_path = output_dir / "settings.json"
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        print(f"生成開始: {case['name']} / {case['prompt']}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()

        def save_final_latents(pipeline, step, timestep, callback_kwargs):
            if step == args.steps - 1:
                torch.save(callback_kwargs["latents"].detach().cpu(), output_dir / "latents.pt")
            return callback_kwargs

        frames = pipe(
            prompt=case["prompt"],
            negative_prompt=args.negative_prompt,
            width=args.width,
            height=args.height,
            num_frames=args.frames,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            generator=torch.Generator(device="cuda").manual_seed(case.get("seed", args.seed)),
            callback_on_step_end=save_final_latents,
        ).frames[0]
        torch.cuda.synchronize()
        metadata["generation_seconds"] = perf_counter() - start
        metadata["peak_gpu_memory_gib"] = torch.cuda.max_memory_allocated() / 1024**3
        export_to_video(frames, str(output_dir / "video.mp4"), fps=args.fps)
        metadata["status"] = "complete"
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        print(f"生成動画: {output_dir / 'video.mp4'}", flush=True)
    print(f"全動画の保存先: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
