# mov-gen

動画生成モデルで遊ぶためのリポジトリ。

## Wan2.2 TI2V-5B

pixi で依存関係を導入し、GPU のある環境で実行する。

```bash
pixi run generate --prompt "2D Japanese anime. A cat jumps onto a chair."
```

実写調とアニメ調の比較用プロンプト6件をまとめて生成する場合：

```bash
pixi run generate --batch scripts/first_comparison.json
```

既定値は1280×704、121フレーム、24fps、50ステップ。
結果は `outputs/<実行日時>/<題材>/` に MP4・設定 JSON・復元前の潜在表現として保存する。
モデルキャッシュと生成結果は Git の追跡対象外。
