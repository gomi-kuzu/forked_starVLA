# EffVLA 実験記録（RTX 3060 での学習 〜 LIBERO 評価）

EFFVLA（CoRL 2026, "How to Build an Efficient VLA: A Design Space Study for
Modular Vision-Language-Action Models", arXiv:2609.13984）を starVLA 上で動かし、
VRAM 12GB の RTX 3060 で LIBERO-goal を学習し、シミュレーションで評価するまでの
作業記録・つまずき・ソースコード解析・分かったことのまとめ。

---

## 1. 環境

| 項目 | 内容 |
|---|---|
| CPU | Ryzen5 7500F|
| RAM | 32Gb |
| GPU | GPU0: RTX 4060Ti 8GB / GPU1: RTX 3060 12GB（学習・推論とも GPU1 のみ使用） |
| システム CUDA (nvcc) | 13.3（torch は CUDA 12.4 ビルド） |
| ディスク | チェックポイント 約8.2GB（final_model のみ）、残り約214GB |

### conda 環境（2つに分離）

| env | 用途 | 主なパッケージ |
|---|---|---|
| `starVLA` (py3.10) | 学習・ポリシーサーバー | torch (CUDA 12.4), transformers 5.3.0, flash-attn 2.7.4.post1, DeepSpeed 0.16.9 |
| `libero` (py3.10) | LIBERO シミュレータ（評価クライアント） | torch 2.4.1+cpu, robosuite 1.4.0, mujoco 3.2.3, numpy 1.24.4, bddl 1.0.1, gym 0.25.2, opencv-python 4.8.1.78, hydra-core 1.2.0, easydict, imageio[ffmpeg], tyro, matplotlib, mediapy, websockets, msgpack, termcolor, tqdm, LIBERO (`pip install -e`) |

新しいシェルは `(base)` で起動するので、毎回以下が必要：

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate starVLA   # or libero
```

### ディレクトリ構成

```
~/study/try_EFFVLA/
├── docs/                       ← 作業メモ（このドキュメントは starVLA/docs/effvla_report.md）
├── EFFVLA/                     ← EffVLA 公式リポジトリ（参照用、学習には未使用）
├── LIBERO/                     ← LIBERO 本体（シミュレータ, pip install -e 済み）
├── LIBERO-plus/                ← LIBERO-plus 本体（13章の頑健性評価用, pip install -e 済み）
└── starVLA/                    ← EffVLA を含む starVLA
    ├── examples/simBenchmarks/
    │   ├── LIBERO/
    │   │   ├── train_files/bar/   ← 自作の学習設定一式（ローカル・Colab 共通）
    │   │   │   └── colab/          ← Colab A100 用 notebook（12章）
    │   │   └── eval_files/         ← 評価スクリプト（サーバー/クライアント）
    │   └── LIBERO-plus/
    │       └── eval_files/         ← LIBERO-plus 用評価スクリプト（13章）
    └── playground/
        ├── Pretrained_models/  ← Qwen2.5-VL-3B-Instruct 等
        └── Checkpoints/
            ├── effvla_libero_8gb/          ← 7〜11章: 初回学習（勾配累積が無効だったもの）
            │   ├── checkpoints/             (空。中間チェックポイントは削除済み)
            │   ├── final_model/             (空。final_model も削除済み)
            │   └── results/smoke/           ← スモーク評価の動画
            ├── effvla_libero_8gb_gas16/     ← 11章: 勾配累積修正後の再学習（ローカル, VLM 凍結）
            │   ├── checkpoints/              steps_{15000,21000,30000}_pytorch_model.pt
            │   └── results/                  smoke_*/ hard_30000/ 等（評価動画・ログ）
            ├── effvla_colab_goal_last12/    ← 12章: Colab A100（VLM 上位12層を学習）
            │   ├── checkpoints/              steps_{15000,21000,30000}_pytorch_model.pt
            │   └── results/                  eval_15000/ video_{21000,30000}/ 等
            ├── effvla_untrained/
            └── test_resume/
```

### 関連ファイル

- 学習設定: [starvla_effvla_libero_8gb.yaml](../examples/simBenchmarks/LIBERO/train_files/bar/starvla_effvla_libero_8gb.yaml)
- 起動スクリプト: [run_effvla_libero_8gb.sh](../examples/simBenchmarks/LIBERO/train_files/bar/run_effvla_libero_8gb.sh)
- accelerate 設定: [accelerate_zero2_offload.yaml](../examples/simBenchmarks/LIBERO/train_files/bar/accelerate_zero2_offload.yaml)
- DeepSpeed 設定: [ds_config_zero2_offload.yaml](../examples/simBenchmarks/LIBERO/train_files/bar/ds_config_zero2_offload.yaml)
- [EffVLA.py](../starVLA/model/framework/EffVLA.py)
- [EffVLA_VLMInitHead.py](../starVLA/model/modules/action_model/EffVLA_VLMInitHead.py)
- [QWen2_5.py](../starVLA/model/modules/vlm/QWen2_5.py)
- [train_starvla.py](../starVLA/training/train_starvla.py)

---

## 2. 作業の流れ

```mermaid
flowchart LR
  A[transformers 5.x 対応<br/>EffVLA head 修正] --> B[AV1 動画対策<br/>video_backend: pyav]
  B --> C[OOM 対策<br/>ZeRO-2 + CPU offload]
  C --> D[CUDA 不一致回避<br/>DS_SKIP_CUDA_CHECK=1]
  D --> E[学習 30k steps<br/>約7時間]
  E --> F[libero env 構築<br/>LIBERO インストール]
  F --> G[ポリシーサーバー起動]
  G --> H[スモーク評価<br/>0/3]
  H --> I[原因調査<br/>勾配累積が無効と判明]
```

---

## 3. 学習

### 3.1 設定（最終）

| 項目 | 値 |
|---|---|
| フレームワーク | EffVLA |
| バックボーン | `Qwen/Qwen2.5-VL-3B-Instruct`（凍結, `flash_attention_2`: RTX 3060 = Ampere/SM8.6 で利用可） |
| action head | `llm_init`, `dit_num_layers: 4`, `action_dim: 7`, `future_action_window_size: 7`（チャンク長 8） |
| データ | `libero_goal`（`IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot`, LeRobot形式・AV1動画）, `video_backend: pyav`, `include_state: false` |
| バッチ | `per_device_batch_size: 1`, `gradient_accumulation_steps: 16`（※**実際には効いていなかった**。7章参照） |
| ステップ | `max_train_steps: 30000`, `save_interval: 5000` |
| DeepSpeed | ZeRO-2 + `offload_optimizer: {device: cpu, pin_memory: true}`（AdamW 状態を RAM へ退避） |
| W&B | 無効（`wandb_entity` がダミー値） |

起動スクリプトは `CUDA_VISIBLE_DEVICES=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
`DS_SKIP_CUDA_CHECK=1` を export して `accelerate launch` する。共有の
`starVLA/config/deepseeds/ds_config.yaml` は変更していない。

```bash
cd ~/study/try_EFFVLA/starVLA
bash examples/simBenchmarks/LIBERO/train_files/bar/run_effvla_libero_8gb.sh
```

### 3.2 学習結果

| 項目 | 値 |
|---|---|
| 所要時間 | 約 7時間02分（30,000 steps） |
| 速度 | 約 1.19 it/s |
| VRAM | 約 11.8GB / 12GB |
| loss | 2.22 → 1.37 → 0.86 → … → 0.05〜0.28 付近で推移 |
| 最終 | `action_dit_loss` 0.141, `mse_score` 0.0156 |

### 3.3 つまずきポイントと対処（時系列）

| # | 症状 | 原因 | 対処 |
|---|---|---|---|
| 1 | `Qwen3_5ForConditionalGeneration` が無い | `transformers==4.57.0` が古い | `pip install "transformers==5.3.0"` |
| 2 | Qwen3.5 の config に `num_attention_heads` が無い | Qwen3.5 はハイブリッド線形注意アーキテクチャで action head と非互換 | バックボーンを Qwen2.5-VL-3B-Instruct に変更 |
| 3 | Qwen2.5-VL の config でも同様に属性が無い | 複合(マルチモーダル)config で言語モデル用ハイパラは `config.text_config` 配下 | `_get_llm_attn_config()` に `text_config` フォールバック追加 |
| 4 | `rope_theta` が取得できない | 5.x 系では `rope_parameters` という辞書にネストされる | `rope_parameters.get("rope_theta", 10000.0)` で抽出 |
| 5 | decoder 層が見つからない | Qwen2.5-VL は `model.language_model.layers`（`model.layers` 直下ではない） | `_get_llm_decoder_layers()` に探索パス追加 |
| 6 | `TypeError: 'DynamicCache' object is not subscriptable` | transformers 5.x の `DynamicCache` は添字アクセス不可。`.layers` が `DynamicLayer` のリストになった | `_extract_kv()` の先頭で `.layers` をアンラップ |
| 7 | `decord.DECORDError` で動画が読めない | LIBERO の LeRobot 動画は AV1 で、`decord==0.6.0` は AV1 非対応 | YAML に `video_backend: pyav`（システム ffmpeg/libdav1d を使うため読める） |
| 8 | 学習ループ開始直後に `CUDA out of memory` | 3B の凍結バックボーン＋action head の AdamW 状態だけで VRAM がほぼ飽和（バッチを下げても変化なし＝静的メモリ問題） | ZeRO-2 の `offload_optimizer: cpu` を有効化。専用の `ds_config_zero2_offload.yaml` / `accelerate_zero2_offload.yaml` を新設 |
| 9 | `CUDAMismatchException: Installed CUDA version 13.3 does not match ... 12.4` | システム nvcc (13.3) と torch の CUDA (12.4) が不一致で、CPU Adam 拡張の JIT ビルドが拒否される | `DS_SKIP_CUDA_CHECK=1` を export（CPUAdam は GPU カーネルを使わないため安全） |

### 3.4 反省点: やらなくても良かったかもしれない変更

当初 `base_vlm` に Qwen3.5 系を使おうとして、

1. `transformers` を `4.57.0` → `5.3.0` にアップグレード
2. Qwen3.5 が linear-attention / full-attention 交互のハイブリッド構造で、EffVLA の
   「VLM の末尾デコーダ層をディープコピーする」設計と非互換だったため、Qwen2.5-VL-3B に変更

という遠回りをした。EffVLA の README には最初から「SigLIP2 + Qwen2.5」構成で検証済みと
書かれており、そこから始めていれば Qwen3.5 まわりの調査は不要だった。

ただし transformers 5.x の composite config 対応（4章）は Qwen2.5-VL でも必要だったので、
アップグレード自体は結果的に無駄ではなかった（`DynamicCache.layers` 化など 5.x 特有の問題もあった）。

---

## 4. ソースコード解析

### 4.1 `EffVLA.py`（フレームワーク本体）

- `config.framework.qwenvl.base_vlm` にバックボーンのパスを指定。
- `"Qwen" in vlm_name` の分岐で `num_vl_layers = 36` をハードコードしている。
  Qwen2.5-VL-3B は実際に 36 層なので今回は問題ないが、他の Qwen 系列では要注意
  （層数の自動検出にした方が将来の変更に強い）。
- `forward()` → `self.action_model(...)` → `LLMInitRegressionActionHead.forward()` →
  `KVSharedLLMTransformer.forward()` の流れで、VLM の KV キャッシュを action head 側のデコーダ層と共有する。

### 4.2 `EffVLA_VLMInitHead.py`（action head 本体）

EffVLA のコアアイデアは「VLM の末尾 `dit_num_layers` 層をディープコピーして action head の
デコーダとし、VLM の KV キャッシュを再利用する」こと（`action_head_type: llm_init`）。
以下の 3 関数はバックボーンの内部構造に強く依存しており、transformers やモデルファミリが
変わるたびに修正が必要になりやすい。

1. **`_get_llm_decoder_layers(llm_model)`**: デコーダ層のリストを取得。`llm_model.layers` が無ければ
   `llm_model.model.language_model.layers`（Qwen2.5-VL などの合成モデル）も見るよう修正。
2. **`_get_llm_attn_config(llm_model)`**: `hidden_size` / `num_attention_heads` / `num_key_value_heads` /
   `head_dim` / `rope_theta` を取得。トップレベルに無ければ `text_config` を見るヘルパー
   `_get(name, default)` を追加。`rope_theta` は `rope_parameters` 辞書内にあるケースも吸収。
3. **`KVSharedLLMTransformer._extract_kv(vlm_past_key_values)`**: VLM の KV キャッシュから各層の
   key/value を取り出す。transformers 5.x の `DynamicCache` は `cache[i]` が使えず、`.layers`
   （各要素が `.keys` / `.values` を持つ `DynamicLayer`）になったため、冒頭でアンラップ。

**学習の順番と初期化**:

- 学習は 1 段階で、LLM と action head を同時に学習する（E2E）。LLM を先に学習してから head を学習する、という 2 段階ではない。
- action head は、モデルを組み立てるときに、**学習開始前の事前学習済み LLM** の最後の 4 層（第 32〜35 層）を
  `copy.deepcopy` して初期化する。複製した時点で LLM 側の層とは別のパラメータになる。
- A100 の学習では、LLM の第 24〜35 層（学習率 1e-5）と head（1e-4）を 1 つの optimizer で同時に更新する。
  そのため、LLM の第 32〜35 層と head は、同じ重みから出発して別々の方向へ変わっていく。
- `reinit=True` にすると、層の構造はそのままで重みだけをランダムに初期化し直す（「重みを受け継ぐ効果」を切り分けるアブレーション用）。

**KV の共有**（学習時も推論時も同じ）:

1. VLM に画像と指示文を入れて forward を 1 回行い（`use_cache=True`）、全層の K/V を得る。
2. head の第 i 層は、VLM の第 32+i 層の K/V を、自分の action トークンの K/V の前に連結し、action トークンの Q で注意計算する。
3. head の入力は学習可能なクエリ（と状態）。1 回の forward で 8 ステップ分の行動を出力する（拡散モデルのような反復はない）。
   学習時は出力と正解 action の L1 誤差を取る。

- KV は推論のたびに、その時点の観測から作り直す。前の制御ステップの KV は持ち越さない。
- head の層は VLM の層の複製で、Q の射影も同じ重みから始まる。そのため学習開始時点で、head の Q は
  VLM の K と同じ表現空間にあり、そのまま意味のある注意計算ができる。
  これは、VLM の入力の末尾に action トークンを足して第 32〜35 層を通すのとほぼ同じ計算で、「KV キャッシュ」という名前もそこから来ている。

**skip connection との違い**:

| | U-Net などの skip connection | EffVLA の KV 共有 |
|---|---|---|
| 渡すもの | 特徴マップそのもの | VLM の層の K と V |
| 受け取り方 | 連結か加算をして、次の畳み込みに入力する | action トークンの Q との注意計算で、必要な分だけ重み付きで読み出す |
| 対応のつけ方 | 位置が固定の 1 対 1 | 内容に応じて選ぶ。系列の長さも違ってよい（VLM 数百トークン、action 約 9 トークン） |
| 層の組み方 | 鏡像（浅い層 ↔ 深い層） | 平行（VLM 第 32+i 層 ↔ head 第 i 層） |
| 目的 | 失った細かい情報を戻すこと、勾配を流れやすくすること | 画像と指示文の文脈を参照すること |

既存の手法で近いのは、encoder-decoder の cross-attention（ただし層ごとに対応する VLM 層を参照する）と、π0 の action expert。

### 4.3 `QWen2_5.py`（VLM ラッパー）

- `Qwen2_5_VLForConditionalGeneration.from_pretrained(..., attn_implementation=..., torch_dtype="auto")` でロード。
  `flash_attn` が無ければ `sdpa` にフォールバックする仕組みあり。
- `config.hidden_size = config.text_config.hidden_size` という部分パッチはあったが、
  `num_attention_heads` 等は未対応だったため、action head 側の修正が必要だった。

### 4.4 データローダ（`lerobot_datasets.py` / `gr00t_lerobot/video.py`）

- `video_backend` は `cfg.datasets.vla_data.video_backend` から読まれ、未指定時は `decord`
  （single dataset のデフォルトは `torchvision_av`）。`decord` / `torchcodec` / `opencv` / `pyav` / `torchvision` をサポート。
- `decord==0.6.0` は AV1 非対応で、LIBERO の LeRobot 版データでは `DECORDError: ... cannot find video stream`。
  `pyav` に切り替えると解決。

### 4.5 `train_starvla.py`（学習ループ）

- （修正前）`Accelerator` が**モジュール import 時に** `gradient_accumulation_steps` を渡さずに生成されていた
  （修正前の L50-L51）。そのため YAML の
  `trainer.gradient_accumulation_steps` は反映されていなかった（7.2 で修正済み）。
- 学習ステップは `with self.accelerator.accumulate(self.model):` 内で行い、LR スケジューラは
  `sync_gradients` のときだけ進める実装。DeepSpeed 使用時はエンジンの `backward()` / `step()` で
  累積する分岐を追加した。

---

## 5. VRAM 不足 (OOM) の切り分け手順（再利用可能な考え方）

1. DeepSpeed のメモリログ（`Before/After initializing optimizer states` 等）で、**バッチ処理前に
   どれだけ VRAM を消費しているか**を見る。総容量に近ければ、バッチサイズでは解決しない
   「静的メモリ問題」（重み＋オプティマイザ状態）の可能性が高い。
2. `per_device_batch_size` を下げて再実行し、OOM 時のメモリプロファイルがほぼ変わらないことを確認。
3. 静的メモリ問題なら ZeRO-2/3 の `offload_optimizer` / `offload_param` で CPU RAM に逃がす。
4. CPU Adam の JIT ビルドで CUDA 不一致エラーが出たら `DS_SKIP_CUDA_CHECK=1` を検討
   （CPU 上の Adam には GPU カーネルのビルドは不要なので結果に影響しない）。

---

## 6. 評価環境（LIBERO シミュレーション）

### 6.1 構成

```mermaid
flowchart LR
  subgraph starVLA env / GPU1
    S[server_policy.py<br/>websocket :6694<br/>モデル推論 + 逆正規化]
  end
  subgraph libero env / CPU + EGL
    C[eval_libero.py + ModelClient<br/>画像履歴・アクションアンサンブル・グリッパ処理]
    L[LIBERO / robosuite / MuJoCo]
  end
  C <-- websocket (msgpack) --> S
  C <--> L
```

- サーバーのメタデータ: `action_chunk_size=8`, `unnorm_key=franka`, `robot_type=libero_franka`
- state キー: x, y, z, roll, pitch, yaw, pad, gripper（ただし学習は `include_state: false`）

### 6.2 構築手順

```bash
# 1) libero 環境
conda create -n libero python=3.10 -y
conda activate libero
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
pip install robosuite==1.4.0 mujoco==3.2.3 numpy==1.24.4 bddl==1.0.1 gym==0.25.2 \
    opencv-python==4.8.1.78 hydra-core==1.2.0 easydict "imageio[ffmpeg]" tyro \
    matplotlib mediapy websockets msgpack typing_extensions termcolor tqdm

# 2) LIBERO（starVLA の外に置く）
cd ~/study/try_EFFVLA
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO && pip install -e .

# 3) LIBERO の config.yaml を対話なしで作成
#    （初回 import 時の対話プロンプトは `echo n |` でスキップできる）
#    LIBERO_CONFIG_PATH=$LIBERO_HOME/libero に config.yaml を置き、
#    assets / bddl_files / init_files を LIBERO/libero/libero/ 以下に向ける
```

### 6.3 評価用の環境変数

```bash
export LIBERO_HOME=~/study/try_EFFVLA/LIBERO
export LIBERO_CONFIG_PATH=$LIBERO_HOME/libero
export PYTHONPATH=$LIBERO_HOME:~/study/try_EFFVLA/starVLA
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

### 6.4 実行コマンド

**サーバー**（starVLA env, `starVLA/` 直下, VRAM 約 8.2GB）:

```bash
conda activate starVLA
cd ~/study/try_EFFVLA/starVLA
STARVLA_DIR=$PWD \
CKPT=$PWD/playground/Checkpoints/effvla_libero_8gb/final_model/pytorch_model.pt \
GPU_ID=1 PORT=6694 \
bash examples/simBenchmarks/LIBERO/eval_files/run_policy_server.sh 2>&1 | tee /tmp/effvla_server.log
```

**クライアント**（libero env, `starVLA/` 直下, 6.3 の環境変数を設定済み）:

```bash
conda activate libero
cd ~/study/try_EFFVLA/starVLA
python examples/simBenchmarks/LIBERO/eval_files/eval_libero.py \
  --args.host 127.0.0.1 --args.port 6694 \
  --args.task-suite-name libero_goal \
  --args.num-trials-per-task 3 --args.max-tasks 1 \
  --args.pretrained-path $PWD/playground/Checkpoints/effvla_libero_8gb/final_model/pytorch_model.pt \
  --args.video-out-path $PWD/playground/Checkpoints/effvla_libero_8gb/results/smoke
```

本評価（10タスク×50回）は `--args.max-tasks` を外し `--args.num-trials-per-task 50` にする。
1 エピソード約 10 秒なので全体で 1.5 時間前後の見込み。

### 6.5 評価環境構築でのつまずき

| # | 症状 | 原因 | 対処 |
|---|---|---|---|
| 1 | 初回 import で対話プロンプトが出て止まる | LIBERO が config.yaml を対話で作ろうとする | `echo n \|` で回避し、config.yaml を手動作成 |
| 2 | `python: can't open file '.../starVLA/examples/deployment/model_server/server_policy.py'` | `run_policy_server.sh` / `eval_libero.sh` の `STARVLA_DIR` のデフォルト `$(dirname $0)/../../..` が1階層足りず `starVLA/examples` を指す | `STARVLA_DIR=$PWD` を明示（またはクライアントは `eval_libero.py` を直接実行） |
| 3 | 終了時に `EGL_NOT_INITIALIZED` 等のエラー | robosuite の描画コンテキストの `__del__` がプロセス終了時に走る | 無害（exit code 0） |
| 4 | `datasets path does not exist` 警告 | LIBERO のデモデータを置いていない | 評価には不要なので無害 |

---

## 7. 評価結果と分かったこと

### 7.1 スモーク評価

| チェックポイント | タスク | 試行 | 成功 |
|---|---|---|---|
| steps_30000（削除済み。final_model と同等） | libero_goal task 0「open the middle drawer of the cabinet」 | 3 | **0 / 3 (0%)** |

- サーバー・シミュレータ・動画保存まで **パイプラインは端から端まで動作** した。
- 動画（`results/smoke/*.mp4`, 300 フレーム）では、アームは**でたらめではなく意図のある動き**をするが、
  引き出しではなくテーブル中央のボウル/皿の方へ向かっていた。
  → 「言語指示の区別がついていない」学習不足の典型的な挙動。

### 7.2 重要な発見: `gradient_accumulation_steps` が効いていない

修正前の `train_starvla.py`（L50-L51）:

```python
deepspeed_plugin = None if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1" else DeepSpeedPlugin()
accelerator = Accelerator(deepspeed_plugin=deepspeed_plugin)
```

- `Accelerator` に `gradient_accumulation_steps` を渡していない
- `accelerate_zero2_offload.yaml` にも指定がない
- `ds_config_zero2_offload.yaml` は `"gradient_accumulation_steps": "auto"`（= accelerate の値 = 1）

ため、YAML の `trainer.gradient_accumulation_steps: 16` は**どこにも反映されず、実効バッチサイズは 1** だった。
（1.19 it/s × 30,000 step ≈ 7 時間という所要時間も、1 step = 1 サンプルと整合する）

#### 修正内容（[train_starvla.py](../starVLA/training/train_starvla.py)）

1. `Accelerator` の生成を import 時から `__main__`（config 読み込み後）に移し、`build_accelerator(cfg)` で
   `Accelerator(gradient_accumulation_steps=N, deepspeed_plugin=DeepSpeedPlugin(gradient_accumulation_steps=N))` を作る。
   DeepSpeed の `"auto"` もこの値で埋まる。
2. `_train_step` に DeepSpeed エンジン用の分岐を追加（`train_starvla_cotrain.py` と同じ方式）。
   `engine.backward()` / `engine.step()` で蓄積し、`is_gradient_accumulation_boundary()` のときだけ LR スケジューラを進める。
3. `train()` で、オプティマイザが更新されたマイクロステップだけ `completed_steps` を進め、
   eval / ログ / チェックポイント保存を行う（途中のマイクロステップで同じ step 番号の処理が 16 回走るのを防ぐ）。
4. ログの `epoch` を `completed_steps × N / len(dataloader)` に修正。

#### 検証（3 optimizer step のテスト実行）

- ログ: `Total batch size = 16`、DeepSpeed 側 `gradient_accumulation_steps .. 16`
- Loss ログは 3 回（= optimizer step 数）だけ出力
- 速度: 約 5〜8 秒 / optimizer step（16 サンプル）≒ **約 2〜3 サンプル/秒**。
  CPU Adam の更新が 16 サンプルに 1 回になったため、修正前（1.19 サンプル/秒）より速い。

#### 注意: 既存 YAML の意味が変わる

`max_train_steps` / `num_warmup_steps` / `save_interval` / `eval_interval` はすべて **optimizer step 単位**になる。
`max_train_steps: 30000` のままだと 48 万サンプル（約 9.2 エポック）になる。

### 7.3 学習量の見積もり

| | 学習で見たサンプル数 | libero_goal のエポック数 |
|---|---|---|
| 今回 | 30,000 × 1 = 約 3万 | **約 0.58 エポック** |
| 公式レシピ（参考） | — | 約 9.5 エポック（4スイート混合） |

→ 公式の**十数分の一**しか学習していない。0% の主因はこれと考えている。
推論側の不整合（224×224 へのリサイズ、画像枚数、state 未使用など）の可能性は完全には潰していないが、
サーバーのメタデータ上 `training_obs_image_size: None` で、明確な矛盾は見つかっていない。

### 7.4 再学習（勾配累積 16）を夜間に分割実行

9 時間弱 × 数晩に分けて回すため、`train_starvla.py` に **`trainer.stop_at_step`** を追加した。
指定した optimizer step に達するとチェックポイントを保存し、`final_model` を作らずに終了する。

| 設定 | 値 | 意図 |
|---|---|---|
| `run_id` | `effvla_libero_8gb_gas16` | 旧 run と出力先を分ける |
| `max_train_steps` | 15000 | 24 万サンプル ≈ 4.6 エポック（推奨の約 50%）。cosine LR は全晩を通して 1 本 |
| `stop_at_step` | 6200（1 晩目） | 実測 約 5.0 s/step → 約 8.6 時間 |
| `save_interval` | 1000 | 1 個 約 8.8GB。1 晩で約 7 個（約 60GB） |
| `wandb_entity` | `null` | ログイン中ユーザーのデフォルト entity（`gomi-kuzu-ai`）を使う |

起動（VS Code が切れても止まらないよう `setsid nohup`）:

```bash
cd starVLA
setsid nohup bash examples/simBenchmarks/LIBERO/train_files/bar/run_effvla_libero_8gb.sh \
  > /tmp/effvla_gas16_night1.log 2>&1 < /dev/null &
```

2 晩目以降の再開（スクリプトは追加引数を設定の上書きとして渡す）:

```bash
setsid nohup bash examples/simBenchmarks/LIBERO/train_files/bar/run_effvla_libero_8gb.sh \
  --trainer.is_resume true --trainer.stop_at_step 12400 --seed 43 \
  > /tmp/effvla_gas16_night2.log 2>&1 < /dev/null &
```

再開の仕組みと注意点（中断→再開は 2 step → 3 step のテストで動作確認済み）:

- `checkpoints/steps_N_pytorch_model.pt` の最新を読み込み、`completed_steps=N` と LR スケジューラを N step 進める。
- **オプティマイザ（AdamW のモーメント）は復元されない。** 再開直後に少し loss が揺れる可能性がある。
- データローダは先頭からやり直しになる。同じ順序を繰り返さないよう `--seed` を晩ごとに変える。
- W&B は晩ごとに別 run になる（同じ project `effvla_libero` 内で横軸 step で比較できる）。
- 中断を早めたいときは、プロセスグループごと止める:
  `kill -INT -- -$(ps -o pgid= -p $(pgrep -f run_effvla_libero_8gb.sh | head -1) | tr -d ' ')`
  （最後に保存されたチェックポイントから再開できる）

---

## 8. Tips まとめ

- **動作確認済みの構成から始める。** 新しいモデルファミリを試す前に、論文/README に明記された構成を確認する。
- **内部構造に依存するコードはフォールバックで吸収する。** `hasattr`/属性チェーンでモデル内部にアクセスするコードは
  ライブラリのメジャー更新で壊れやすい。「トップレベルがダメなら `text_config`」のようなヘルパーに修正箇所を閉じ込める。
- **OOM はまず静的メモリか動的メモリかを切り分ける**（5章）。
- **設定ファイルに値を書いても、コードがそれを読んでいるとは限らない。**
  学習開始時のログ（`Gradient accumulation steps = ...`, `Total batch size = ...`）を必ず確認する。
- **所要時間からも検算できる。** it/s × steps と「1 step で何サンプル処理するか」を照合すると設定ミスに気づける。
- **評価はまず 1 タスク × 数回のスモークで回す。** パイプラインの疎通確認と動画での挙動確認が先。
- **動画を見るのが一番早い。** 成功率 0% でも「動かない」「でたらめ」「意図はあるが別の物体へ行く」で原因の当たりが変わる。
- **学習（GPU）とシミュレータ（CPU, EGL）は conda env を分ける。** robosuite 1.4 は numpy 1.x 系を要求するなど依存が衝突しやすい。

---

## 9. 次のステップ（候補）

1. 30000 step モデルを基準に、設定差（state 有無、head 層数、学習率、バッチ）を 1 つずつ比較する。
2. 20000/21000/30000 の各モデルで 10×50 評価を複数 seed で再計測し、誤差幅を確認する。
3. 論文値（LIBERO Goal 99.0%）との差分を、実験条件差（データ混合、モデル規模、学習設計）ごとに切り分ける。

---

## 10. ログ・成果物の場所

| 種類 | パス |
|---|---|
| 学習出力 | `starVLA/playground/Checkpoints/effvla_libero_8gb/`（`config.full.yaml`, `dataset_statistics.json`, `summary.jsonl`） |
| チェックポイント | `.../final_model/pytorch_model.pt`（steps_* はすべて削除済み） |
| スモーク評価動画 | `.../results/smoke/rollout_open_the_middle_drawer_of_the_cabinet_episode{0,1,2}_failure.mp4` |
| サーバーログ | `/tmp/effvla_server.log` |
| 評価ログ | `/tmp/effvla_eval_smoke.log` |
| 再学習の出力 | `starVLA/playground/Checkpoints/effvla_libero_8gb_gas16/` |
| 再学習ログ | `starVLA/playground/Checkpoints/effvla_libero_8gb_gas16/train_night{1,2,3,4}.log` |
| W&B | project `gomi-kuzu-ai/effvla_libero`（run 名 `effvla_libero_8gb_gas16`） |

※ `/tmp` 以下は再起動で消える。

---

## 11. 追記（2026-12-10 朝）: 30000 step 完走と簡易評価

### 11.1 夜間学習（4晩目）

- 21000 から再開し、30000 step まで完走（07:49 JST）。
- 学習速度は約 4.97 s / step（optimizer step）。
- 30000 到達時点で `checkpoints/steps_30000_pytorch_model.pt` と `final_model/pytorch_model.pt` が生成。

### 11.2 ストレージ整理

学習過程の比較用として `steps_15000` と `steps_21000` を保持し、それ以外を削除した。
その後、30000 評価実施後に `steps_22000`〜`steps_29000` と `final_model` も削除し、
最終的な保持は以下の 3 つのみ。

- `steps_15000_pytorch_model.pt`
- `steps_21000_pytorch_model.pt`
- `steps_30000_pytorch_model.pt`

### 11.3 LIBERO-goal 簡易評価（10タスク × 5試行 = 50）

| チェックポイント | 成功数 | 成功率 |
|---|---:|---:|
| steps_20000 | 25 / 50 | 50% |
| steps_21000 | 23 / 50 | 46% |
| steps_30000 | 24 / 50 | 48% |

30000 まで伸ばしても、20000〜21000 と同等レンジに留まった。少試行（50）では分散が大きく、
この差は統計的には同等とみなせる。

### 11.4 論文値との比較

- 論文中の LIBERO Goal: 99.0%
- 本実験の最高（簡易評価）: 50%

差分は学習 step 数より、実験条件差（データ混合、バックボーン/ヘッド設定、state 入力、
有効バッチ、学習レシピ差）の寄与が大きいと考える。

---

## 12. 追記（2026-12-13）: Colab A100 で VLM を部分的に学習した比較実験

### 12.1 目的

ローカルで成功率が 48% 前後に留まった原因が、VRAM 制約で VLM を凍結したことにあるのかを確かめる。
Colab Pro の A100 40GB で LLM の一部を学習させ、それ以外の条件はできるだけローカルに揃えて比較する。

- notebook: [effvla_colab_a100.ipynb](../examples/simBenchmarks/LIBERO/train_files/colab/effvla_colab_a100.ipynb)(環境構築から学習、Drive への ckpt 同期、再開までを含む)
- リポジトリ: fork `gomi-kuzu/forked_starVLA`、ブランチ `effvla-rtx3060` を clone して使う

### 12.2 設定

| 項目 | ローカル（3060） | Colab（A100 40GB） |
|---|---|---|
| VLM | 全凍結 | ViT・embedding・LLM 下位 24 層を凍結し、**LLM 上位 12 層を学習** |
| 学習パラメータ | 約0.33B（action head のみ） | 約1.25B |
| データ | libero_goal | libero_goal |
| 実効バッチ | 1×16（勾配累積） | 8×2=16 |
| step | 30000（再開時に LR が跳ねた） | 15000（1 セッションで通しの cosine） |
| LR | base 2.5e-5 / VLM 1e-5 / action 1e-4 | 同じ |
| optimizer | — | GPU 上（offload なし） |
| 速度 | 約4.97 s/step | **約0.77 s/step**（15000 step を約3.2h） |
| RAM peak | — | 約15〜16GB（ハイメモリ不要） |

### 12.3 試行錯誤

- `FREEZE='none'`（4.1B を学習）と `'vision'`（3.4B）は、optimizer の CPU offload が必要になる。
  RAM 83GB のハイメモリ環境でも足りず、プロセスが SIGKILL された（offload 時の RAM は学習パラメータ × 約16 byte）。
- LLM 上位 18 層（約1.7B）は offload すれば動いたが、RAM peak が約55GB、速度が約6.3 s/step で、offload が律速になった。
- 学習層を 12 層（約1.25B）に減らすと optimizer が GPU に収まり、速度は約8倍の 0.77 s/step になった。
- パラメータを変えても設定ファイルが古いまま使われる事故があった。そのため notebook では、
  学習を起動するたびに設定を生成し直すようにした（`write_configs()`）。

### 12.4 LIBERO-goal 評価（10タスク × 5試行 = 50）

| モデル | VLM | step | 成功率 |
|---|---|---:|---:|
| ローカル | 凍結 | 20000 | 50% |
| ローカル | 凍結 | 21000 | 46% |
| ローカル | 凍結 | 30000 | 48% |
| **Colab** | **上位12層を学習** | **15000** | **90%（45/50）** |
| Colab | 上位12層を学習 | 21000 | 90%（45/50） |
| Colab | 上位12層を学習 | 30000 | 86%（43/50） |
| 論文（Stage A+B） | 全学習 | 100k | 99.0% |

Colab のタスク別成功数（各 5 試行）:

| タスク | 15k | 21k | 30k |
|---|---:|---:|---:|
| open the middle drawer of the cabinet | 5 | 4 | 5 |
| put the bowl on the stove | 5 | 5 | 5 |
| put the wine bottle on top of the cabinet | 4 | 4 | 5 |
| open the top drawer and put the bowl inside | 4 | 5 | 2 |
| put the bowl on top of the cabinet | 5 | 5 | 5 |
| push the plate to the front of the stove | 5 | 5 | 5 |
| put the cream cheese in the bowl | 3 | 3 | 3 |
| turn on the stove | 5 | 5 | 5 |
| put the bowl on the plate | 4 | 5 | 4 |
| put the wine bottle on the rack | 5 | 4 | 4 |

15000 step 以降は伸びていない（90 → 90 → 86%、50 試行なので差は誤差の範囲）。
`put the cream cheese in the bowl` はどの step でも 3/5 で、苦手タスクとして残る。

### 12.5 分かったこと

- **ローカルの頭打ちの主因は VLM の凍結（＝VRAM 制約）だった。** 同じデータ・同じ実効バッチで、
  step 数が半分でも成功率は 48% から 90% へ +42pt 上がった。
- 11.4 では差の原因を条件差全般と推測していたが、そのうち VLM を学習するかどうかが支配的だった。
- 論文値との残りの差（約9pt）は、VLM の一部しか学習していないこと、step 数（15k 対 100k）、
  Stage A（DROID 事前学習。論文 Appendix E では約2pt）の差で説明できる範囲。
- 50 試行の評価なので、±数pt の誤差はある。

### 12.6 成果物

| 種類 | パス |
|---|---|
| ckpt（ローカル） | `starVLA/playground/Checkpoints/effvla_colab_goal_last12/checkpoints/steps_{15000,21000,30000}_pytorch_model.pt` |
| ckpt（Drive） | `MyDrive/effvla_colab/effvla_colab_goal_last12/checkpoints/`（steps_5000 / 10000 / 15000） |
| 評価ログ | `starVLA/playground/Checkpoints/effvla_colab_goal_last12/eval_15000.log`、`results/video_{21000,30000}/eval.log` |
| 評価動画 | `starVLA/playground/Checkpoints/effvla_colab_goal_last12/results/{eval_15000,video_21000,video_30000}/` |
| 比較動画・グラフ | `starVLA/playground/videos/`（`make_videos.py all` で生成） |

### 12.7 次のステップ（候補）

1. ~~30000 step まで延長して伸びしろを確認する~~ → 実施済み（21k 90%、30k 86%。15k 以降は頭打ち）。
2. steps_5000 / 10000 を評価して学習曲線を得る。
3. LLM を学習する層数（例: 6 / 12 / 18）を振って、成功率への寄与を測る。

## 13. 追記（2026-12-13）: LIBERO-plus でのゼロショット頑健性評価

### 13.1 概要

[LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) は、LIBERO のタスクに 7 種類の摂動を加えたベンチマーク。
摂動の種類は、カメラ視点、ロボット初期姿勢、言語指示の言い換え、照明、背景テクスチャ、センサーノイズ、物体配置。
libero_goal には 2,591 タスクあり、各タスクを 1 試行する。
ここでは、通常の libero_goal で学習したモデルを、追加学習なしでそのまま評価する（ゼロショット）。

全 2,591 エピソードは約 11〜12 時間かかるため、**10 タスクおきに 1 つ（260 エピソード、約 70 分）** に間引いて評価した。

### 13.2 環境構築

- conda 環境 `liberoplus`: `libero` を clone し、conda-forge の `imagemagick`、`wand`、`scikit-image` を追加。
  センサーノイズの摂動で Wand を使うため、`MAGICK_HOME=$CONDA_PREFIX` が必要。既存の `libero` 環境には手を入れていない。
- LIBERO-plus 本体は `try_EFFVLA/LIBERO-plus/`（shallow clone）。
- アセット（9.5GB）は HF `Sylvest/LIBERO-plus` の `assets.zip` から取得し、`libero/libero/assets` に置く。
  zip の中のパスが深い（`inspire/...`）ので移動が必要。
- 設定ファイル: `LIBERO_CONFIG_PATH=$LIBERO_HOME/libero`（`LIBERO-plus/libero/config.yaml`）。
- 実行: [run_local_eval.sh](../examples/simBenchmarks/LIBERO-plus/eval_files/run_local_eval.sh)
  `CKPT OUT_DIR [STRIDE] [SUITE]`。サーバーとクライアントを一度に起動し、最後に種類別の集計を表示する。
  環境変数 `SAVE_VIDEO=true` で動画を保存し、`CLEAN_INSTRUCTION=true` で指示文から摂動 ID を除く（13.4）。

[eval_libero.py](../examples/simBenchmarks/LIBERO-plus/eval_files/eval_libero.py) の修正:

- `ModelClient` の引数がサーバー側と食い違っていて起動時に落ちたので、`unnorm_key` を渡す形に修正。
- `task_stride` / `task_offset` で間引き評価ができるようにし、種類別の分母を評価したタスクだけで数えるよう修正。
- エピソードごとの結果を `{suite}_episodes.jsonl` に追記する（task_id、name、category、difficulty_level、instruction、success、steps）。
- タスクごとに `env.close()` を呼ぶ（呼ばないと描画環境が溜まっていく）。

### 13.3 結果（10 タスクおき、260 エピソード）

| 摂動の種類 | 件数 | A100 15k | A100 30k | 論文 EffVLA（goal） |
|---|---:|---:|---:|---:|
| 背景テクスチャ | 29 | 44.8 | 48.3 | 96.7 |
| カメラ視点 | 41 | 29.3 | 29.3 | 68.3 |
| 言語指示 | 41 | 53.7 | 48.8 | 87.5 |
| 照明 | 28 | 64.3 | 82.1 | 97.4 |
| 物体配置 | 43 | 51.2 | 51.2 | 84.8 |
| ロボット初期姿勢 | 40 | 45.0 | 50.0 | 69.8 |
| センサーノイズ | 38 | 21.1 | 23.7 | 66.1 |
| **全体** | 260 | **43.5** | **46.2** | **75.5** |

通常の LIBERO-goal との比較: 15k は 90% → 43.5%、30k は 86% → 46.2%。

### 13.4 分かったこと

- **通常の LIBERO で 90% でも、摂動を加えると半分以下に落ちる。** 論文（75.5%）との差は約 30pt で、
  通常の LIBERO での差（約 9pt）よりずっと大きい。少ないデータ・少ない step で、学習時の見た目に過適合していると考えられる。
- 落ち方が大きいのは、センサーノイズ（約 22%）とカメラ視点（約 29%）。これは論文でも低い種類。
  論文ではほぼ影響のない背景（96.7%）と照明（97.4%）でも、こちらは大きく落ちている。
- 30k は 15k より、通常の LIBERO では 4pt 低く、LIBERO-plus では 2.7pt 高い。照明は +18pt。
  ただし種類ごとの件数は 28〜43 件なので、数 pt の差は誤差の範囲。照明の差も 28 件中 5 件分。
- **LIBERO-plus の指示文の不具合**: 言語以外の摂動タスクでは、`task.language` がファイル名から作られるため、
  摂動の ID がプロンプトの末尾に混ざる（例: `open the middle drawer of the cabinet table 1`、
  `... view 0 0 100 0 0 initstate 261`）。上流の issue #48 / #64 / #65 で報告されており、
  修正 PR #71 は未マージ（2026-12 時点）。他の手法の公表値との比較のため、上の結果はこの不具合を残したまま評価している。
  - BDDL ファイルの `:language` には摂動 ID は入っていないが、背景などの摂動でも
    `Open the middle layer of the drawer` のように言い換えられていることがあり、言語の摂動が混ざるので使わない。
  - `CLEAN_INSTRUCTION=true` では、言語以外の摂動タスクに、元の LIBERO タスク名から作った指示文を渡す（ID 混入の影響を測る比較用）。
    言語以外の全 2,181 タスクが、元の 10 タスクのどれかに対応づくことを確認済み。比較評価はまだ。

### 13.5 評価シミュレーション動画生成

<!-- | 種類 | パス |
|---|---|
| 結果（15k） | `effvla_colab_goal_last12/results/liberoplus_s10/`（`libero_goal_episodes.jsonl`、`libero_goal.json`、動画なし） |
| 結果（30k） | `effvla_colab_goal_last12/results/liberoplus_s10_30000/`（動画付き） |
| スモーク評価（15k、100 タスクおき、26 件、46.2%） | `effvla_colab_goal_last12/results/liberoplus_smoke/`（動画付き） |
| グラフ・動画 | `starVLA/playground/videos/liberoplus/`（[make_plus_videos.py](../examples/simBenchmarks/LIBERO/train_files/bar/video/make_plus_videos.py) で生成） | -->

`make_plus_videos.py` のコマンド:

- `chart`: 摂動の種類別の成功率を、モデルごとに論文値と並べた棒グラフ。
- `overview`: 1 つのモデルについて、種類ごとの列にタスクを並べた動画。
- `compare`: 同じ摂動タスクを複数のモデルで横に並べた動画。

### 13.6 次のステップ（候補）

1. `CLEAN_INSTRUCTION=true` で同じ 260 件を評価し、摂動 ID の混入の影響を測る。
2. 全 2,591 件の評価（約 11〜12h、夜間）で、種類別の誤差を小さくする。
3. ローカル 30k（VLM 凍結）でも評価し、VLM の学習が頑健性にも効くかを確かめる。
