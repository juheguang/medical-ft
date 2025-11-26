# 数据预处理

```bash
python src/data_process.py \
  --train_path data/medical.train \
  --dev_path data/medical.dev \
  --test_path data/medical.test \
  --out_dir data/sft
```

# 模型下载

```bash
python src/download_model.py
```

# LoRA/QLoRA 微调

```bash
python src/train_lora.py \
  --sft_dir data/sft \
  --output_dir outputs/qwen2_5_7b_ner_lora \
  --use_qlora
```

# 推理 + 词级 F1 评测（含按类 F1）

```bash
python src/predict_eval.py \
  --base_model Qwen/Qwen2.5-7B-Instruct \
  --adapter_path outputs/qwen2_5_7b_ner_lora \
  --test_bio_path data/medical.test \
```

输出：

========== Overall word-level F1 ==========

Precision: 0.7444

Recall   : 0.5929

F1       : 0.6600

========== F1 by entity type ==========

[中医治则] P=0.6957  R=0.5714  F1=0.6275  (TP=16, FP=7, FN=12)

[中医治疗] P=0.7069  R=0.6406  F1=0.6721  (TP=41, FP=17, FN=23)

[中医证候] P=0.7111  R=0.6400  F1=0.6737  (TP=32, FP=13, FN=18)

[中医诊断] P=0.7826  R=0.6429  F1=0.7059  (TP=18, FP=5, FN=10)

[中药] P=0.8367  R=0.4767  F1=0.6074  (TP=41, FP=8, FN=45)

[临床表现] P=0.8421  R=0.6250  F1=0.7175  (TP=80, FP=15, FN=48)

[其他治疗] P=0.8333  R=0.6250  F1=0.7143  (TP=5, FP=1, FN=3)

[方剂] P=0.6042  R=0.4915  F1=0.5421  (TP=29, FP=19, FN=30)

[西医治疗] P=0.5455  R=0.4865  F1=0.5143  (TP=18, FP=15, FN=19)

[西医诊断] P=0.7879  R=0.7222  F1=0.7536  (TP=52, FP=14, FN=20)

Macro-F1 (avg over types): 0.6528