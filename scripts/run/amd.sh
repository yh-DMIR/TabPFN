#!/usr/bin/env bash
set -e

# =========================
# 基本配置
# =========================
PYTHON=python
SCRIPT=benchmark_tabpfn_dynamic.py

DATA_ROOT=limix
OUT_ROOT=results/tabpfn_v2_5_dynamic
mkdir -p "${OUT_ROOT}"

# =========================
# 多进程时建议限制 CPU 线程争用
# =========================
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# =========================
# GPU/worker 设置（8 卡 AMD）
# 如果你想指定具体用哪些卡，比如 0-7：
#   GPUS="0,1,2,3,4,5,6,7"
# =========================
WORKERS=8
GPUS="0,1,2,3,4,5,6,7"

# =========================
# TabPFN 通用运行参数
# device 建议用 cuda:0（在每个 worker 里，它指的是该 worker 可见的那一张卡）
# checkpoint-version 可选：
#   v2.5_default / v2.5_default-2 / v2.5_large-samples / v2.5_large-features-L / v2.5_large-features-XL
# =========================
COMMON_ARGS="
  --workers ${WORKERS}
  --gpus ${GPUS}
  --device cuda:0
  --checkpoint-version v2.5_default
  --n-estimators 8
  --softmax-temp 0.9
  --fit-mode fit_preprocessors
  --inference-precision auto
  --n-preprocessing-jobs 1
  --random-state 42
  --ignore-pretraining-limits
  --verbose
"

# =========================
# 1️⃣ TALENT
# =========================
echo "===== Running TALENT (TabPFN dynamic ${WORKERS} workers) ====="
${PYTHON} ${SCRIPT} \
  --root "${DATA_ROOT}/talent_csv" \
  --out-dir "${OUT_ROOT}/talent" \
  --all-out "${OUT_ROOT}/tabpfn_talent.ALL.csv" \
  --summary-txt "${OUT_ROOT}/tabpfn_talent.summary.txt" \
  ${COMMON_ARGS}

# =========================
# 2️⃣ OpenML-CC18
# =========================
echo "===== Running OpenML-CC18 (TabPFN dynamic ${WORKERS} workers) ====="
${PYTHON} ${SCRIPT} \
  --root "${DATA_ROOT}/openml_cc18_csv" \
  --out-dir "${OUT_ROOT}/openml_cc18" \
  --all-out "${OUT_ROOT}/tabpfn_openml_cc18.ALL.csv" \
  --summary-txt "${OUT_ROOT}/tabpfn_openml_cc18.summary.txt" \
  ${COMMON_ARGS}

# =========================
# 3️⃣ TabZilla
# =========================
echo "===== Running TabZilla (TabPFN dynamic ${WORKERS} workers) ====="
${PYTHON} ${SCRIPT} \
  --root "${DATA_ROOT}/tabzilla_csv" \
  --out-dir "${OUT_ROOT}/tabzilla" \
  --all-out "${OUT_ROOT}/tabpfn_tabzilla.ALL.csv" \
  --summary-txt "${OUT_ROOT}/tabpfn_tabzilla.summary.txt" \
  ${COMMON_ARGS}

echo "✅ All datasets finished."
echo "Results saved in: ${OUT_ROOT}"

