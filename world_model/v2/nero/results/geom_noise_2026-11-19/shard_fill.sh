#!/bin/bash
# shard_fill.sh <procs> <worlds A:B> <out> [extra study_fill args, e.g. --seeds 0,1,2,3 --noise clean,zed2i_lab]    (11-20; CPU only, osmesa, no GPU)
# Worlds are split round-robin over <procs> processes.  CODE (env) = the code root (default: the m7-probe worktree).
NP=$1; WR=$2; OUT=$3; shift 3
CODE=${CODE:-/common/users/ss5772/bimanual/.claude/worktrees/m7-probe}
PY=${PY:-/common/users/ss5772/miniforge3/envs/mujoco_ur5e/bin/python}
A=${WR%%:*}; B=${WR##*:}
mkdir -p "$OUT/logs"
pids=(); k=0
for ((p=0; p<NP; p++)); do
  ws=(); for ((w=A+p; w<B; w+=NP)); do ws+=($w); done
  [ ${#ws[@]} -eq 0 ] && continue
  (cd "$CODE" && for w in "${ws[@]}"; do
     BIMANUAL_NO_NETWORK=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MUJOCO_GL=osmesa PYTHONPATH="$CODE" \
       "$PY" -u -m world_model.v2.nero.results.geom_noise_2026-11-19.study_fill --worlds $w:$((w+1)) --out "$OUT" "$@"
   done) > "$OUT/logs/proc$p.log" 2>&1 &
  pids+=($!); k=$((k+1))
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
echo "shard done: $k procs, $fail failed, $(ls "$OUT/runs" 2>/dev/null | grep -c '\.json$') run files in $OUT/runs"
[ $fail -eq 0 ]
