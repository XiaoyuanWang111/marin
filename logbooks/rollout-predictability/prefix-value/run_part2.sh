#!/usr/bin/env bash
# Prefix value models: the order in which the stages ran (3 processors, 9 GB of memory).
# Usage: bash run_part2.sh S STAGE   (S = a work folder holding build/, tok/, venv/ and part2/models/)
#   STAGE plan      meta, plan (draws the grader-noise sample), K2 vocabulary, K3 sets        (1 process)
#   STAGE features  K1, K2 and K3 input text at every cut                                    (3 processes)
#   STAGE lanes     fit lane (1 process): K1 and K1-text, K2 single, K2 agentic, then K3 once embedded, then tables;
#                   embed lane (2 processes): K3 priority 1, then 2 and 4, then 3, then 5
#   STAGE stepc     K1/K2 weights, the grader-noise and pair fragments, counts over the read pairs, tables
set -euo pipefail
S="$1"
STAGE="$2"
P2="$(cd "$(dirname "$0")" && pwd)"
PY="$S/venv/bin/python -I"
OUT="$S/part2/full"
TOK="$S/tok/marin-tokenizer-tools-3f6879a/tokenizer.json"
MD="$(ls -d "$S"/part2/models/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/*/)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
mkdir -p "$OUT"
stamp() { date -u +%H:%M:%S; }

embed_lane() {
    for w in 0 1; do $PY "$P2/p2_embed.py" "$OUT" "$MD" 1 $w 2 > "$OUT/embed1_$w.log" 2>&1 & done
    wait
    $PY "$P2/p2_embed.py" "$OUT" "$MD" 2 0 1 > "$OUT/embed2.log" 2>&1 &
    $PY "$P2/p2_embed.py" "$OUT" "$MD" 4 0 1 > "$OUT/embed4.log" 2>&1 &
    wait
    for w in 0 1; do $PY "$P2/p2_embed.py" "$OUT" "$MD" 3 $w 2 > "$OUT/embed3_$w.log" 2>&1 & done
    wait
    echo "$(stamp)" > "$OUT/embed_p1to4.done"
    for w in 0 1; do $PY "$P2/p2_embed.py" "$OUT" "$MD" 5 $w 2 > "$OUT/embed5_$w.log" 2>&1 & done
    wait
    echo "$(stamp)" > "$OUT/embed_p5.done"
}

fit_lane() {
    $PY "$P2/p2_fit.py" "$OUT" both K1 K1text > "$OUT/fit_k1.log" 2>&1
    $PY "$P2/p2_fit.py" "$OUT" single K2 > "$OUT/fit_k2_single.log" 2>&1
    $PY "$P2/p2_fit.py" "$OUT" agentic K2 > "$OUT/fit_k2_agentic.log" 2>&1
    while [ ! -f "$OUT/embed_p1to4.done" ]; do sleep 30; done
    $PY "$P2/p2_fit.py" "$OUT" single K3 > "$OUT/fit_k3_single.log" 2>&1
    while [ ! -f "$OUT/embed_p5.done" ]; do sleep 30; done
    $PY "$P2/p2_fit.py" "$OUT" agentic K3 > "$OUT/fit_k3_agentic.log" 2>&1
    mkdir -p "$OUT/tables"
    $PY "$P2/p2_metrics.py" "$OUT" "$OUT/tables" > "$OUT/metrics.log" 2>&1
    $PY "$P2/p2_report.py" "$OUT" "$OUT/tables" > "$OUT/report.log" 2>&1
    echo "$(stamp)" > "$OUT/lanes.done"
}

case "$STAGE" in
plan)
    $PY "$P2/p2_plan.py" meta "$S/build" "$OUT"
    $PY "$P2/p2_plan.py" plan "$OUT"
    $PY "$P2/p2_plan.py" vocab "$S/build" "$OUT"
    $PY "$P2/p2_plan.py" k3sets "$OUT"
    ;;
features)
    for w in 0 1 2; do $PY "$P2/p2_features.py" "$S/build" "$OUT" "$TOK" $w 3 > "$OUT/features_$w.log" 2>&1 & done
    wait
    ;;
lanes)
    echo "$(stamp) lanes start"
    embed_lane &
    fit_lane
    wait
    echo "$(stamp) lanes done"
    ;;
stepc)
    # Weights and by-eye fragments (printed to the work folder only), table dump.
    mkdir -p "$OUT/coef"
    for d in single agentic; do
        $PY "$P2/p2_coef.py" k1 "$OUT" K1 $d "$OUT/coef/coef_k1_$d.csv" > /dev/null
        $PY "$P2/p2_coef.py" k2 "$S/build" "$OUT" $d 1500 25 "$OUT/coef/coef_k2_$d.csv" > "$OUT/coef/coef_k2_$d.txt" 2>&1
    done
    $PY "$P2/p2_coef.py" k1 "$OUT" K1text agentic "$OUT/coef/coef_k1text_agentic.csv" > /dev/null
    $PY "$P2/p2_eye.py" noise "$S/build" "$OUT" polaris-53k > "$OUT/noise_polaris.txt" 2>&1
    $PY "$P2/p2_eye.py" noise "$S/build" "$OUT" reasoning_gym > "$OUT/noise_rg.txt" 2>&1
    for fam in polaris-53k reasoning_gym contrastive_solver; do
        $PY "$P2/p2_eye.py" pairs "$S/build" "$OUT" "$TOK" $fam completed best 0.5 15 > "$OUT/eye_$fam.txt" 2>&1
    done
    $PY "$P2/p2_eye_counts.py" "$OUT" > "$OUT/eye_counts.txt" 2>&1
    $PY "$P2/p2_tables_md.py" "$OUT/tables" > "$OUT/tables_md.txt" 2>&1
    ;;
*)
    echo "unknown stage $STAGE" >&2
    exit 2
    ;;
esac
