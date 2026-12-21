#!/bin/bash
# The whole study, end to end, on a 2-core CPU (about 6 hours; every step is resumable and skips
# results that already exist). Two processes at a time, one thread each.
set -e
cd "$(dirname "$0")/.."
python3 data/generate.py sc-ideal sc-real wdm-real        # 255 MB dataset; skips files already there
python3 experiments/run_validation.py                      # SSFM convergence, linear SNR, GN model
python3 experiments/run_waterfall.py awgn                  # the LDPC code on its own

for sc in sc-ideal sc-real; do                             # every receiver at every launch power
  python3 experiments/run_equalizers.py $sc -4 -2 0 2 4 6 > results/eq_${sc}_a.log 2>&1 &
  python3 experiments/run_equalizers.py $sc -3 -1 1 3 5 > results/eq_${sc}_b.log 2>&1
  wait
done
python3 experiments/run_equalizers.py wdm-real -4 -2 0 2 4 > results/eq_wdm-real_a.log 2>&1 &
python3 experiments/run_equalizers.py wdm-real -3 -1 1 3 > results/eq_wdm-real_b.log 2>&1
wait

python3 experiments/run_waterfall.py sc-real 2 > results/waterfall_sc-real.log 2>&1 &
python3 experiments/run_waterfall.py sc-ideal 2 > results/waterfall_sc-ideal.log 2>&1
wait
python3 experiments/run_complexity.py sc-real 2 > results/complexity.log 2>&1 &
python3 experiments/run_reach.py sc-real > results/reach.log 2>&1
wait
python3 experiments/export_constellations.py sc-real 2

python3 experiments/make_figures.py
python3 scripts/make_tables.py > results/tables.md
python3 demo/anim_hero.py constellations_sc-real_P+2.0.npz
python3 demo/anim_training.py
python3 demo/anim_waterfall.py
python3 demo/anim_layers.py
python3 demo/anim_propagation.py
python3 demo/anim_dispersion.py
