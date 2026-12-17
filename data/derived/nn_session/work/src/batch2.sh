cd /work/src
r() { n=$1; shift; python train_sup.py --run $n "$@" > /dev/null 2>&1; echo $n; grep -E "CV over|gpu hours" /work/runs/$n/log.txt; }
r s05_base_seed1 --epochs 30 --seed 1
r s06_prof --epochs 30 --enc '{"prof":32}'
r s07_prof_tod --epochs 30 --enc '{"prof":32,"tod_bins":8}'
r s08_ep20 --epochs 20
r s09_K6 --epochs 30 --K 6
