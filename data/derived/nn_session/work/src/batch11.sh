cd /work/src
# usage: batch11.sh LETTER SEED [LETTER SEED ...] : pre-train encoder p<LETTER>_con_all_s<SEED> (base config, 20k steps) and fine-tune one 5-fold run
r3() { n=$1; shift; python train_sup3.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
while [ $# -gt 1 ]; do
  L=$1; S=$2; shift; shift
  PR=p"$L"_con_all_s"$S"
  python pretrain_con2.py --run $PR --folds 0,1,2,3,4 --steps 20000 --seed $S > /dev/null 2>/work/runs/err_$PR.txt; grep -E "step 20000 |gpu hours" /work/runs/$PR/log.txt || tail -3 /work/runs/err_$PR.txt
  r3 f"$L"_s0 --epochs 8 --K 6 --init /work/runs/$PR/enc.pt --seed "$S"0
done
