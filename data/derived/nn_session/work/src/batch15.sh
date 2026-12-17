cd /work/src
# ablations for the record, clean protocol f234->01: pre-train 8000 steps on folds 2,3,4 with the ablated input,
# fine-tune 8 epochs (2 seeds) with the same ablation, score folds 0,1.  usage: batch15.sh NAME 'JSON' [NAME 'JSON' ...]
r() { n=$1; shift; python train_sup5.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
while [ $# -gt 1 ]; do
  N=$1; export MHC_ABL="$2"; shift; shift
  echo "ABLATION $N $MHC_ABL"
  python pretrain_con3.py --run pab_$N --folds 2,3,4 --steps 8000 > /dev/null 2>/work/runs/err_pab_$N.txt; grep -E "step 8000 " /work/runs/pab_$N/log.txt || tail -3 /work/runs/err_pab_$N.txt
  echo "$MHC_ABL" > /work/runs/pab_$N/MHC_ABL.json
  r ab_"$N"_a --epochs 8 --K 6 --folds 0,1 --init /work/runs/pab_$N/enc.pt --save 0 --seed 0
  r ab_"$N"_b --epochs 8 --K 6 --folds 0,1 --init /work/runs/pab_$N/enc.pt --save 0 --seed 1
  python cvscore.py ab_"$N"_a,ab_"$N"_b --folds 0,1 --items
  unset MHC_ABL
done
