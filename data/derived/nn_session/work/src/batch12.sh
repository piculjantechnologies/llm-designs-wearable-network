cd /work/src
r() { n=$1; shift; python train_sup5.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
ft() { tag=$1; P=/work/runs/$2/enc.pt; shift; shift
  r "$tag"_a --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 0 "$@"
  r "$tag"_b --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 1 "$@"
  python cvscore.py "$tag"_a,"$tag"_b --folds 0,1; }
python cvscore.py fA_s0,fB_s0,fC_s0,fD_s0 fA_s0,fA_s1,fA_s2,fB_s0,fB_s1,fB_s2,fC_s0,fD_s0
python pretrain_con2.py --run p09_t005 --folds 2,3,4 --steps 8000 --temp 0.05 > /dev/null 2>/work/runs/err_p09.txt; grep -E "step 8000 |gpu hours" /work/runs/p09_t005/log.txt || tail -3 /work/runs/err_p09.txt
ft t8_p09 p09_t005
python pretrain_con2.py --run p10_B384 --folds 2,3,4 --steps 8000 --B 384 --m 2 > /dev/null 2>/work/runs/err_p10.txt; grep -E "step 8000 |gpu hours" /work/runs/p10_B384/log.txt || tail -3 /work/runs/err_p10.txt
ft t9_p10 p10_B384
