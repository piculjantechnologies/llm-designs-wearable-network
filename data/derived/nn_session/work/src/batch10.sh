cd /work/src
r() { n=$1; shift; python train_sup5.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
r3() { n=$1; shift; python train_sup3.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
ft() { tag=$1; P=/work/runs/$2/enc.pt; shift; shift
  r "$tag"_a --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 0 "$@"
  r "$tag"_b --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 1 "$@"
  python cvscore.py "$tag"_a,"$tag"_b --folds 0,1; }
python pretrain_cls.py --run p08_cls_f234 --folds 2,3,4 --steps 8000 > /dev/null 2>/work/runs/err_p08.txt; grep -E "step (1000|8000) |gpu hours" /work/runs/p08_cls_f234/log.txt || tail -3 /work/runs/err_p08.txt
ft t7_p08 p08_cls_f234
P=/work/runs/pB_con_all_s1/enc.pt
r3 fB_s0 --epochs 8 --K 6 --init $P --seed 10
r3 fB_s1 --epochs 8 --K 6 --init $P --seed 11
r3 fB_s2 --epochs 8 --K 6 --init $P --seed 12
python cvscore.py fA_s0,fA_s1 fA_s0,fB_s0 fB_s0,fB_s1,fB_s2 fA_s0,fA_s1,fA_s2,fB_s0,fB_s1,fB_s2
