cd /work/src
r() { n=$1; shift; python train_sup3.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
python pretrain_con2.py --run pA_con_all_s0 --folds 0,1,2,3,4 --steps 20000 --seed 0 > /dev/null 2>/work/runs/err_pA.txt; grep -E "step (8000|20000) |gpu hours|participants" /work/runs/pA_con_all_s0/log.txt || tail -3 /work/runs/err_pA.txt
P=/work/runs/pA_con_all_s0/enc.pt
r fA_s0 --epochs 8 --K 6 --init $P --seed 0
r fA_s1 --epochs 8 --K 6 --init $P --seed 1
r fA_s2 --epochs 8 --K 6 --init $P --seed 2
python cvscore.py fA_s0,fA_s1 fA_s0,fA_s1,fA_s2 --items
