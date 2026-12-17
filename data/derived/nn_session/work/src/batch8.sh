cd /work/src
r() { n=$1; shift; python train_sup4.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
python probe_cv.py pA_con_all_s0 fA_s0 2>&1 | grep -v Warn
python make_final.py fA_s0 fA_s1 fA_s2 && python check_predict.py 2>&1 | grep -v Warn
P=/work/runs/p01_con_f234/enc.pt
r s40_con1_ep8_a --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 0 --con_w 1.0
r s40_con1_ep8_b --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 1 --con_w 1.0
python cvscore.py s40_con1_ep8_a,s40_con1_ep8_b --folds 0,1
r s41_con1_ep15_a --epochs 15 --K 6 --folds 0,1 --init $P --save 0 --seed 0 --con_w 1.0
r s41_con1_ep15_b --epochs 15 --K 6 --folds 0,1 --init $P --save 0 --seed 1 --con_w 1.0
python cvscore.py s41_con1_ep15_a,s41_con1_ep15_b --folds 0,1
r s42_con1_ep15_B96 --epochs 15 --K 6 --B 96 --folds 0,1 --init $P --save 0 --seed 0 --con_w 1.0
r s43_con03_ep8 --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 0 --con_w 0.3
r s44_scratch_con1_ep30 --epochs 30 --K 6 --folds 0,1 --save 0 --seed 0 --con_w 1.0
