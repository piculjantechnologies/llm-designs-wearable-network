cd /work/src
r() { n=$1; shift; python train_sup3.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over|gpu hours" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
P=/work/runs/p01_con_f234/enc.pt
r s22_ft_frozen --epochs 15 --K 6 --folds 0,1 --init $P --freeze_enc --save 0
r s23_ft_ep8 --epochs 8 --K 6 --folds 0,1 --init $P --save 0
r s24_ft_ep15_seed1 --epochs 15 --K 6 --folds 0,1 --init $P --save 0 --seed 1
r s25_ft_ep15_lowlr --epochs 15 --K 6 --folds 0,1 --init $P --save 0 --enc_lr_mult 0.25
r s26_ft_ep15_lr5e4 --epochs 15 --K 6 --folds 0,1 --init $P --save 0 --lr 5e-4
r s27_ft_ep15_K3 --epochs 15 --K 3 --folds 0,1 --init $P --save 0
P=/work/runs/p03_con_long/enc.pt
r s28_p03_ft_ep15 --epochs 15 --K 6 --folds 0,1 --init $P --save 0
P=/work/runs/p02_con_m1/enc.pt
r s29_p02_ft_ep15 --epochs 15 --K 6 --folds 0,1 --init $P --save 0
