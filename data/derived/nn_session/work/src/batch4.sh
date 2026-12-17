cd /work/src
r() { n=$1; shift; python train_sup2.py --run $n "$@" > /dev/null 2>&1; echo $n; grep -E "CV over|gpu hours" /work/runs/$n/log.txt; }
python eval_agg.py s10_K3 2>&1 | grep -v Warn
P=/work/runs/p01_con_f234/enc.pt
r s16_con_ft_K3 --epochs 30 --K 3 --folds 0,1 --init $P --save 0
r s17_con_ft_frozen --epochs 30 --K 6 --folds 0,1 --init $P --freeze_enc --save 0
r s18_con_ft_lowlr --epochs 30 --K 6 --folds 0,1 --init $P --enc_lr_mult 0.25 --save 0
r s19_con_ft_ep15 --epochs 15 --K 6 --folds 0,1 --init $P --save 0
python pretrain_con.py --run p02_con_m1 --folds 2,3,4 --steps 8000 --m 1 --B 384 > /dev/null 2>&1; grep -E "step (1000|4000|8000)|gpu hours" /work/runs/p02_con_m1/log.txt
r s20_p02_ft --epochs 30 --K 6 --folds 0,1 --init /work/runs/p02_con_m1/enc.pt --save 0
python pretrain_con.py --run p03_con_long --folds 2,3,4 --steps 20000 > /dev/null 2>&1; grep -E "step (1000|4000|8000|20000)|gpu hours" /work/runs/p03_con_long/log.txt
r s21_p03_ft --epochs 30 --K 6 --folds 0,1 --init /work/runs/p03_con_long/enc.pt --save 0
