cd /work/src
r() { n=$1; shift; python train_sup5.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
ft() { tag=$1; shift
  r "$tag"_a --K 6 --folds 0,1 --init /work/runs/p01_con_f234/enc.pt --save 0 --seed 0 "$@"
  r "$tag"_b --K 6 --folds 0,1 --init /work/runs/p01_con_f234/enc.pt --save 0 --seed 1 "$@"
  python cvscore.py "$tag"_a,"$tag"_b --folds 0,1; }
ft t1_lp3ft8 --epochs 11 --lp_epochs 3
ft t2_lp3ft8_low --epochs 11 --lp_epochs 3 --enc_lr_mult 0.3
ft t3_uniform --epochs 8 --wmode uniform
ft t4_noshare --epochs 8 --no_share
ft t5_nostd --epochs 8 --no_std
ft t6_sqrt --epochs 8 --wmode sqrt
python pretrain_con2.py --run pB_con_all_s1 --folds 0,1,2,3,4 --steps 20000 --seed 1 > /dev/null 2>/work/runs/err_pB.txt; grep -E "step 20000 |gpu hours" /work/runs/pB_con_all_s1/log.txt || tail -3 /work/runs/err_pB.txt
