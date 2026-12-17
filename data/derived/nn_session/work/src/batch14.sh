cd /work/src
r() { n=$1; shift; python train_sup5.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
ft() { tag=$1; P=/work/runs/$2/enc.pt; shift; shift
  r "$tag"_a --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 0 "$@"
  r "$tag"_b --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 1 "$@"
  python cvscore.py "$tag"_a,"$tag"_b --folds 0,1; }
python cvscore.py s23_ft_ep8,s30_p01_ep8_seed1,t11_p11_lr1e3_a,t11_p11_lr1e3_b --folds 0,1
ft t12_p11_lr4e4 p11_T --enc '{"arch":"T"}' --lr 4e-4
ft t13_p11_lr1e3_enc03 p11_T --enc '{"arch":"T"}' --lr 1e-3 --enc_lr_mult 0.3
python cvscore.py s23_ft_ep8,s30_p01_ep8_seed1,t12_p11_lr4e4_a,t12_p11_lr4e4_b s23_ft_ep8,s30_p01_ep8_seed1,t13_p11_lr1e3_enc03_a,t13_p11_lr1e3_enc03_b --folds 0,1
