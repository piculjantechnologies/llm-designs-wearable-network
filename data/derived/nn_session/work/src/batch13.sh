cd /work/src
r() { n=$1; shift; python train_sup5.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
ft() { tag=$1; P=/work/runs/$2/enc.pt; shift; shift
  r "$tag"_a --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 0 "$@"
  r "$tag"_b --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 1 "$@"
  python cvscore.py "$tag"_a,"$tag"_b --folds 0,1; }
python pretrain_con3.py --run p11_T --folds 2,3,4 --steps 8000 --lr 1e-3 --enc '{"arch":"T"}' > /dev/null 2>/work/runs/err_p11.txt; grep -E "step (1000|8000) |gpu hours" /work/runs/p11_T/log.txt || tail -3 /work/runs/err_p11.txt
ft t10_p11 p11_T --enc '{"arch":"T"}'
ft t11_p11_lr1e3 p11_T --enc '{"arch":"T"}' --lr 1e-3
python cvscore.py s23_ft_ep8,s30_p01_ep8_seed1,t10_p11_a,t10_p11_b s23_ft_ep8,s30_p01_ep8_seed1,s35_p06_a,s35_p06_b --folds 0,1
