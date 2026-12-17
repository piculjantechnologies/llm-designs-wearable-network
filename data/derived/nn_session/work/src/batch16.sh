cd /work/src
r() { n=$1; shift; python train_sup5.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
python pretrain_con4.py --run p12_blocks --folds 2,3,4 --steps 8000 > /dev/null 2>/work/runs/err_p12.txt; grep -E "step (1000|8000) |gpu hours" /work/runs/p12_blocks/log.txt || tail -3 /work/runs/err_p12.txt
r t14_p12_a --epochs 8 --K 6 --folds 0,1 --init /work/runs/p12_blocks/enc.pt --save 0 --seed 0
r t14_p12_b --epochs 8 --K 6 --folds 0,1 --init /work/runs/p12_blocks/enc.pt --save 0 --seed 1
python cvscore.py t14_p12_a,t14_p12_b s23_ft_ep8,s30_p01_ep8_seed1 --folds 0,1 --items
python cvscore.py t14_p12_a,t14_p12_b s23_ft_ep8,s30_p01_ep8_seed1 --folds 0,1 --maxdays 1 --items
python cvscore.py t14_p12_a,t14_p12_b s23_ft_ep8,s30_p01_ep8_seed1 --folds 0,1 --maxdays 7
