cd /work/src
r() { n=$1; shift; python train_sup.py --run $n "$@" > /dev/null 2>&1; echo $n; grep -E "CV over|gpu hours" /work/runs/$n/log.txt; }
r s10_K3 --epochs 30 --K 3
r s11_K6_small --epochs 30 --K 6 --enc '{"d0":48,"dims":[64,96,128],"demb":128}' --dh 128
r s12_K6_drop --epochs 30 --K 6 --drop 0.5 --enc '{"drop":0.2}'
r s13_K6_lr1e3 --epochs 30 --K 6 --lr 1e-3
r s14_K6_wd --epochs 30 --K 6 --wd 0.3
python pretrain_con.py --run p01_con_f234 --folds 2,3,4 --steps 8000 > /dev/null 2>&1; grep -E "step (1000|4000|8000)|gpu hours|participants" /work/runs/p01_con_f234/log.txt
r s15_K6_con_ft --epochs 30 --K 6 --folds 0,1 --init /work/runs/p01_con_f234/enc.pt
python cvscore.py s09_K6 s01_base,s05_base_seed1 --folds 0,1
