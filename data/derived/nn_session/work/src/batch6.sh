cd /work/src
r() { n=$1; shift; python train_sup3.py --run $n "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "CV over" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
ft() { tag=$1; P=/work/runs/$2/enc.pt; shift; shift
  r "$tag"_a --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 0 "$@"
  r "$tag"_b --epochs 8 --K 6 --folds 0,1 --init $P --save 0 --seed 1 "$@"
  python cvscore.py "$tag"_a,"$tag"_b --folds 0,1; }
pt() { n=$1; shift; python pretrain_con2.py --run $n --folds 2,3,4 "$@" > /dev/null 2>/work/runs/err_$n.txt; echo $n; grep -E "step 8000 |gpu hours" /work/runs/$n/log.txt || tail -3 /work/runs/err_$n.txt; }
r s31_p01_ep8_lr5e4 --epochs 8 --K 6 --folds 0,1 --init /work/runs/p01_con_f234/enc.pt --save 0 --lr 5e-4
r s32_p01_ep5 --epochs 5 --K 6 --folds 0,1 --init /work/runs/p01_con_f234/enc.pt --save 0
pt p04_aug --steps 8000 --gdrop 0.25 --no_dayidx
ft s33_p04 p04_aug
pt p05_t02 --steps 8000 --temp 0.2
ft s34_p05 p05_t02
pt p06_big --steps 8000 --enc '{"d0":96,"dims":[128,192,256],"demb":384}'
ft s35_p06 p06_big --enc '{"d0":96,"dims":[128,192,256],"demb":384}'
pt p07_m4 --steps 8000 --m 4 --B 128
ft s36_p07 p07_m4
