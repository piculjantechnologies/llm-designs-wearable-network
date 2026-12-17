cd /work/src
python train_sup.py --run s01_base --epochs 30 --save 0 > /dev/null 2>&1; grep -E "CV over|gpu hours" /work/runs/s01_base/log.txt
python train_sup.py --run s02_ep60 --epochs 60 --save 0 > /dev/null 2>&1; grep -E "CV over|gpu hours" /work/runs/s02_ep60/log.txt
python train_sup.py --run s03_K32 --epochs 30 --K 32 --save 0 > /dev/null 2>&1; grep -E "CV over|gpu hours" /work/runs/s03_K32/log.txt
python train_sup.py --run s04_nostd --epochs 30 --no_std --save 0 > /dev/null 2>&1; grep -E "CV over|gpu hours" /work/runs/s04_nostd/log.txt
