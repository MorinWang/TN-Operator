#!/bin/bash
# Writes the job lists of the b2d stream (one shell command per line; run by b2d_q.sh LANE, all on GPU 2).
# NOTE: the lanes were re-ordered and extended by hand during the night of 12-20 (hybrids, eddy damping, shift augmentation,
# path-integrated forcing, learning-rate pilots written by b2d_pick_lr.py). The lists that were actually run are kept in
# code/b2d_queue/ (b2d_A..E.txt and gpu2.txt, copied from /root/tnop/queue); this script only documents the first stages.
# usage: b2d_make_queue.sh STAGE   (stages are appended to the lane files, so each stage is called once)
Q=/root/tnop/queue; PY=/root/tnop/venv/bin/python; D=/root/tnop/data/decay; KO=/root/tnop/data/kolmo; V="--val $D/N256_val"
T() { lane=$1; name=$2; shift 2; echo "$PY b2d_train.py --name $name $@ > ../logs/b2d/$name.out 2>&1" >> $Q/b2d_$lane.txt; }
case $1 in
main)   # item 2, equal budget (60 epochs, batch 16, AdamW one-cycle), seed 0 first, then the learning-rate pilots of the grid baselines
  for s in 0 1 2 3 4; do T A lag_Nc64_K4_s$s --model lag --seed $s $V; done
  for s in 0 1 2 3 4; do T A fnoup64_s$s --model fnoup --Nc 64 --width 64 --modes 32 --seed $s $V; done
  for s in 0 1 2 3 4; do T A fnoup128_s$s --model fnoup --Nc 128 --width 64 --modes 32 --seed $s $V; done
  T B fnoS_s0 --model fno --width 32 --modes 24 --seed 0 $V
  T B unet_s0 --model unet --seed 0 $V
  T B fnoS_lr3e-4_s0 --model fno --width 32 --modes 24 --lr 3e-4 --seed 0 $V
  T B unet_lr3e-4_s0 --model unet --lr 3e-4 --seed 0 $V
  T C fnoL_s0 --model fno --width 64 --modes 32 --seed 0 $V
  T C fnoL_lr3e-4_s0 --model fno --width 64 --modes 32 --lr 3e-4 --seed 0 $V
  ;;
ablate) # item 5, three seeds each (the reference configuration is lag_Nc64_K4_s*)
  for s in 0 1 2; do
    for Nc in 32 128; do T A lag_Nc${Nc}_K4_s$s --model lag --Nc $Nc --seed $s $V; done
    for K in 1 2 8; do T A lag_Nc64_K${K}_s$s --model lag --K $K --seed $s $V; done
    T A lag_Nc64_K4_lie_s$s --model lag --split lie --seed $s $V
    T A lag_Nc64_K4_vel_s$s --model lag --head vel --seed $s $V
    T A lag_Nc64_K4_disp_s$s --model lag --head disp --seed $s $V
    for n in 12 24 48 96; do T A lag_Nc64_K4_n${n}_s$s --model lag --ntrain $n --steps 5760 --seed $s $V; done
    for st in 1 2 4 8; do T A lag_Nc64_K4_st${st}_s$s --model lag --stride $st --allpairs --steps 5760 --seed $s $V; done
    T A lag_Nc16_K4_s$s --model lag --Nc 16 --seed $s $V
  done
  ;;
kolmo)  # item 4, forced flow against the size of the training set (20000 gradient steps each, frames 0.2 apart)
  for s in 0 1 2; do for n in 80 6 20 40 160; do for Nc in 64 32; do
    T D kol_Nc${Nc}_n${n}_s$s --model lag --Nc $Nc --train $KO/N256_train --val $KO/N256_val --stride 1 --ntrain $n --steps 20000 --gpu_data_GB 1 --seed $s
  done; done; done
  ;;
closure) # item 4: operators trained at high Reynolds number (512^2: nu 1.25e-4; 1024^2: nu 3.1e-5) and on mixed Reynolds numbers,
  # coarse reading grids 16, 32 and 64; the last 4 trajectories of every training set are held out for monitoring
  for s in 0 1 2; do for Nc in 32 64 16; do T $2 hi512_Nc${Nc}_s$s --model lag --Nc $Nc --train $D/N512_train --seed $s; done; done
  echo "while [ ! -f $D/N1024_train/meta.json ]; do sleep 20; done" >> $Q/b2d_$2.txt
  for s in 0 1 2; do for Nc in 32 64 16; do
    T $2 hi1024_Nc${Nc}_s$s --model lag --Nc $Nc --train $D/N1024_train --gpu_data_GB 1 --seed $s
    T $2 mixRe_Nc${Nc}_s$s --model lag --Nc $Nc --train $D/N256_train $D/N512_train $D/N1024_train --gpu_data_GB 1 --seed $s
  done; done
  ;;
closure2) # item 4, order used after the first nine hi512 runs: seeds outermost; hyb = coarse solver + learned correction (K 8, padding rule)
  echo "while [ ! -f $D/N1024_train/meta.json ]; do sleep 20; done" >> $Q/b2d_$2.txt
  MIX="$D/N256_train $D/N512_train $D/N1024_train"
  for s in 0 1 2; do for Nc in 32 64; do
    T $2 hyb_Nc${Nc}_s$s --model hyb --K 8 --Nc $Nc --seed $s $V
    T $2 hi1024_Nc${Nc}_s$s --model lag --Nc $Nc --train $D/N1024_train --gpu_data_GB 1 --seed $s
    T $2 mixRe_Nc${Nc}_s$s --model lag --Nc $Nc --train $MIX --gpu_data_GB 1 --seed $s
    T $2 hybmix_Nc${Nc}_s$s --model hyb --K 8 --Nc $Nc --train $MIX --gpu_data_GB 1 --seed $s
  done; done
  for s in 0 1 2; do
    T $2 hyb_Nc16_s$s --model hyb --K 8 --Nc 16 --seed $s $V
    T $2 hi1024_Nc16_s$s --model lag --Nc 16 --train $D/N1024_train --gpu_data_GB 1 --seed $s
    T $2 mixRe_Nc16_s$s --model lag --Nc 16 --train $MIX --gpu_data_GB 1 --seed $s
    T $2 hybmix_Nc16_s$s --model hyb --K 8 --Nc 16 --train $MIX --gpu_data_GB 1 --seed $s
  done
  ;;
kolmo2)  # item 4, forced flow, order used after the first run: the two ends of the data scan and the hybrid first
  KT="--train $KO/N256_train --val $KO/N256_val --stride 1 --steps 20000 --gpu_data_GB 1"
  T $2 kol_Nc32_n80_s0 --model lag --Nc 32 $KT --ntrain 80 --seed 0
  for s in 0 1 2; do
    for Nc in 64 32; do
      [ $s -gt 0 ] && T $2 kol_Nc${Nc}_n80_s$s --model lag --Nc $Nc $KT --ntrain 80 --seed $s
      T $2 kol_Nc${Nc}_n6_s$s --model lag --Nc $Nc $KT --ntrain 6 --seed $s
      T $2 kolhyb_Nc${Nc}_n80_s$s --model hyb --K 8 --Nc $Nc $KT --ntrain 80 --seed $s
    done
  done
  for s in 0 1 2; do for n in 20 40; do T $2 kol_Nc64_n${n}_s$s --model lag --Nc 64 $KT --ntrain $n --seed $s; done; done
  for s in 0 1 2; do for Nc in 64 32; do T $2 kolhyb_Nc${Nc}_n6_s$s --model hyb --K 8 --Nc $Nc $KT --ntrain 6 --seed $s; done; done
  for s in 0 1 2; do for n in 20 40; do T $2 kol_Nc32_n${n}_s$s --model lag --Nc 32 $KT --ntrain $n --seed $s; done; done
  for s in 0 1 2; do for Nc in 64 32; do T $2 kol_Nc${Nc}_n160_s$s --model lag --Nc $Nc $KT --ntrain 160 --seed $s; done; done
  ;;
esac
