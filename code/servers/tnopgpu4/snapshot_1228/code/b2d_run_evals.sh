#!/bin/bash
# Evaluates whatever runs of the b2d stream are finished (finished pairs are skipped, so it can be called repeatedly).
# usage: b2d_run_evals.sh decay|closure|ablate|kolmo|dye|jac [tests]  (GPU 2; one instance per part at a time)
# RETRY=1 repeats the out-of-memory cases of the consolidated table (to be done when nothing else is on the card)
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1
R=/root/tnop/results/b2d; PY=/root/tnop/venv/bin/python; L=/root/tnop/logs/b2d; KO=/root/tnop/data/kolmo; cd /root/tnop/code
runs() { for g in "$@"; do ls $R/$g.pt 2>/dev/null | xargs -r -n1 basename | sed 's/\.pt$//'; done | tr '\n' ' '; }
exec 9> /tmp/b2d_eval_$1.lock; if [ -n "$WAIT" ]; then flock 9; else flock -n 9 || { echo "$1 already running"; exit 0; }; fi   # WAIT=1: queue behind a running instance
ALLT="N256_test N512_test N1024_test N2048_test N4096_test"
case $1 in
decay)   # item 3: the consolidated table. While the card is shared (RETRY unset) the grid baselines are evaluated up to 1024^2 only:
  # at 2048^2 and 4096^2 they need most of the card and would starve the training jobs; the final pass (RETRY=1) does everything.
  M="$(runs 'fnoS_s?' 'fnoL_s?' 'unet_s?' 'fnoS_lr3e-4_s?' 'fnoL_lr3e-4_s?' 'unet_lr3e-4_s?' 'fnoSmix_s?' 'fnoSmix_lr3e-4_s?' 'fnoSaug_s?' 'fnoSaug_lr3e-4_s?')"
  LIGHT="$(runs 'lag_Nc64_K4_s?' 'fnoup64_s?' 'fnoup128_s?') $(for r in $(runs 'fnoup64_s?' 'fnoup128_s?'); do echo -n "$r@keep "; done) coarse32 coarse64 coarse128 coarse256 coarse32p coarse64p coarse128p coarse32e coarse64e coarse128e lag0 persist"
  if [ -n "$RETRY" ]; then $PY b2d_eval.py --tag decay --retry_oom --tests ${2:-$ALLT} --models $LIGHT $M >> $L/eval_decay.out 2>&1
  else
    $PY b2d_eval.py --tag decay --tests ${2:-$ALLT} --models $LIGHT >> $L/eval_decay.out 2>&1
    $PY b2d_eval.py --tag decay --tests N256_test N512_test N1024_test --models $M >> $L/eval_decay.out 2>&1
  fi
  $PY b2d_table.py eval_decay --name table_decay > $L/table_decay.txt 2>&1 ;;
closure) # item 4: learned maps against the solver on the same coarse grid, at every Reynolds number
  M="$(runs 'lag_Nc16_K4_s?' 'lag_Nc32_K4_s?' 'lag_Nc64_K4_s?' 'hi512_Nc*_s?' 'hi1024_Nc*_s?' 'mixRe_Nc*_s?' 'hyb_Nc*_s?' 'hybmix_Nc*_s?' 'hyb512_Nc*_s?' 'hi512_Nc32_u4_s?' 'hybe512_Nc*_s?' 'hybemix_Nc*_s?' 'hybe_Nc*_s?')"
  BEST=$(for r in $(runs 'mixRe_Nc*_s?' 'hybemix_Nc*_s?' 'hybe512_Nc*_s?' 'hi512_Nc*_aug_s?' 'hi1024_Nc*_s?' 'hi512_Nc32_u4_s?'); do [ -f $R/${r}_best.pt ] && echo -n "$r@best "; done)
  $PY b2d_eval.py --tag closure --tests ${2:-$ALLT} --models $M $BEST coarse16 coarse32 coarse64 coarse128 coarse256 coarse16p coarse32p coarse64p coarse16e coarse32e coarse64e lag0_Nc16 lag0_Nc32 lag0 persist >> $L/eval_closure.out 2>&1
  $PY b2d_table.py eval_closure --name table_closure > $L/table_closure.txt 2>&1 ;;
ablate)  # item 5
  M="$(runs 'lag_Nc*_K?_s?' 'lag_Nc64_K4_lie_s?' 'lag_Nc64_K4_vel_s?' 'lag_Nc64_K4_disp_s?' 'lag_Nc64_K4_n*_s?')"
  $PY b2d_eval.py --tag ablate --tests N256_test N1024_test --models $M coarse32 coarse64 coarse128 lag0 persist >> $L/eval_ablate.out 2>&1
  $PY b2d_table.py eval_ablate --name table_ablate > $L/table_ablate.txt 2>&1
  for st in 1 2 4 8; do
    $PY b2d_eval.py --tag ablate_st$st --stride $st --roll $((32/st)) --tests N256_test N1024_test --models $(runs "lag_Nc64_K4_st${st}_s?") coarse64 coarse128 lag0 persist >> $L/eval_ablate.out 2>&1
    $PY b2d_table.py eval_ablate_st$st --name table_ablate_st$st > $L/table_ablate_st$st.txt 2>&1
  done ;;
kolmo)   # item 4, forced flow
  $PY b2d_eval.py --tag kolmo --root $KO --stride 1 --roll 50 --tests N256_test --models $(runs 'kol_Nc*_n*_s?' 'kolhyb_Nc*_n*_s?' 'kolhybe_Nc*_n*_s?' 'kolf_Nc*_n*_s?' 'kolhybef_Nc*_n*_s?') $(for r in $(runs 'kol_Nc*_n*_s?' 'kolhybe_Nc*_n*_s?' 'kolf_Nc*_n*_s?' 'kolhybef_Nc*_n*_s?'); do [ -f $R/${r}_best.pt ] && echo -n "$r@best "; done) coarse32 coarse64 coarse128 coarse256 coarse32p coarse64p coarse32e coarse64e coarse128e coarse32pf coarse64pf coarse128pf coarse256pf coarse32ef coarse64ef coarse128ef lag0_Nc32 lag0 persist >> $L/eval_kolmo.out 2>&1
  $PY b2d_table.py eval_kolmo --name table_kolmo > $L/table_kolmo.txt 2>&1 ;;
kolmo_hi) # forced flow on the 1024^2 test flows and their truncation to 256^2 (every 5th start frame, 16-step rollout, main rows only)
  $PY b2d_eval.py --tag kolmo_hi --root $KO --stride 1 --roll 16 --one_every 5 --tests N256_test_t1024 N1024_test --models $(runs 'kol_Nc*_n80_s?' 'kol_Nc*_n160_s?' 'kolhybe_Nc*_n80_s?' 'kolf_Nc*_n80_s?' 'kolhybef_Nc*_n80_s?') coarse64 coarse64p coarse64pf coarse64ef coarse32pf coarse32ef coarse128pf lag0 persist >> $L/eval_kolmo.out 2>&1
  $PY b2d_table.py eval_kolmo_hi --name table_kolmo_hi > $L/table_kolmo_hi.txt 2>&1 ;;
dye)     # item 6
  $PY b2d_mixing.py --N 4096 --tag dye_N4096 --models $(runs 'lag_Nc64_K4_s?') coarse32 coarse64 coarse128 coarse64p lag0 >> $L/dye_N4096.out 2>&1
  $PY b2d_dye_table.py > $L/table_dye.txt 2>&1 ;;
dye_b)   # item 6, further maps (run once, when the closure runs are finished): solvers with eddy damping, hybrids, mixed-Re operator
  $PY b2d_mixing.py --N 4096 --tag dye_N4096_b --snap hybemix_Nc64_aug_s0 --models coarse32e coarse64e coarse128e $(runs 'hybemix_Nc64_aug_s?' 'mixRe_Nc64_aug_s?' 'hybe_Nc64_s?') >> $L/dye_N4096.out 2>&1
  $PY b2d_dye_table.py > $L/table_dye.txt 2>&1 ;;
jac)     # item 5, area preservation
  $PY b2d_jac.py --models $(runs 'lag_Nc64_K4_s?' 'lag_Nc64_K4_vel_s?' 'lag_Nc64_K4_disp_s?' 'lag_Nc64_K4_lie_s?' 'lag_Nc64_K?_s?' 'lag_Nc32_K4_s?' 'lag_Nc128_K4_s?') coarse64 coarse64p lag0 >> $L/jac.out 2>&1 ;;
esac
