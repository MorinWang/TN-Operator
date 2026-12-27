cd /root/tnop/code
for n in 128 256; do ../venv/bin/python knd_spectral.py --tag ts_obl_d2_spec_N${n}_long --d 2 --N $n --test twostream --pert obl --alpha 1e-3 --k 0.2 --vmax 7 --steps 750 --snap 0 --save_every 125 > ../logs/knd/ts_obl_d2_spec_N${n}_long.out 2>&1; done
