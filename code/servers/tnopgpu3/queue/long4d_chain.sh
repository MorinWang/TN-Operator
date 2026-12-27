cd /root/tnop/code
while pgrep -f "[s]tr_diag_d2_pairs_N128_r512" > /dev/null; do sleep 30; done
for n in 64 128 256; do
../venv/bin/python knd_spectral.py --tag ts_obl_d2_spec_N${n}_long --d 2 --N $n --test twostream --pert obl --alpha 1e-3 --k 0.2 --vmax 7 --steps 750 --snap 0 > ../logs/knd/ts_obl_d2_spec_N${n}_long.out 2>&1
done
../venv/bin/python knd_vlasov.py --tag ts_obl_d2_pairs_N1024_r64_long --state tt --layout pairs --dt 0.2 --save_every 250 --mem 1 --d 2 --N 1024 --rank 64 --chi 64 --eps 1e-6 --test twostream --pert obl --alpha 1e-3 --k 0.2 --vmax 7 --steps 750 --grow 8 --rcond 1e-9 > ../logs/knd/ts_obl_d2_pairs_N1024_r64_long.out 2>&1
