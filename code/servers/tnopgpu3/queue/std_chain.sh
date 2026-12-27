cd /root/tnop/code
while pgrep -f "[f]used_chain.sh" > /dev/null; do sleep 30; done
for spec in "64 96 32" "32 48 16"; do set -- $spec
../venv/bin/python knd_vlasov.py --tag ts_obl_d2_pairs_N128_std_c$1 --state tt --layout pairs --dt 0.2 --save_every 50 --mem 1 --d 2 --N 128 --rank $2 --chi $1 --eps 1e-6 --test twostream --pert obl --alpha 1e-3 --k 0.2 --vmax 7 --steps 250 --grow $3 --rcond 1e-9 --over 1.0 --ref ts_obl_d2_dense_N128 > ../logs/knd/ts_obl_d2_pairs_N128_std_c$1.out 2>&1
done
