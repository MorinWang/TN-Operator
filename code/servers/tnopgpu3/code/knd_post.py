"""Compare the saved trains of a finished tensor-train run with the snapshots of a grid run, after the fact.
usage: knd_post.py TAG REF_TAG   (adds err_vs_dense / err_vs_dense_pert to the steps of results/knd/TAG.json)"""
import sys, json, knd_vlasov
R = '/root/tnop/results/knd'; tag, ref = sys.argv[1], sys.argv[2]
a = json.load(open(f'{R}/{tag}.json'))['args']; a['ref'] = ref; a['post'] = 1; argv = []
for k, v in a.items():
    if v is not None: argv += [f'--{k}', str(v)]
knd_vlasov.main(argv)
