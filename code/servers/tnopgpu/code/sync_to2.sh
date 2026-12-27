#!/bin/bash
# copy data and checkpoints from this server to tnopgpu2 (server to server)
R="rsync -a -e \"ssh -p PORT -i /root/.ssh/id_tnop -o StrictHostKeyChecking=accept-new\""
T=root@SERVER:/root/tnop
cd /root/tnop
eval $R --include="*.pt" --include="*.json" --exclude="*" results/ $T/results/
eval $R --relative data/decay/N256_train data/decay/N256_val data/decay/N256_test $T/
eval $R --relative data/kolmo/N256_train data/kolmo/N256_val data/kolmo/N256_test data/kolmo/N256_big data/kolmo/N1024_test $T/
eval $R --relative data/decay/N512_test data/decay/N1024_test data/decay/N2048_test $T/
echo SYNC_DONE
