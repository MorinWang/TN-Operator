cd /root/tnop/code
while pgrep -f "[s]pec_chain.sh" > /dev/null; do sleep 30; done
bash /root/tnop/queue/long_chain.sh
