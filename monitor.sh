#!/bin/bash
# monitor.sh
# utility to monitor GPU and training logs on the server

echo "============================================================"
echo "INF-117 Server Monitoring Utility"
echo "============================================================"

# Check GPU status
echo -e "\n[ GPU Status ]"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader

# Check if training is running
echo -e "\n[ Training Processes ]"
ps aux | grep "[T]rain.py" || echo "No Train.py process found."

# Watch logs (optional, run with 'tail -f' manually if needed)
echo -e "\n[ Recent Logs ]"
if [ -f "logs/train.log" ]; then
    tail -n 10 logs/train.log
else
    echo "logs/train.log not found."
fi
echo "============================================================"
