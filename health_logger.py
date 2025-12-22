import time
import logging
import psutil
import datetime
import subprocess

logfile = f"sys_health_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(filename=logfile, level=logging.INFO, format="%(asctime)s %(message)s")

def log_gpu():
    try:
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,temperature.gpu,power.draw', '--format=csv,noheader,nounits'])
        logging.info(f"GPU: {output.decode().strip()}")
    except Exception as e:
        logging.info(f"GPU: Not available ({e})")

logging.info("Starting system health logging...")

try:
    while True:
        cpu = psutil.cpu_percent(interval=1)
        mem = psutil.virtual_memory().percent
        disk = psutil.disk_io_counters()
        logging.info(f"CPU: {cpu}% | MEM: {mem}% | DISK_R: {disk.read_bytes} | DISK_W: {disk.write_bytes}")
        log_gpu()
        time.sleep(5)
except KeyboardInterrupt:
    logging.info("Logging interrupted by user.")