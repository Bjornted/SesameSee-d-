#!/usr/bin/env python3
"""Send exactly one finite gait command. Run with robot securely supported."""
import argparse
from vision_controller import Esp32Client, MotionCommand

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('action',choices=['STATUS','STAND','FORWARD','TURN_LEFT','TURN_RIGHT','BACKWARD','STOP'])
p.add_argument('--esp-url',default='http://192.168.4.1')
p.add_argument('--execute',action='store_true',help='Confirm actual movement is intended')
a=p.parse_args()
c=Esp32Client(a.esp_url)
if a.action=='STATUS': print(c.status())
elif a.action=='STOP': print(c.stop())
else:
    if not a.execute: p.error('Support robot and pass --execute to confirm movement')
    try:
        print(c.send_and_wait(MotionCommand(a.action,cycles=0 if a.action=='STAND' else 1)))
    finally:
        c.emergency_stop()
