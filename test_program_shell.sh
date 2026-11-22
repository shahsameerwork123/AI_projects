#!/usr/bin/env bash

printf "India Standard Time (IST): "
TZ=Asia/Kolkata date '+%A, %d %B %Y %H:%M:%S %Z'

printf "Central European time (CET/CEST): "
TZ=Europe/Berlin date '+%A, %d %B %Y %H:%M:%S %Z'



