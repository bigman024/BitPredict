Set oShell = CreateObject("WScript.Shell")
oShell.Run "wsl.exe -d Ubuntu -- bash -lc 'cd ~/btc_signals && venv/bin/python bitpredict.py'", 0, False
