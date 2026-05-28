import socket
open_ports = []
for p in range(7861, 7872):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        res = s.connect_ex(('127.0.0.1', p))
        if res == 0:
            open_ports.append(p)
    finally:
        s.close()
print('open_ports:', open_ports)
