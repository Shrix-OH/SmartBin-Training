import socket
import time

robot_ip = "192.168.77.2"
port = 29999

with socket.create_connection((robot_ip, port), timeout=5) as s:
s.settimeout(10)
print(s.recv(4096).decode().strip())

# Load vggrip program
s.sendall(b"load vggrip.urp\n")
response = s.recv(4096).decode().strip()
print("Load:", response)
if not response.startswith("Loading program:"):
raise RuntimeError("Could not load vggrip.urp")

# Apply vacuum
s.sendall(b"play\n")
response = s.recv(4096).decode().strip()
print("Play:", response)
if not response.startswith("Starting program"):
raise RuntimeError("Could not start vggrip.urp")

print("Grip command sent!")

# Load vgrelease program
s.sendall(b"load vgrelease.urp\n")
response = s.recv(4096).decode().strip()
print("Load:", response)
if not response.startswith("Loading program:"):
raise RuntimeError("Could not load vgrelease.urp")

# Release vacuum
s.sendall(b"play\n")
response = s.recv(4096).decode().strip()
print("Play:", response)
if not response.startswith("Starting program"):
raise RuntimeError("Could not start vgrelease.urp")

print("Release command sent!")