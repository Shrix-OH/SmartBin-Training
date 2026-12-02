# VGGripper.py
import socket

ROBOT_IP = "192.168.77.2"
PORT = 29999


def _run_program(program, robot_ip):
    with socket.create_connection((robot_ip, PORT), timeout=5) as connection:
        connection.settimeout(10)
        connection.recv(4096)  # Read the dashboard greeting.

        connection.sendall(f"load {program}\n".encode())
        response = connection.recv(4096).decode().strip()
        if not response.startswith("Loading program:"):
            raise RuntimeError(f"Could not load {program}: {response}")

        connection.sendall(b"play\n")
        response = connection.recv(4096).decode().strip()
        if not response.startswith("Starting program"):
            raise RuntimeError(f"Could not start {program}: {response}")


def grip(robot_ip=ROBOT_IP):
    _run_program("vggrip.urp", robot_ip)


def release(robot_ip=ROBOT_IP):
    _run_program("vgrelease.urp", robot_ip)